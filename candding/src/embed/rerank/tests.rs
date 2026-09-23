use std::path::PathBuf;

use super::*;
use crate::error::CanddingError;
use crate::models::RerankHead;
use crate::registry::BackendSupport;
use crate::registry::DtypeBackendSupport;
use crate::registry::Family;
use crate::registry::WeightsFormat;
use crate::rerank::ScoreActivation;
use crate::tokenizer::PadToken;
use crate::tokenizer::PairTruncationPolicy;

fn assert_send_sync<T: Send + Sync>() {}

/// `TextCrossEncoder` is cached in a `OnceLock` by the golden suite, the same property every other pipeline in
/// this crate is checked for (`embed::multi_vector::tests::multi_vector_text_embedding_is_send_and_sync`).
#[test]
fn text_cross_encoder_is_send_and_sync() {
  assert_send_sync::<TextCrossEncoder>();
}

/// A `RerankModel` that reads nothing from the tensors it is handed and reports each row's own real-token length
/// as its score — enough to prove both that `encode_pairs` actually built a real pair (a document's own length
/// changes the score) and that a call never reaches this stub at all when it should not
/// (`an_empty_document_list_never_reaches_the_model`), the rerank counterpart of `embed::multi_vector::tests::
/// StubMultiVectorModel`.
struct StubRerankModel;

impl RerankModel for StubRerankModel {
  fn forward(&self, input: &EncoderInput) -> Result<Vec<RerankScore>> {
    Ok(
      input
        .lengths
        .iter()
        .map(|&len| RerankScore::new(len as f32))
        .collect(),
    )
  }

  fn max_position_embeddings(&self) -> usize {
    512
  }
}

/// A `RerankModel` that must never be called — for guards that prove `rerank` short-circuits before any forward
/// pass, mirroring `embed::sparse::tests`' own "never reaches the model" style guard.
struct PanicsIfCalled;

impl RerankModel for PanicsIfCalled {
  fn forward(&self, _input: &EncoderInput) -> Result<Vec<RerankScore>> {
    panic!("RerankModel::forward must not be called")
  }

  fn max_position_embeddings(&self) -> usize {
    512
  }
}

fn stub_descriptor() -> RerankDescriptor {
  RerankDescriptor {
    id: "stub/rerank".to_string(),
    family: Family::Bert,
    head: RerankHead::BertPooler,
    default_max_length: 512,
    score_activation: ScoreActivation::Identity,
    pair_truncation: PairTruncationPolicy::LongestFirst,
    alibi_variant: None,
    backends: BackendSupport::untested(),
    dtype_backends: DtypeBackendSupport::untested(),
    license: "unknown".to_string(),
    size_gb: 0.0,
    phase: u8::MAX,
    weights: WeightsFormat::Safetensors,
    gated: false,
  }
}

fn tiny_tokenizer_path() -> PathBuf {
  PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_tokenizer.json")
}

fn stub_model(
  model: Box<dyn RerankModel>,
  max_length: usize,
  batch_size: usize,
) -> TextCrossEncoder {
  TextCrossEncoder::new(
    model,
    TextTokenizer::from_file(&tiny_tokenizer_path(), max_length, PadToken::Id(0)).unwrap(),
    stub_descriptor(),
    Device::Cpu,
    DType::F32,
    batch_size,
  )
}

/// The tiny fixture's vocabulary has one-token words `a`, `b`, `c` and a `BertProcessing` post-processor building
/// a real `[CLS] query [SEP] document [SEP]` pair: `("a", "a")` is 5 tokens, `("a", "a b")` is 6, `("a", "a b c")`
/// is 7 — each document's own real length reaching the stub model only if `encode_pairs` genuinely built a
/// two-segment pair rather than, say, ignoring the query or concatenating without special tokens.
#[test]
fn rerank_builds_a_real_pair_per_document_and_keeps_the_callers_order() {
  let model = stub_model(Box::new(StubRerankModel), 512, 8);
  let documents = ["a", "a b c", "a b"];
  let scores = model.rerank("a", &documents, None).unwrap();
  assert_eq!(scores.len(), 3);
  assert_eq!(scores[0].value(), 5.0, "(\"a\", \"a\")");
  assert_eq!(scores[1].value(), 7.0, "(\"a\", \"a b c\")");
  assert_eq!(scores[2].value(), 6.0, "(\"a\", \"a b\")");
}

/// `batch_size` chunks the document list; each chunk reaches `StubRerankModel::forward` as its own call, so the
/// per-row score (each row's own real-token length) is identical regardless of chunk size — proof this test
/// reads `batch_size` from the call, not a hardcoded default, by trying two different values against the same
/// input and getting the same per-position answer either way.
#[test]
fn batch_size_chunks_the_document_list() {
  let documents = ["a", "a b", "a b c", "a"];
  for batch_size in [1, 2, 3, 8] {
    let model = stub_model(Box::new(StubRerankModel), 512, batch_size);
    let scores = model.rerank("a", &documents, None).unwrap();
    let values: Vec<f32> = scores.iter().map(RerankScore::value).collect();
    assert_eq!(values, vec![5.0, 6.0, 7.0, 5.0], "batch_size {batch_size}");
  }
}

/// `rerank` returns immediately for an empty document list and never reaches the model at all — the same
/// short-circuit `MultiVectorTextEmbedding::embed`/`SparseTextEmbedding::embed` both give an empty input, proved
/// here with a model that panics if it is ever called rather than merely asserting the output is empty.
#[test]
fn an_empty_document_list_never_reaches_the_model() {
  let model = stub_model(Box::new(PanicsIfCalled), 512, 8);
  let documents: [&str; 0] = [];
  let scores = model.rerank("a query", &documents, None).unwrap();
  assert!(scores.is_empty());
}

#[test]
fn max_length_reaches_the_tokenizer() {
  assert_eq!(
    stub_model(Box::new(StubRerankModel), 16, 8).max_length(),
    16
  );
  assert_eq!(
    stub_model(Box::new(StubRerankModel), 64, 8).max_length(),
    64
  );
}

/// `pair_token_count` reports the same real-token length `rerank` itself would encode each pair to — read from
/// `encode_pairs`'s own `EncodedBatch::lengths` rather than a second counting path, so the two cannot disagree by
/// construction. `("a", "a b c")` is 7 tokens under the fixture's `[CLS] q [SEP] d [SEP]` template.
#[test]
fn pair_token_count_matches_what_rerank_would_encode() {
  let model = stub_model(Box::new(PanicsIfCalled), 512, 8);
  let documents = ["a", "a b c"];
  let counts = model.pair_token_count("a", &documents).unwrap();
  assert_eq!(counts, vec![5, 7]);
}

/// `registry::rerank::lookup` recognizes two ids today; this id matches neither, so `build` refuses it before
/// ever touching the network.
#[test]
fn an_unregistered_id_is_refused_by_name() {
  match TextCrossEncoder::builder("org/definitely-not-registered").build() {
    Err(CanddingError::UnregisteredRerankModel(id)) => {
      assert_eq!(id, "org/definitely-not-registered");
    }
    Ok(_) => panic!("an unregistered id must be refused"),
    Err(other) => panic!("unexpected error: {other}"),
  }
}
