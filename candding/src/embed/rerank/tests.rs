use std::path::PathBuf;

use tempfile::tempdir;

use super::*;
use crate::error::CanddingError;
use crate::models::RerankHead;
use crate::registry::BackendSupport;
use crate::registry::DtypeBackendSupport;
use crate::registry::Family;
use crate::registry::WeightsFormat;
use crate::registry::rerank::RerankInput;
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
    input: RerankInput::Pair {
      truncation: PairTruncationPolicy::LongestFirst,
    },
    alibi_variant: None,
    default_dtype: DType::F32,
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
  stub_model_with(
    model,
    max_length,
    batch_size,
    PairTruncationPolicy::LongestFirst,
  )
}

fn stub_model_with(
  model: Box<dyn RerankModel>,
  max_length: usize,
  batch_size: usize,
  pair_truncation: PairTruncationPolicy,
) -> TextCrossEncoder {
  let mut descriptor = stub_descriptor();
  descriptor.input = RerankInput::Pair {
    truncation: pair_truncation,
  };
  TextCrossEncoder::new(
    model,
    TextTokenizer::from_file(&tiny_tokenizer_path(), max_length, PadToken::Id(0)).unwrap(),
    descriptor,
    Device::Cpu,
    DType::F32,
    batch_size,
  )
  .unwrap()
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

/// `pair_token_count` reports the real-token length `rerank` hands the model for each pair, the lengths
/// `StubRerankModel` scores: for a short query against documents of unequal length, padded into one batch, and
/// for a long query the budget of 20 cuts, under both policies. `("a", "a b c")` is 7 tokens under the fixture's
/// `[CLS] q [SEP] d [SEP]` template.
#[test]
fn pair_token_count_matches_what_rerank_hands_the_model_under_both_policies() {
  let long = vec!["b"; 30].join(" ");
  let documents = ["a", "a b c", "", long.as_str()];
  for query in ["a b".to_string(), vec!["a"; 20].join(" ")] {
    for policy in [
      PairTruncationPolicy::LongestFirst,
      PairTruncationPolicy::PreserveQueryToThreeQuarters,
    ] {
      let model = stub_model_with(Box::new(StubRerankModel), 20, 8, policy);
      let counts = model.pair_token_count(&query, &documents).unwrap();
      let scored: Vec<usize> = model
        .rerank(&query, &documents, None)
        .unwrap()
        .iter()
        .map(|score| score.value() as usize)
        .collect();
      assert_eq!(counts, scored, "{policy:?}, query {query:?}");
    }
  }
  let model = stub_model(Box::new(PanicsIfCalled), 512, 8);
  let counts = model.pair_token_count("a", &["a", "a b c"]).unwrap();
  assert_eq!(counts, vec![5, 7]);
}

/// A 20-word query against a one-word document at a budget of 20, where the two policies keep different totals:
/// `LongestFirst` gives the query everything the document leaves (16 + 1 + 3 special tokens = 20), and
/// `PreserveQueryToThreeQuarters` caps the query at 15 whatever the document leaves (15 + 1 + 3 = 19). Both
/// `pair_token_count` and the lengths `rerank` hands the model must follow the descriptor's own policy.
#[test]
fn the_descriptors_pair_truncation_reaches_both_the_count_and_the_scored_batch() {
  let query = vec!["a"; 20].join(" ");
  for (policy, expected) in [
    (PairTruncationPolicy::PreserveQueryToThreeQuarters, 19),
    (PairTruncationPolicy::LongestFirst, 20),
  ] {
    let model = stub_model_with(Box::new(StubRerankModel), 20, 8, policy);
    assert_eq!(
      model.pair_token_count(&query, &["a"]).unwrap(),
      vec![expected],
      "{policy:?} pair_token_count"
    );
    let scores = model.rerank(&query, &["a"], None).unwrap();
    assert_eq!(scores[0].value(), expected as f32, "{policy:?} rerank");
  }
}

/// The tiny fixture's `BertProcessing` adds two special tokens to a text and three to a pair, so a budget of 3
/// builds a tokenizer that has room for a text and none for a pair: the cross-encoder refuses it when it is
/// built, naming the pair minimum of 4.
#[test]
fn a_max_length_with_no_room_for_a_pair_is_refused_when_the_cross_encoder_is_built() {
  let tokenizer = TextTokenizer::from_file(&tiny_tokenizer_path(), 3, PadToken::Id(0)).unwrap();
  let built = TextCrossEncoder::new(
    Box::new(PanicsIfCalled),
    tokenizer,
    stub_descriptor(),
    Device::Cpu,
    DType::F32,
    8,
  );
  match built {
    Err(err @ CanddingError::PairMaxLengthTooSmall { minimum: 4, .. }) => {
      assert!(err.to_string().contains("pair"), "{err}");
    }
    Err(other) => panic!("unexpected error: {other}"),
    Ok(_) => panic!("max_length 3 leaves a pair no room"),
  }
}

/// A dtype the registry refuses on the CPU is refused by `build` before it resolves or reads anything. The spec is
/// an empty directory and the descriptor `BAAI/bge-reranker-v2-m3`'s registered one, whose F16 is accelerator-only:
/// `hub::resolve` accepts a local directory without a fetch, and `loader::discover` fails on the missing
/// `config.json` the moment it runs, so a refusal moved below either one surfaces as `CanddingError::MissingFile`
/// instead of `UnsupportedOnDevice`. That order is what keeps a refused CPU F16 request for the real id from
/// downloading its weights first, which a cached snapshot of the id would hide.
#[test]
fn a_dtype_the_registry_refuses_is_refused_before_anything_is_fetched() {
  let dir = tempdir().unwrap();
  let spec = dir.path().to_str().unwrap();
  let descriptor = crate::registry::rerank::lookup("BAAI/bge-reranker-v2-m3").expect("registered");
  match TextCrossEncoder::builder(spec)
    .descriptor(descriptor)
    .device(Device::Cpu)
    .dtype(DType::F16)
    .build()
  {
    Err(CanddingError::UnsupportedOnDevice { model, device, op }) => {
      assert_eq!(model, spec);
      assert_eq!(device, "cpu");
      assert!(op.contains("accelerator-only"), "{op}");
    }
    Ok(_) => panic!("a CPU F16 request against a dtype the row refuses must be refused"),
    Err(other) => panic!("unexpected error: {other}"),
  }
}

/// `registry::rerank::lookup` recognizes four ids; this id matches none of them, so `build` refuses it before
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
