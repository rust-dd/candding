use std::path::PathBuf;

use super::*;
use crate::error::CanddingError;
use crate::models::MultiVectorHead;
use crate::registry::BackendSupport;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::tokenizer::PadToken;

mod markers;

fn assert_send_sync<T: Send + Sync>() {}

/// The golden suite caches one model per test module in a `OnceLock`, which needs `Send + Sync`, the same
/// property `TextEmbedding`/`SparseTextEmbedding` are both checked for.
#[test]
fn multi_vector_text_embedding_is_send_and_sync() {
  assert_send_sync::<MultiVectorTextEmbedding>();
}

/// A `MultiVectorModel` that reads nothing from the tensors it is handed: each output embedding is one row,
/// `[the row's own real-token length, the number of rows in this forward call]`. Three distinct-length texts make
/// every row identifiable by its own first component alone, which is enough to prove both that a chunk holds
/// `batch_size` rows and that the final `Vec` is restored to the caller's own order rather than left in the
/// length-sorted one — the multi-vector counterpart of `embed::sparse::tests::StubSparseModel`.
struct StubMultiVectorModel;

impl MultiVectorModel for StubMultiVectorModel {
  fn forward(&self, input: &EncoderInput) -> Result<Vec<MultiVectorEmbedding>> {
    let chunk_len = input.lengths.len() as f32;
    Ok(
      input
        .lengths
        .iter()
        .map(|&len| MultiVectorEmbedding::from_rows(2, [vec![len as f32, chunk_len]]))
        .collect(),
    )
  }

  fn forward_query(&self, input: &EncoderInput) -> Result<Vec<MultiVectorEmbedding>> {
    self.forward(input)
  }

  fn dim(&self) -> usize {
    2
  }

  fn max_position_embeddings(&self) -> usize {
    512
  }
}

fn stub_descriptor() -> MultiVectorDescriptor {
  MultiVectorDescriptor {
    id: "stub/multi-vector".to_string(),
    family: Family::Bert,
    head: MultiVectorHead::M3Colbert,
    default_max_length: 512,
    keeps_cls_row: false,
    projection_in: 2,
    projection_out: 2,
    projection_bias: true,
    normalize: false,
    score_reduction: crate::multi_vector::ScoreReduction::Sum,
    query_marker: None,
    document_marker: None,
    query_length: None,
    attends_to_mask_tokens: false,
    masked_document_row_fill: crate::multi_vector::MaskedRowFill::DtypeMinimum,
    backends: BackendSupport::untested(),
    dtypes: DtypeSupport::untested(),
    license: "unknown".to_string(),
    size_gb: 0.0,
    phase: u8::MAX,
    weights: WeightsFormat::Safetensors,
    gated: false,
  }
}

fn stub_model(max_length: usize, batch_size: usize) -> MultiVectorTextEmbedding {
  let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_tokenizer.json");
  MultiVectorTextEmbedding::new(
    Box::new(StubMultiVectorModel),
    TextTokenizer::from_file(&path, max_length, PadToken::Id(0)).unwrap(),
    TextTokenizer::from_file(&path, max_length, PadToken::Id(0)).unwrap(),
    stub_descriptor(),
    Device::Cpu,
    DType::F32,
    batch_size,
  )
}

/// The tiny fixture tokenizer's vocabulary has one-token words `a`, `b`, `c`: "a" is `[CLS] a [SEP]` (3 tokens),
/// "a b" is 4 and "a b c" is 5. Given out of length order at batch size 2, `sorted_indices` groups the two
/// longest into one chunk and leaves the shortest for a second, so `StubMultiVectorModel` sees a call of two rows
/// before a call of one; each returned embedding's own single row proves both the chunking (its second
/// component) and that the caller's original order was restored (its first component, the text's own length).
#[test]
fn batch_size_chunks_the_input_and_results_come_back_in_order() {
  let model = stub_model(512, 2);
  let texts = ["a", "a b c", "a b"];
  let rows = model.embed(&texts, None).unwrap();
  assert_eq!(rows.len(), 3);
  let row = |i: usize| rows[i].rows().next().unwrap().to_vec();
  assert_eq!(
    row(0),
    vec![3.0, 1.0],
    "text 0, \"a\", was the lone second chunk"
  );
  assert_eq!(
    row(1),
    vec![5.0, 2.0],
    "text 1, \"a b c\", shared the first chunk"
  );
  assert_eq!(
    row(2),
    vec![4.0, 2.0],
    "text 2, \"a b\", shared the first chunk"
  );
}

#[test]
fn max_length_reaches_the_tokenizer() {
  assert_eq!(stub_model(16, 8).max_length(), 16);
  assert_eq!(stub_model(64, 8).max_length(), 64);
}

/// `tiny_tokenizer_no_special_tokens.json` gives the empty string zero tokens, the same fixture
/// `embed::sparse::tests` uses for the identical guard.
fn stub_model_no_special_tokens(max_length: usize, batch_size: usize) -> MultiVectorTextEmbedding {
  let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    .join("tests/fixtures/tiny_tokenizer_no_special_tokens.json");
  MultiVectorTextEmbedding::new(
    Box::new(StubMultiVectorModel),
    TextTokenizer::from_file(&path, max_length, PadToken::Id(0)).unwrap(),
    TextTokenizer::from_file(&path, max_length, PadToken::Id(0)).unwrap(),
    stub_descriptor(),
    Device::Cpu,
    DType::F32,
    batch_size,
  )
}

/// `embed_chunk`'s own guard: a chunk whose every text tokenizes to zero tokens must never reach
/// `self.tokenizer.encode`, the same hazard `embed::sparse::tests::an_all_empty_chunk_never_reaches_the_model`
/// guards against. `StubMultiVectorModel::forward` is not test-inert here: for a genuinely zero-length row it
/// returns one row, `[0.0, chunk_len]` — a value the guard's own early return (zero rows) can never produce, so
/// an empty embedding proves the model was never called for this chunk.
#[test]
fn an_all_empty_chunk_never_reaches_the_model() {
  let model = stub_model_no_special_tokens(512, 8);
  let rows = model.embed(&[""], None).unwrap();
  assert_eq!(rows.len(), 1);
  assert!(
    rows[0].is_empty(),
    "an all-empty chunk must short-circuit before the model runs: {:?}",
    rows[0]
  );
}

/// A chunk that mixes an empty text with a real one still reaches the model as normal: at least one row is real,
/// so the padded tensor is never zero-sized. `StubMultiVectorModel` echoes the empty row's own zero length rather
/// than the empty embedding the guard above would have produced, which is exactly what proves the model ran for
/// it instead of being skipped.
#[test]
fn a_mixed_chunk_still_reaches_the_model() {
  let model = stub_model_no_special_tokens(512, 8);
  let rows = model.embed(&["a", ""], None).unwrap();
  assert_eq!(rows.len(), 2);
  let row = |i: usize| rows[i].rows().next().unwrap().to_vec();
  assert_eq!(
    row(0),
    vec![1.0, 2.0],
    "\"a\" is one token with no special tokens added"
  );
  assert_eq!(
    row(1),
    vec![0.0, 2.0],
    "the empty row still reaches the model"
  );
}

/// `registry::multi_vector::lookup` recognizes three ids today; this id matches none of them, so `build` refuses
/// it before ever touching the network.
#[test]
fn an_unregistered_id_is_refused_by_name() {
  match MultiVectorTextEmbedding::builder("org/definitely-not-registered").build() {
    Err(CanddingError::UnregisteredMultiVectorModel(id)) => {
      assert_eq!(id, "org/definitely-not-registered");
    }
    Ok(_) => panic!("an unregistered id must be refused"),
    Err(other) => panic!("unexpected error: {other}"),
  }
}

#[test]
fn a_multi_vector_dtype_the_catalog_marks_unsupported_is_rejected() {
  let dtypes = DtypeSupport {
    f32: Support::Verified,
    f16: Support::Unsupported,
    bf16: Support::Verified,
  };
  let err = build::reject_unsupported_multi_vector_dtype("m", DType::F16, dtypes, &Device::Cpu)
    .unwrap_err();
  assert!(
    matches!(err, CanddingError::UnsupportedDtype { .. }),
    "{err}"
  );
  assert!(err.to_string().contains("f16"), "{err}");
  assert!(
    build::reject_unsupported_multi_vector_dtype("m", DType::BF16, dtypes, &Device::Cpu).is_ok()
  );
}

/// The negative control for the accelerator-only combination neither `DtypeSupport` nor `Support` can express by
/// itself: `BAAI/bge-m3`'s own `accel_only_dtypes` is empty (no multi-vector entry marks one today), so this
/// proves a real registered id with nothing accelerator-only is never refused on the CPU. Unlike `embed::sparse::
/// tests::an_accelerator_only_sparse_dtype_is_refused_on_the_cpu_and_nowhere_else`, which has a real
/// accelerator-only entry (`BAAI/bge-m3`'s own sparse F16) to test the refusal itself against, this one cannot:
/// `CanddingError::UnsupportedOnDevice` (`reject_unsupported_multi_vector_dtype`'s second branch) and the CPU arm
/// of `support::multi_vector_dtype_runs_on` have no live coverage today, because no multi-vector entry reaches
/// either one (`.superpowers/sdd/phase-4a-review.md`, M4).
#[test]
fn a_multi_vector_dtype_with_no_accelerator_only_entry_is_never_refused_on_the_cpu() {
  let dtypes = DtypeSupport::verified();
  assert!(
    build::reject_unsupported_multi_vector_dtype("BAAI/bge-m3", DType::F16, dtypes, &Device::Cpu)
      .is_ok(),
    "bge-m3's own multi-vector entry marks no dtype accelerator-only yet"
  );
}

/// `.superpowers/sdd/phase-4a-review.md`, I3: `StanfordColbert::select_query_rows` keeps every position
/// unconditionally, correct only when the query tokenizer padded to the checkpoint's own fixed width with
/// `[MASK]` — which only happens when the descriptor names a `query_length`. A caller-supplied descriptor can
/// name `MultiVectorHead::StanfordColbert` without one, so `build` refuses that pairing rather than silently
/// building an ordinary batch-longest tokenizer whose pad rows would count toward `MaxSim` as real content.
#[test]
fn a_stanford_colbert_descriptor_with_no_query_length_is_refused() {
  let mut descriptor = stub_descriptor();
  descriptor.head = MultiVectorHead::StanfordColbert;
  let err = build::require_fixed_query_length("m", &descriptor).unwrap_err();
  assert!(
    matches!(err, CanddingError::MissingQueryLength { .. }),
    "{err}"
  );
}

#[test]
fn a_stanford_colbert_descriptor_with_a_query_length_is_accepted() {
  let mut descriptor = stub_descriptor();
  descriptor.head = MultiVectorHead::StanfordColbert;
  descriptor.query_length = Some(32);
  assert!(build::require_fixed_query_length("m", &descriptor).is_ok());
}

/// `BAAI/bge-m3`'s own head marks no `query_length` and needs none: `M3Colbert::forward_query` is `forward`, so
/// this pairing is not the one I3 names and must stay accepted.
#[test]
fn an_m3_colbert_descriptor_with_no_query_length_is_unaffected() {
  let descriptor = stub_descriptor();
  assert!(build::require_fixed_query_length("m", &descriptor).is_ok());
}
