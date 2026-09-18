use std::path::PathBuf;

use super::*;
use crate::models::SparseHead;
use crate::registry::BackendSupport;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::sparse::SparseComputation;
use crate::tokenizer::PadToken;

fn assert_send_sync<T: Send + Sync>() {}

/// The golden suite caches one model per test module in a `OnceLock`, which needs `Send + Sync`, the same
/// property `TextEmbedding` is checked for.
#[test]
fn sparse_text_embedding_is_send_and_sync() {
  assert_send_sync::<SparseTextEmbedding>();
}

/// A `SparseModel` that reads nothing from the tensors it is handed: each output row is `(the row's own
/// real-token length, the number of rows in this forward call)`. Three distinct-length texts make every row
/// identifiable by its length alone, which is enough to prove both that a chunk holds `batch_size` rows and
/// that the final `Vec` is restored to the caller's own order rather than left in the length-sorted one.
struct StubSparseModel;

impl SparseModel for StubSparseModel {
  fn forward(&self, input: &EncoderInput) -> Result<Vec<SparseEmbedding>> {
    let chunk_len = input.lengths.len() as f32;
    Ok(
      input
        .lengths
        .iter()
        .map(|&len| SparseEmbedding::from_pairs([(len as u32, chunk_len)]))
        .collect(),
    )
  }

  fn vocab_size(&self) -> usize {
    16
  }

  fn max_position_embeddings(&self) -> usize {
    512
  }
}

fn stub_descriptor() -> SparseDescriptor {
  SparseDescriptor {
    id: "stub/sparse".to_string(),
    family: Some(Family::Bert),
    head: SparseHead::SpladeMlm,
    vocab_size: 16,
    default_max_length: 512,
    backends: BackendSupport::untested(),
    dtypes: DtypeSupport::untested(),
    license: "unknown".to_string(),
    size_gb: 0.0,
    phase: u8::MAX,
    weights: WeightsFormat::Safetensors,
    gated: false,
    head_source: None,
    head_revision: None,
    computation: SparseComputation::Encoded,
  }
}

fn stub_model(max_length: usize, batch_size: usize) -> SparseTextEmbedding {
  let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_tokenizer.json");
  SparseTextEmbedding::new(
    Box::new(StubSparseModel),
    TextTokenizer::from_file(&path, max_length, PadToken::Id(0)).unwrap(),
    stub_descriptor(),
    Device::Cpu,
    DType::F32,
    batch_size,
  )
}

/// `models::sparse::splade`'s own `CHUNK` doc computes the memory case for this default; this only has to prove
/// the builder actually starts there rather than at the dense pipeline's 32.
#[test]
fn default_batch_size_is_eight() {
  let builder = SparseTextEmbedding::builder("org/unregistered");
  assert_eq!(builder.batch_size, 8);
}

/// The tiny fixture tokenizer's vocabulary has one-token words `a`, `b`, `c`: "a" is `[CLS] a [SEP]` (3 tokens),
/// "a b" is 4 and "a b c" is 5. Given out of length order at batch size 2, `sorted_indices` groups the two
/// longest into one chunk and leaves the shortest for a second, so `StubSparseModel` sees a call of two rows
/// before a call of one; the returned `values` (each call's own row count) prove the chunking and the returned
/// `indices` (each row's own length) prove the caller's original order was restored.
#[test]
fn batch_size_chunks_the_input_and_results_come_back_in_order() {
  let model = stub_model(512, 2);
  let texts = ["a", "a b c", "a b"];
  let rows = model.embed(&texts, None).unwrap();
  assert_eq!(rows.len(), 3);
  assert_eq!(rows[0].indices, vec![3], "text 0, \"a\", is 3 tokens");
  assert_eq!(rows[1].indices, vec![5], "text 1, \"a b c\", is 5 tokens");
  assert_eq!(rows[2].indices, vec![4], "text 2, \"a b\", is 4 tokens");
  assert_eq!(
    rows[0].values,
    vec![1.0],
    "text 0 was the lone second chunk"
  );
  assert_eq!(
    rows[1].values,
    vec![2.0],
    "text 1 shared the first chunk with text 2"
  );
  assert_eq!(
    rows[2].values,
    vec![2.0],
    "text 2 shared the first chunk with text 1"
  );
}

#[test]
fn max_length_reaches_the_tokenizer() {
  assert_eq!(stub_model(16, 8).max_length(), 16);
  assert_eq!(stub_model(64, 8).max_length(), 64);
}

/// `tiny_tokenizer.json`'s own `BertProcessing` post-processor inserts `[CLS]`/`[SEP]` around every input, so it
/// cannot stand in for a tokenizer that gives the empty string zero tokens the way `naver/splade-code-06B`'s
/// does; `tiny_tokenizer_no_special_tokens.json` is the same vocabulary with `post_processor: null`, so `""`
/// tokenizes to nothing at all.
fn stub_model_no_special_tokens(max_length: usize, batch_size: usize) -> SparseTextEmbedding {
  let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    .join("tests/fixtures/tiny_tokenizer_no_special_tokens.json");
  SparseTextEmbedding::new(
    Box::new(StubSparseModel),
    TextTokenizer::from_file(&path, max_length, PadToken::Id(0)).unwrap(),
    stub_descriptor(),
    Device::Cpu,
    DType::F32,
    batch_size,
  )
}

/// `embed_chunk`'s own guard: a chunk whose every text tokenizes to zero tokens must never reach
/// `self.tokenizer.encode` at all, because that call builds its `(batch, seq)` tensors directly on the caller's
/// device and a zero-element tensor of that shape is what makes candle's Metal backend fail outright
/// (`embed_chunk`'s own doc comment). `StubSparseModel::forward` is not test-inert here: for a genuinely
/// zero-length row it returns `SparseEmbedding::from_pairs([(0, chunk_len as f32)])`, one non-empty entry at
/// index 0 — a value the guard's own early return can never produce, so an empty result proves the model was
/// never called for this chunk rather than merely proving the numbers happen to agree.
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

/// A chunk that mixes an empty text with real ones is a different case: at least one row is real, so the padded
/// `(batch, seq)` tensor `self.tokenizer.encode` builds is never zero-sized, and the chunk reaches the model as
/// normal — `embed_chunk`'s own guard only ever short-circuits a chunk that is empty in full. `StubSparseModel`
/// does not know anything about a zero-length row on its own terms (unlike `SpladeTiedSparse::pool_logits`,
/// which is what actually turns such a row into an empty `SparseEmbedding` for the real model), so its own echo
/// for the empty row here — index 0, value 2.0, the chunk size — is exactly what proves the model ran for it
/// rather than being skipped: an empty result here would mean the pipeline, not the model, invented the
/// emptiness, which is not this guard's job for a mixed chunk.
#[test]
fn a_mixed_chunk_still_reaches_the_model() {
  let model = stub_model_no_special_tokens(512, 8);
  let rows = model.embed(&["a", ""], None).unwrap();
  assert_eq!(rows.len(), 2);
  assert_eq!(
    rows[0].indices,
    vec![1],
    "\"a\" is one token with no special tokens added"
  );
  assert_eq!(
    rows[0].values,
    vec![2.0],
    "both rows shared one chunk of two"
  );
  assert_eq!(
    rows[1].indices,
    vec![0],
    "the empty row still reaches StubSparseModel, which echoes its own zero length"
  );
  assert_eq!(
    rows[1].values,
    vec![2.0],
    "both rows shared one chunk of two"
  );
}

/// `registry::sparse::lookup` recognizes exactly four ids, `prithivida/Splade_PP_en_v1`, `BAAI/bge-m3`,
/// `naver/splade-code-06B` and `jinaai/jina-embeddings-v2-small-en`; this id matches none of them, so `build`
/// refuses it before ever touching the network — the lookup itself is what this proves, not a stub. `SparseTextEmbedding` holds a `Box<dyn
/// SparseModel>` and is not `Debug`, the same reason `TextEmbedding` is not, so this matches the `Result`
/// directly rather than calling `unwrap_err`.
#[test]
fn an_unregistered_id_is_refused_by_name() {
  match SparseTextEmbedding::builder("org/definitely-not-registered").build() {
    Err(CanddingError::UnregisteredSparseModel(id)) => {
      assert_eq!(id, "org/definitely-not-registered");
    }
    Ok(_) => panic!("an unregistered id must be refused"),
    Err(other) => panic!("unexpected error: {other}"),
  }
}

/// `Qdrant/bm25` is a real registered sparse id, unlike `an_unregistered_id_is_refused_by_name`'s made-up one —
/// so without this guard, `build` would proceed past the registry lookup and fail confusingly deep inside
/// `hub::resolve`/`loader::discover` instead of naming the real reason: this descriptor has no weights, no
/// device and no dtype for this pipeline to load in the first place. `Bm25TextEmbedding::builder()` is the real
/// entry point for this id.
///
/// This test exercises the full builder rather than `build::reject_computed_entry` directly precisely because it
/// proves the wiring, not only the logic — `a_computed_descriptor_is_rejected_and_an_encoded_one_passes_through`
/// below is the one that mutation-tests the logic itself, safely: mutating this test's own guard away would make
/// `build` fall through to a real `hub::resolve` call, and `Qdrant/bm25` is a real, reachable repository id, so a
/// live mutation here would attempt a real network request rather than fail fast — not a trade this milestone's
/// own "no network, one heavy job at a time" environment should make merely to demonstrate a guard exists. The
/// call site was instead confirmed by inspection (`sparse.rs`'s own `build` calls `build::reject_computed_entry`
/// immediately after resolving `spec`, before `ModelSource::parse`), and the logic it calls into is
/// mutation-tested directly below.
#[test]
fn a_computed_entry_is_refused_before_any_fetch_or_load_is_attempted() {
  match SparseTextEmbedding::builder("Qdrant/bm25").build() {
    Err(CanddingError::ComputedSparseModel { hint }) => {
      assert!(hint.contains("Bm25TextEmbedding"), "{hint}");
    }
    Ok(_) => panic!("a computed entry must be refused, not built"),
    Err(other) => panic!("unexpected error: {other}"),
  }
}

/// `build::reject_computed_entry` itself, network-free: a `Computed` descriptor is refused by name, and an
/// `Encoded` one (`stub_descriptor()`, unaffected by this change) passes through unchanged.
#[test]
fn a_computed_descriptor_is_rejected_and_an_encoded_one_passes_through() {
  let mut computed = stub_descriptor();
  computed.computation = SparseComputation::Computed;
  let err = build::reject_computed_entry(&computed).unwrap_err();
  assert!(
    matches!(err, CanddingError::ComputedSparseModel { .. }),
    "{err}"
  );

  assert!(build::reject_computed_entry(&stub_descriptor()).is_ok());
}

#[test]
fn a_sparse_dtype_the_catalog_marks_unsupported_is_rejected() {
  let dtypes = DtypeSupport {
    f32: Support::Verified,
    f16: Support::Unsupported,
    bf16: Support::Verified,
  };
  let err =
    build::reject_unsupported_sparse_dtype("m", DType::F16, dtypes, &Device::Cpu).unwrap_err();
  assert!(
    matches!(err, CanddingError::UnsupportedDtype { .. }),
    "{err}"
  );
  assert!(err.to_string().contains("f16"), "{err}");
  assert!(build::reject_unsupported_sparse_dtype("m", DType::BF16, dtypes, &Device::Cpu).is_ok());
}

/// `BAAI/bge-m3`'s own F16 is `Verified` on the accelerator's evidence alone (`registry::sparse`'s own doc):
/// the registry says yes and only the cpu makes it wrong, the exact combination `DtypeSupport` cannot express
/// by itself. `prithivida/Splade_PP_en_v1` and an unregistered id are the negative control, on the same device:
/// neither carries an accelerator-only F16, so a synthetic `Verified` status is trusted as given.
#[test]
fn an_accelerator_only_sparse_dtype_is_refused_on_the_cpu_and_nowhere_else() {
  let dtypes = DtypeSupport::verified();
  let err = build::reject_unsupported_sparse_dtype("BAAI/bge-m3", DType::F16, dtypes, &Device::Cpu)
    .unwrap_err();
  assert!(
    matches!(err, CanddingError::UnsupportedOnDevice { .. }),
    "{err}"
  );
  assert!(
    build::reject_unsupported_sparse_dtype("BAAI/bge-m3", DType::F32, dtypes, &Device::Cpu).is_ok(),
    "only f16 is refused"
  );
  for id in [
    "prithivida/Splade_PP_en_v1",
    "an-id-the-registry-does-not-carry",
  ] {
    assert!(
      build::reject_unsupported_sparse_dtype(id, DType::F16, dtypes, &Device::Cpu).is_ok(),
      "{id} computes f16 on the cpu"
    );
  }
}
