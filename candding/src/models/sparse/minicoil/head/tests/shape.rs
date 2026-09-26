//! Two shape guards `MiniCoilSparse` itself enforces, both proving something a value-level comparison never
//! would: a matrix, a vocabulary and an encoder can each be internally valid and still disagree with one
//! another. `StubEncoder` below stands in for the real `jinaai/jina-embeddings-v2-small-en` model in both
//! tests, since neither guard ever reads a hidden state's own numeric content — only its shape.

use candle_core::Device;
use candle_core::Tensor;

use super::*;
use crate::models::Encoder;

/// Reports whatever hidden width it was built with and fills every position with zeros: enough to exercise a
/// shape guard, never meant to exercise this crate's own pooling arithmetic, which every other test in this
/// suite already covers against the real encoder or by calling `pooling::pool_row` directly.
struct StubEncoder(usize);

impl Encoder for StubEncoder {
  fn forward(&self, input: &EncoderInput) -> Result<Tensor> {
    let (batch, seq) = input.input_ids.dims2()?;
    Ok(Tensor::zeros(
      (batch, seq, self.0),
      DType::F32,
      input.input_ids.device(),
    )?)
  }

  fn hidden_size(&self) -> usize {
    self.0
  }

  fn max_position_embeddings(&self) -> usize {
    16
  }

  fn weights_dtype(&self) -> DType {
    DType::F32
  }
}

/// A matrix whose row count agrees with `vocab.len() + 1` — the check `new` already had before this milestone —
/// but is large enough that a dense index built from its own last word would reach past `index::SHIFT`, the
/// fixed boundary the hashed range for unrecognized words starts at: exactly the shape an upstream vocabulary
/// grown past this crate's compiled-in assumption would produce, since a matrix and a vocabulary file that grow
/// together stay self-consistent with each other regardless of how large they get. Built directly at the real
/// `SHIFT` boundary (32000 words, `32000 * 4 == index::SHIFT`) rather than at some arbitrarily larger size, so
/// this test is exact about where the guard starts refusing rather than merely "somewhere past it."
#[test]
fn a_matrix_large_enough_to_collide_with_the_hashed_range_is_refused() {
  let words: Vec<String> = (0..32_000).map(|i| format!("word{i}")).collect();
  let word_refs: Vec<&str> = words.iter().map(String::as_str).collect();
  let matrix = Tensor::zeros((32_001, 2, 4), DType::F32, &Device::Cpu).unwrap();
  // `MiniCoilSparse` derives no `Debug` (`head.rs`'s own doc explains why), so `unwrap_err` — which needs the
  // `Ok` side to be `Debug` too — is not available here; matched by hand instead, the same shape
  // `embed::sparse::tests::an_unregistered_id_is_refused_by_name` already uses for the same reason.
  match MiniCoilSparse::new(
    Box::new(StubEncoder(2)),
    matrix,
    vocab(&word_refs),
    stopwords(&[]),
    token_text(&["cat"]),
  ) {
    Err(err) => assert!(
      err.to_string().contains("128000"),
      "expected the compiled-in SHIFT boundary in the error, got: {err}"
    ),
    Ok(_) => panic!("a matrix this large must be refused"),
  }
}

/// The same 32000-word matrix one row narrower (32000 rows: word ids `1..=31999`) sits exactly on the safe side
/// of the same boundary — its own largest dense index is `31999 * 4 + 3 == 127999`, one short of `SHIFT` — so
/// the guard above is a real boundary, not merely "any large matrix," and this crate's own tiny hand-built
/// matrices elsewhere in this suite (`query.rs`'s two-row one, `rows.rs`'s and `mod.rs`'s own) stay accepted for
/// the same reason: they are smaller still.
#[test]
fn a_matrix_exactly_at_the_collision_boundary_is_accepted() {
  let words: Vec<String> = (0..31_999).map(|i| format!("word{i}")).collect();
  let word_refs: Vec<&str> = words.iter().map(String::as_str).collect();
  let matrix = Tensor::zeros((32_000, 2, 4), DType::F32, &Device::Cpu).unwrap();
  assert!(
    MiniCoilSparse::new(
      Box::new(StubEncoder(2)),
      matrix,
      vocab(&word_refs),
      stopwords(&[]),
      token_text(&["cat"]),
    )
    .is_ok()
  );
}

/// The encoder's own hidden width (2, `StubEncoder`'s own construction below) and the matrix's own middle
/// dimension (3) can each be perfectly valid on their own and still disagree with each other — pairing this
/// head's matrix with a wider or narrower encoder than the one it shipped with, which
/// `SparseTextEmbeddingBuilder::descriptor`'s own public override makes reachable from outside this crate.
/// `Iterator::zip` inside `pooling::RecognizedGroup::add_token` would otherwise stop silently at the shorter
/// side rather than fail, dropping the back half of every hidden state instead of erroring.
#[test]
fn a_hidden_width_disagreeing_with_the_matrix_is_refused() {
  let matrix = Tensor::from_vec(vec![0f32; 2 * 3 * 4], (2, 3, 4), &Device::Cpu).unwrap();
  let model = MiniCoilSparse::new(
    Box::new(StubEncoder(2)),
    matrix,
    vocab(&["cat"]),
    stopwords(&[]),
    token_text(&["cat"]),
  )
  .unwrap();

  let input_ids = Tensor::from_vec(vec![0u32], (1, 1), &Device::Cpu).unwrap();
  let attention_mask = Tensor::from_vec(vec![1u32], (1, 1), &Device::Cpu).unwrap();
  let token_type_ids = input_ids.zeros_like().unwrap();
  let input = EncoderInput {
    input_ids: &input_ids,
    attention_mask: &attention_mask,
    token_type_ids: &token_type_ids,
    lengths: &[1],
  };

  let err = model.forward(&input).unwrap_err();
  let message = err.to_string();
  assert!(
    message.contains('2') && message.contains('3'),
    "expected both widths named in the error, got: {message}"
  );
}
