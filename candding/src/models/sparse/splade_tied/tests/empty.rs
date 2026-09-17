//! The empty-input gate. `naver/splade-code-06B`'s tokenizer has no beginning or end token at all
//! (`.superpowers/sdd/phase-3b-facts.md` §5), so the empty string produces a hidden state with zero positions
//! rather than the single floor token every other sparse entry's tokenizer still emits for it. The reference
//! itself crashes encoding that fixture alone, reshaping a tensor of zero elements (§6); candding must not.
//! `forward` and `pool_logits` each refuse this shape on their own terms, so both are exercised directly here
//! rather than trusting whichever one happens to run first.

use super::*;

fn empty_hidden(batch: usize, hidden_size: usize) -> Tensor {
  Tensor::from_vec(Vec::<f32>::new(), (batch, 0, hidden_size), &Device::Cpu).unwrap()
}

fn empty_mask(batch: usize) -> Tensor {
  Tensor::from_vec(Vec::<u32>::new(), (batch, 0), &Device::Cpu).unwrap()
}

/// `pool_logits`'s own guard: a zero-length hidden state must produce one empty row per batch item, not the
/// panic `SpladeSparse::pool_logits`'s `.expect()` would be here. Exercised directly so the result does not
/// depend on whether `forward`'s earlier check ran first.
#[test]
fn pool_logits_returns_empty_rows_for_a_zero_length_sequence() {
  let model = tiny_model();
  let rows = model
    .pool_logits(&empty_hidden(1, 8), &empty_mask(1))
    .unwrap();
  assert_eq!(rows.len(), 1);
  assert!(rows[0].is_empty(), "{:?}", rows[0]);
}

/// Every row of a batch that is entirely zero-length gets its own empty row, not just the first.
#[test]
fn pool_logits_handles_every_row_of_a_multi_row_zero_length_batch() {
  let model = tiny_model();
  let rows = model
    .pool_logits(&empty_hidden(3, 8), &empty_mask(3))
    .unwrap();
  assert_eq!(rows.len(), 3);
  assert!(rows.iter().all(SparseEmbedding::is_empty));
}

/// `forward` itself, on a real (if tiny) backbone, for a genuinely empty batch of one — the exact shape
/// `naver/splade-code-06B`'s own reference crashes on (`phase-3b-facts.md` §6, a `.view` of a zero-element
/// tensor) and the one this checkpoint's tokenizer produces for the empty string with no earlier guard in the
/// pipeline to catch it first.
#[test]
fn forward_returns_an_empty_row_for_a_zero_token_batch_of_one() {
  let model = tiny_model();
  let input_ids = Tensor::from_vec(Vec::<u32>::new(), (1, 0), &Device::Cpu).unwrap();
  let attention_mask = Tensor::from_vec(Vec::<u32>::new(), (1, 0), &Device::Cpu).unwrap();
  let token_type_ids = input_ids.zeros_like().unwrap();
  let input = EncoderInput {
    input_ids: &input_ids,
    attention_mask: &attention_mask,
    token_type_ids: &token_type_ids,
    lengths: &[0],
  };
  let rows = model.forward(&input).unwrap();
  assert_eq!(rows.len(), 1);
  assert!(rows[0].is_empty());
}

/// A zero-length row mixed into an otherwise real batch: the zero-length row itself must stay empty (this is
/// `pool_logits`'s masking doing its job, not `forward`'s whole-tensor shortcut, since the batch's own `seq` is
/// not zero here), and the real row's own output must be unchanged by having a zero-length neighbor at all —
/// the same invariant `qwen3::model::tests::bidirectional::bidirectional_branch_excludes_padded_positions`
/// proves for the encoder alone, checked here through the whole sparse head instead of an absolute claim about
/// sign, since this test's tiny random weights have no reason to score a fixed token id positively on their own.
#[test]
fn a_zero_length_row_among_real_rows_matches_the_row_encoded_alone() {
  let model = tiny_model();
  let device = Device::Cpu;

  let alone_ids = Tensor::from_vec(vec![1u32, 2], (1, 2), &device).unwrap();
  let alone_mask = Tensor::from_vec(vec![1u32, 1], (1, 2), &device).unwrap();
  let alone_types = alone_ids.zeros_like().unwrap();
  let alone = model
    .forward(&EncoderInput {
      input_ids: &alone_ids,
      attention_mask: &alone_mask,
      token_type_ids: &alone_types,
      lengths: &[2],
    })
    .unwrap();

  let input_ids = Tensor::from_vec(vec![1u32, 2, 3, 0], (2, 2), &device).unwrap();
  let attention_mask = Tensor::from_vec(vec![1u32, 1, 0, 0], (2, 2), &device).unwrap();
  let token_type_ids = input_ids.zeros_like().unwrap();
  let rows = model
    .forward(&EncoderInput {
      input_ids: &input_ids,
      attention_mask: &attention_mask,
      token_type_ids: &token_type_ids,
      lengths: &[2, 0],
    })
    .unwrap();

  assert_eq!(rows.len(), 2);
  assert_eq!(
    rows[0].indices, alone[0].indices,
    "{:?} vs {:?}",
    rows[0], alone[0]
  );
  for (a, b) in rows[0].values.iter().zip(&alone[0].values) {
    assert!((a - b).abs() < 1e-5, "{:?} vs {:?}", rows[0], alone[0]);
  }
  assert!(rows[1].is_empty(), "{:?}", rows[1]);
}

/// The zero-length row sits in the middle this time, between two real rows of different lengths, so
/// `forward_with_empty_rows`'s own gather-encode-scatter has more than one real row and more than one possible
/// off-by-one to get wrong: each surviving row must land back at its own original index, matched against that
/// same row encoded alone, not against its neighbor's value or the wrong position in the output.
#[test]
fn real_rows_on_either_side_of_an_empty_one_each_match_their_own_alone_encoding() {
  let model = tiny_model();
  let device = Device::Cpu;

  let alone_row = |ids: &[u32]| {
    let input_ids = Tensor::from_vec(ids.to_vec(), (1, ids.len()), &device).unwrap();
    let attention_mask = Tensor::from_vec(vec![1u32; ids.len()], (1, ids.len()), &device).unwrap();
    let token_type_ids = input_ids.zeros_like().unwrap();
    model
      .forward(&EncoderInput {
        input_ids: &input_ids,
        attention_mask: &attention_mask,
        token_type_ids: &token_type_ids,
        lengths: &[ids.len()],
      })
      .unwrap()
      .remove(0)
  };
  let alone_first = alone_row(&[1, 2]);
  let alone_third = alone_row(&[4, 5, 3]);

  // Row 1 (the empty one) is padded to the batch's longest real row, 3.
  let input_ids = Tensor::from_vec(vec![1u32, 2, 0, 0, 0, 0, 4, 5, 3], (3, 3), &device).unwrap();
  let attention_mask =
    Tensor::from_vec(vec![1u32, 1, 0, 0, 0, 0, 1, 1, 1], (3, 3), &device).unwrap();
  let token_type_ids = input_ids.zeros_like().unwrap();
  let rows = model
    .forward(&EncoderInput {
      input_ids: &input_ids,
      attention_mask: &attention_mask,
      token_type_ids: &token_type_ids,
      lengths: &[2, 0, 3],
    })
    .unwrap();

  assert_eq!(rows.len(), 3);
  assert_eq!(rows[0].indices, alone_first.indices, "{:?}", rows[0]);
  for (a, b) in rows[0].values.iter().zip(&alone_first.values) {
    assert!(
      (a - b).abs() < 1e-5,
      "row 0: {:?} vs {:?}",
      rows[0],
      alone_first
    );
  }
  assert!(rows[1].is_empty(), "{:?}", rows[1]);
  assert_eq!(rows[2].indices, alone_third.indices, "{:?}", rows[2]);
  for (a, b) in rows[2].values.iter().zip(&alone_third.values) {
    assert!(
      (a - b).abs() < 1e-5,
      "row 2: {:?} vs {:?}",
      rows[2],
      alone_third
    );
  }
}

/// The reason `forward_with_empty_rows` exists at all rather than letting every batch reach the encoder
/// unconditionally: candle's Metal SDPA kernel divides a zero softmax sum and returns `NaN` for a query row with
/// no visible key (`.claude/skills/device-compat/SKILL.md`'s own documented reason `AttentionMask::sliding`
/// always keeps a position's own key), and a fully zero-length row under `AttentionMask::padding` is exactly
/// that: every one of its keys floored, no own-key exemption. This is the CPU test above, run on the device the
/// hazard is actually documented against, so the fix is proven where it matters rather than only where it was
/// never at risk.
#[cfg(feature = "metal")]
#[test]
fn a_zero_length_row_among_real_rows_does_not_corrupt_the_real_row_on_metal() {
  let device = candle_core::Device::new_metal(0).expect("a metal device");
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
  let model = SpladeTiedSparse::load(tiny_qwen3_config(), vb).unwrap();

  let alone_ids = Tensor::from_vec(vec![1u32, 2], (1, 2), &device).unwrap();
  let alone_mask = Tensor::from_vec(vec![1u32, 1], (1, 2), &device).unwrap();
  let alone_types = alone_ids.zeros_like().unwrap();
  let alone = model
    .forward(&EncoderInput {
      input_ids: &alone_ids,
      attention_mask: &alone_mask,
      token_type_ids: &alone_types,
      lengths: &[2],
    })
    .unwrap();

  let input_ids = Tensor::from_vec(vec![1u32, 2, 3, 0], (2, 2), &device).unwrap();
  let attention_mask = Tensor::from_vec(vec![1u32, 1, 0, 0], (2, 2), &device).unwrap();
  let token_type_ids = input_ids.zeros_like().unwrap();
  let rows = model
    .forward(&EncoderInput {
      input_ids: &input_ids,
      attention_mask: &attention_mask,
      token_type_ids: &token_type_ids,
      lengths: &[2, 0],
    })
    .unwrap();

  assert_eq!(rows.len(), 2);
  assert!(
    rows[0].values.iter().all(|v| v.is_finite()),
    "real row must stay finite on Metal: {:?}",
    rows[0]
  );
  assert_eq!(
    rows[0].indices, alone[0].indices,
    "{:?} vs {:?}",
    rows[0], alone[0]
  );
  for (a, b) in rows[0].values.iter().zip(&alone[0].values) {
    assert!((a - b).abs() < 1e-4, "{:?} vs {:?}", rows[0], alone[0]);
  }
  assert!(rows[1].is_empty(), "{:?}", rows[1]);
}
