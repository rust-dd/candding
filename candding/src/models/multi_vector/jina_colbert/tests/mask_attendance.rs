//! `attends_to_mask_tokens` is the fourth per-checkpoint convention this milestone's own brief names directly:
//! `jinaai/jina-colbert-v2`'s own self-attention can see the `[MASK]`-expansion positions a padded query carries
//! past its real content, where both `StanfordColbert` checkpoints cannot. These tests prove `query_attention_mask`
//! reads the field rather than a head-wide constant, the same trap `.superpowers/sdd/phase-4a-review.md` (I1)
//! already found once for `keeps_cls_row`/`normalize`/`projection_bias` — a field that looked load-bearing and
//! was never read. Reverting the `if self.attends_to_mask_tokens` branch in `query_attention_mask` to always
//! return `attention_mask.clone()` (the mutation this milestone must show these fail under, then revert) fails
//! `attends_to_mask_tokens_true_makes_every_position_attendable` below: it would assert the returned mask is all
//! ones and get back the original `[1, 1, 1, 0, 0]` instead.

use super::*;

/// `true` (this checkpoint's own registered value) replaces a mask with real zeros — the `[MASK]`-expansion fill
/// positions of a padded query — with a mask of all ones: every position, fill positions included, becomes
/// attendable to every other position's self-attention.
#[test]
fn attends_to_mask_tokens_true_makes_every_position_attendable() {
  let model = identity_head(2, HashSet::new());
  assert!(model.attends_to_mask_tokens, "identity_head's own default");
  let attention_mask = Tensor::new(&[[1u32, 1, 1, 0, 0]], &Device::Cpu).unwrap();
  let effective = model.query_attention_mask(&attention_mask).unwrap();
  let values = effective.to_vec2::<u32>().unwrap();
  assert_eq!(
    values,
    vec![vec![1u32, 1, 1, 1, 1]],
    "attends_to_mask_tokens:true must make every position attendable, fill positions included"
  );
}

/// `false` (both `StanfordColbert` checkpoints' own registered value) leaves the mask exactly as the tokenizer
/// built it: the `[MASK]`-expansion fill positions stay unattendable, the behaviour `stanford_colbert::
/// StanfordColbert::select_query_rows`'s own doc relies on the ordinary padding mask already providing for free.
#[test]
fn attends_to_mask_tokens_false_leaves_the_mask_unchanged() {
  let model = head(
    Tensor::eye(2, DType::F32, &Device::Cpu).unwrap(),
    HashSet::new(),
    2,
    true,
    false,
  );
  assert!(!model.attends_to_mask_tokens);
  let attention_mask = Tensor::new(&[[1u32, 1, 1, 0, 0]], &Device::Cpu).unwrap();
  let effective = model.query_attention_mask(&attention_mask).unwrap();
  let values = effective.to_vec2::<u32>().unwrap();
  assert_eq!(
    values,
    vec![vec![1u32, 1, 1, 0, 0]],
    "attends_to_mask_tokens:false must leave the fill positions unattendable"
  );
}

/// The shape and dtype of a real, all-real-token mask (nothing padded) survive unchanged either way — a
/// degenerate input this function must not mishandle just because there is nothing to change.
#[test]
fn a_mask_with_no_padding_is_unaffected_by_either_setting() {
  let attention_mask = Tensor::new(&[[1u32, 1, 1, 1]], &Device::Cpu).unwrap();
  for attends in [true, false] {
    let model = head(
      Tensor::eye(2, DType::F32, &Device::Cpu).unwrap(),
      HashSet::new(),
      2,
      true,
      attends,
    );
    let effective = model.query_attention_mask(&attention_mask).unwrap();
    assert_eq!(
      effective.to_vec2::<u32>().unwrap(),
      vec![vec![1u32, 1, 1, 1]],
      "attends_to_mask_tokens:{attends} with nothing padded"
    );
  }
}
