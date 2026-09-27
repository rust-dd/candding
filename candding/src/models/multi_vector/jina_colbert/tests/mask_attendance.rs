//! `attends_to_mask_tokens` is the fourth per-checkpoint convention this milestone's own brief names directly:
//! `jinaai/jina-colbert-v2`'s own self-attention can see the `[MASK]`-expansion positions a padded query carries
//! past its real content, where both `StanfordColbert` checkpoints cannot. These tests prove `query_attention_mask`
//! reads the field rather than a head-wide constant, the same trap `.superpowers/sdd/phase-4a-review.md` (I1)
//! already found once for `keeps_cls_row`/`normalize`/`projection_bias` — a field that looked load-bearing and
//! was never read. Reverting the `if self.attends_to_mask_tokens` branch in `query_attention_mask` to always
//! return `attention_mask.clone()` (the mutation this milestone must show these fail under, then revert) fails
//! `attends_to_mask_tokens_true_makes_every_position_attendable` below: it would assert the returned mask is all
//! ones and get back the original `[1, 1, 1, 0, 0]` instead.
//!
//! `.superpowers/sdd/phase-4b-review.md`, I3: none of the tests above call `query_attention_mask` *through*
//! `forward_query`, so they cannot tell "the field is read" apart from "the field is read, but `forward_query`
//! stopped calling the method that reads it" — deleting that call and passing `input` straight through leaves
//! every test above green. `forward_query_actually_calls_query_attention_mask` below closes that: it drives a
//! real one-layer encoder (so the mask can change what self-attention computes, unlike every `dummy_encoder`
//! above) through the full trait method and compares it against two independently-assembled computations built
//! from the same private pieces — the same shape `model/tests/fused_qkv.rs` already uses to pin a call chain
//! rather than a leaf function in isolation.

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

/// A real one-layer encoder, `num_hidden_layers: 1` unlike every `dummy_encoder` in this module's parent, so
/// self-attention actually runs and a padding mask can change what it computes. Weights are the ordinary
/// `VarMap`-backed random init every unit test in this family uses (`attention.rs`'s own doc explains the init
/// hints that makes non-degenerate) — never hand-set to a specific value, because this test compares two
/// computations against each other within one run rather than against a precomputed expected number, so what the
/// random weights actually are does not matter.
fn one_layer_encoder(hidden_size: usize) -> XlmRobertaFlashModel {
  let config = XlmRobertaFlashConfig {
    num_hidden_layers: 1,
    ..tiny_config(hidden_size)
  };
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
  XlmRobertaFlashModel::load(config, vb, Some(PositionScheme::Rotary)).unwrap()
}

/// `.superpowers/sdd/phase-4b-review.md`, I3: proves `forward_query` itself calls `query_attention_mask` rather
/// than passing `input.attention_mask` straight through to the encoder — the one link none of the tests above
/// reach, since they all call `query_attention_mask` directly. `actual` (through the public trait method) is
/// compared against two computations assembled by hand from the same private pieces (`model.encoder`, itself
/// reachable because this test lives in a descendant module): `expected`, built by replacing the mask with all
/// ones before calling the encoder exactly the way a correct `forward_query` must, and `unchanged`, built from
/// the padded mask exactly as it arrived — what `forward_query` would return if its own call to
/// `query_attention_mask` were deleted and `input` passed straight through. A `forward_query` with that call
/// deleted would make `actual` equal `unchanged` and this test would catch it by failing the first assertion;
/// a `forward_query` that never changed anything about the mask at all would additionally fail to differ from
/// `unchanged`, which the second assertion catches independently.
#[test]
fn forward_query_actually_calls_query_attention_mask() {
  // `hidden_size: 8`, not `2`: `LayerNorm`'s own zero-mean/unit-variance constraint leaves a 2-wide vector almost
  // no room to differ (two constraints on two numbers pins the pair up to a sign), so norm2's own output barely
  // moved between the masked and unmasked cases at that width — a real, if tiny, difference, but one an f32
  // ULP away from the mask having had no effect at all. Eight dimensions gives it room to show.
  let model = JinaColbert {
    encoder: one_layer_encoder(8),
    weight: Tensor::eye(8, DType::F32, &Device::Cpu).unwrap(),
    bias: None,
    punctuation_ids: HashSet::new(),
    dim: 8,
    normalize: false,
    keeps_cls_row: true,
    attends_to_mask_tokens: true,
  };
  let input_ids = Tensor::from_vec(vec![5u32, 6, 0, 0], (1, 4), &Device::Cpu).unwrap();
  let attention_mask = Tensor::from_vec(vec![1u32, 1, 0, 0], (1, 4), &Device::Cpu).unwrap();
  let token_type_ids = input_ids.zeros_like().unwrap();
  let lengths = vec![2usize];
  let input = EncoderInput {
    input_ids: &input_ids,
    attention_mask: &attention_mask,
    token_type_ids: &token_type_ids,
    lengths: &lengths,
  };

  let actual = model.forward_query(&input).unwrap();

  let ones_mask = Tensor::ones_like(&attention_mask).unwrap();
  let all_attendable = EncoderInput {
    input_ids: &input_ids,
    attention_mask: &ones_mask,
    token_type_ids: &token_type_ids,
    lengths: &lengths,
  };
  let expected_hidden = model.encoder.forward(&all_attendable).unwrap();
  let expected = model.select_query_rows(&expected_hidden).unwrap();

  let unchanged_hidden = model.encoder.forward(&input).unwrap();
  let unchanged = model.select_query_rows(&unchanged_hidden).unwrap();

  let actual_rows: Vec<f32> = actual[0].rows().flatten().copied().collect();
  let expected_rows: Vec<f32> = expected[0].rows().flatten().copied().collect();
  let unchanged_rows: Vec<f32> = unchanged[0].rows().flatten().copied().collect();

  for (a, e) in actual_rows.iter().zip(expected_rows.iter()) {
    assert!(
      (a - e).abs() < 1e-6,
      "forward_query must match an all-ones-mask forward pass bit for bit: {actual_rows:?} vs {expected_rows:?}"
    );
  }
  let differs_from_unchanged = actual_rows
    .iter()
    .zip(unchanged_rows.iter())
    .any(|(a, u)| (a - u).abs() > 1e-6);
  assert!(
    differs_from_unchanged,
    "forward_query must differ from a forward pass over the unchanged, still-padded mask: \
     {actual_rows:?} vs {unchanged_rows:?}"
  );
}
