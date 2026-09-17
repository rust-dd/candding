//! The two properties `is_causal: false` buys, against the causal ones `tests::mod` already covers: an earlier
//! position can depend on a later token, and only the mask — not causality — keeps a real token from depending on
//! padding.

use super::*;

fn bidirectional_config() -> Qwen3Config {
  let mut config = tiny_config();
  config.is_causal = false;
  config
}

fn bidirectional_model() -> Qwen3Model {
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
  Qwen3Model::load(bidirectional_config(), vb).unwrap()
}

/// The mirror image of `later_tokens_do_not_change_earlier_ones`: there, causality makes it impossible for an
/// earlier position to depend on a later token, whatever that token is. Here the only difference between the two
/// runs is the last token, and an earlier position moves anyway — the property `is_causal: false` exists to buy.
#[test]
fn bidirectional_branch_lets_earlier_positions_attend_to_later_ones() {
  let model = bidirectional_model();
  let a = run(&model, &[vec![2, 5, 7]]);
  let b = run(&model, &[vec![2, 5, 9]]);
  let earlier_position_moved = (0..2).any(|pos| {
    a[0][pos]
      .iter()
      .zip(&b[0][pos])
      .any(|(x, y)| (x - y).abs() > 1e-5)
  });
  assert!(
    earlier_position_moved,
    "an earlier position must see the changed later token under bidirectional attention"
  );
}

/// The mirror image of `right_padding_does_not_change_real_tokens`: there, causality alone keeps the result
/// unchanged even if the padding mask were never built, because a right-padded position never precedes a real one.
/// Here nothing but `AttentionMask::padding` stands between a real token and the batch's padding, on exactly the
/// unequal-length batch shape the reference's own single-vs-batch measurement used.
#[test]
fn bidirectional_branch_excludes_padded_positions() {
  let model = bidirectional_model();
  let alone = run(&model, &[vec![2, 9, 3]]);
  let batched = run(&model, &[vec![2, 5, 7, 8, 3], vec![2, 9, 3]]);
  for (pos, token) in alone[0].iter().enumerate() {
    for (a, b) in token.iter().zip(&batched[1][pos]) {
      assert!((a - b).abs() < 1e-5, "position {pos}: {a} vs {b}");
    }
  }
}
