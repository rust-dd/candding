use std::cmp::Reverse;

use super::*;

#[test]
fn value_returns_the_number_it_was_built_from() {
  let score = RerankScore::new(3.5);
  assert_eq!(score.value(), 3.5);
}

/// The type's own reason to wrap a bare `f32`: a caller reranking a list sorts by score, best match first. This
/// proves the whole round trip works with nothing but a stdlib sort and `Reverse` — no `partial_cmp().unwrap()`
/// anywhere in a caller's own code.
#[test]
fn sorting_descending_ranks_the_best_match_first() {
  let mut scores = [
    RerankScore::new(-11.25),
    RerankScore::new(8.85),
    RerankScore::new(0.0),
  ];
  scores.sort_by_key(|s| Reverse(*s));
  assert_eq!(
    scores.iter().map(RerankScore::value).collect::<Vec<_>>(),
    vec![8.85, 0.0, -11.25]
  );
}

/// `f32` alone has no total order (`NaN` is neither less than, greater than, nor equal to anything, itself
/// included), which is exactly the footgun `RerankScore::cmp` exists to remove: this proves comparing and
/// sorting a `NaN`-carrying score never panics, unlike a naive `partial_cmp(..).unwrap()` at the call site would.
#[test]
fn a_nan_score_compares_and_sorts_without_panicking() {
  let nan = RerankScore::new(f32::NAN);
  let ordinary = RerankScore::new(1.0);
  let _ = nan.cmp(&ordinary);
  let mut scores = [ordinary, nan, RerankScore::new(-1.0)];
  scores.sort();
  assert_eq!(scores[0].value(), -1.0);
  assert_eq!(scores[1].value(), 1.0);
  assert!(scores[2].value().is_nan());
}

/// `ScoreActivation` derives the same `Serialize`/`Deserialize` shape every other per-checkpoint convention enum
/// in this crate does (`multi_vector::MaskedRowFill`, `multi_vector::ScoreReduction`), since a future
/// `RerankDescriptor` needs the identical round trip those two already prove for their own catalogs.
#[test]
fn score_activation_serializes_snake_case() {
  assert_eq!(
    serde_json::to_string(&ScoreActivation::Identity).unwrap(),
    "\"identity\""
  );
  assert_eq!(
    serde_json::from_str::<ScoreActivation>("\"sigmoid\"").unwrap(),
    ScoreActivation::Sigmoid
  );
}

/// `Identity` returns its input unchanged, including a sign and a magnitude far outside `(0, 1)` — the trap the
/// milestone names by name: a raw logit and a probability are both plausible numbers in the same range, so this
/// proves `Identity` does not accidentally squash anything the way a bug that swapped the two variants would.
#[test]
fn identity_returns_the_raw_value_unchanged() {
  assert_eq!(ScoreActivation::Identity.apply(8.845_856), 8.845_856);
  assert_eq!(ScoreActivation::Identity.apply(-11.245_562), -11.245_562);
}

/// `Sigmoid` bounds its output to `(0, 1)` and agrees with the textbook formula at a value with no closed-form
/// shortcut, checked against a value computed independently (Python's `1 / (1 + math.exp(-8.8458557))`) rather
/// than reconstructed from the same expression this method itself uses.
#[test]
fn sigmoid_bounds_the_value_to_zero_one_and_matches_the_textbook_formula() {
  assert_eq!(ScoreActivation::Sigmoid.apply(0.0), 0.5);
  let relevant = ScoreActivation::Sigmoid.apply(8.845_856);
  assert!((relevant - 0.999_856_04).abs() < 1e-6, "{relevant}");
  let irrelevant = ScoreActivation::Sigmoid.apply(-11.245_562);
  assert!((irrelevant - 0.000_013_065).abs() < 1e-7, "{irrelevant}");
  for raw in [-1000.0f32, 1000.0] {
    let bounded = ScoreActivation::Sigmoid.apply(raw);
    assert!((0.0..=1.0).contains(&bounded), "{raw} -> {bounded}");
  }
}
