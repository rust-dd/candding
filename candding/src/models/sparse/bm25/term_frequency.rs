//! `Qdrant/bm25`'s own term-frequency saturation, at the constants `bm25.py` declares for itself rather than the
//! ones `Qdrant/minicoil-v1` declares for itself (`models::sparse::minicoil::term_frequency`).
//!
//! Both models share the shape `count·(k+1) / (count + k·(1 - b + b·doc_len/avg_len))`
//! (`fastembed/sparse/bm25.py::_term_frequency`, read directly in this session, not only cited from a prior
//! measurement) and both use `k = 1.2, b = 0.75`. They do not share `avg_len`: this model's own default is 256.0
//! (`Bm25.__init__`'s own `avg_len: float = 256.0` argument), minicoil's is 150.0. `minicoil::term_frequency`'s
//! own doc comment already declared the two independently for exactly this reason — "a future bm25 port cannot
//! silently inherit this model's average length by reaching for what looks like the same formula" — so this
//! module does the same in the other direction: its own `K`/`B`/`AVERAGE_LENGTH` are declared here, not imported
//! or derived from minicoil's, even though `K` and `B` happen to carry the same numbers today.
//!
//! `count` is the number of occurrences of one stemmed token within a document; `doc_len` is the total number of
//! surviving stemmed tokens in that same document (`fastembed/sparse/bm25.py::_term_frequency`'s own
//! `doc_len = len(tokens)`, where `tokens` is the already-filtered, already-stemmed list `_stem` returned) — not
//! the raw pre-filter token count, and not the count of distinct stems.

/// BM25's own tf-saturation curvature constant. Declared independently of `minicoil::term_frequency::K`, which
/// happens to carry the same value today; see this module's own doc comment for why that is not shared.
pub(crate) const K: f32 = 1.2;

/// BM25's own length-normalization strength. Declared independently of `minicoil::term_frequency::B` for the
/// same reason as `K`.
pub(crate) const B: f32 = 0.75;

/// `Qdrant/bm25`'s own declared average document length, in surviving stemmed tokens — **not** minicoil's 150.0.
/// Measured directly from `fastembed/sparse/bm25.py`'s own `Bm25.__init__` default argument, read in this
/// session.
pub(crate) const AVERAGE_LENGTH: f32 = 256.0;

/// `count·(k+1) / (count + k·(1 - b + b·doc_len/avg_len))`, evaluated at this model's own `K`, `B` and
/// `AVERAGE_LENGTH`. Never called with `count == 0`: a stem this model emits an entry for occurred at least once,
/// by construction, so there is no zero-count division to guard against here — `doc_len == 0` never arises
/// either, for the same reason a row with no surviving stems never reaches this function at all.
pub(crate) fn saturation(count: u32, doc_len: u32) -> f32 {
  let count = count as f32;
  let doc_len = doc_len as f32;
  count * (K + 1.0) / (count + K * (1.0 - B + B * doc_len / AVERAGE_LENGTH))
}

#[cfg(test)]
mod tests {
  use super::*;

  /// At `doc_len == AVERAGE_LENGTH` the length-normalization term collapses to exactly 1, so the whole
  /// denominator is `count + k`, and at `count == 1` that makes the ratio `(k+1)/(1+k) == 1` — an exact boundary,
  /// not one that needs float tolerance.
  #[test]
  fn a_single_occurrence_at_the_average_length_weighs_exactly_one() {
    assert_eq!(saturation(1, 256), 1.0);
  }

  /// Pinned against a real run of the hand-reconstructed reference pipeline in this session (`bm25_reference.py`,
  /// `mmh3`/`py_rust_stemmers` already installed, no new package): the `short` fixture's six surviving stems each
  /// occur once in a six-token document, giving `1·2.2 / (1 + 1.2·(0.25 + 0.75·6/256))` on every one of them.
  #[test]
  fn matches_a_real_reference_run_on_the_short_fixture() {
    let got = saturation(1, 6);
    assert!((got - 1.665_286_8).abs() < 1e-5, "{got}");
  }

  /// A document shorter than the average discounts less (the length term is below 1), so one occurrence in a
  /// short document weighs more than one occurrence at the average length.
  #[test]
  fn a_shorter_than_average_document_weighs_a_single_occurrence_higher() {
    let short = saturation(1, 1);
    let at_average = saturation(1, 256);
    assert!(short > at_average, "{short} vs {at_average}");
  }

  /// This model's own average length is not minicoil's: the same `(count, doc_len)` input must saturate to a
  /// different value under each model's own constant, or the two modules are accidentally sharing a formula
  /// rather than independently declaring one.
  #[test]
  fn differs_from_minicoils_own_average_length_at_the_same_input() {
    let bm25 = saturation(1, 200);
    let minicoil = crate::models::sparse::minicoil::term_frequency::saturation(1, 200);
    assert_ne!(bm25, minicoil);
  }
}
