//! The term-frequency half of BM25's own saturation formula, at the constants `Qdrant/minicoil-v1` declares for
//! itself rather than the ones `Qdrant/bm25` declares for itself.
//!
//! Both models share the shape `count·(k+1) / (count + k·(1 - b + b·doc_len/avg_len))`
//! (`fastembed/sparse/bm25.py::_term_frequency`, read in full in `.superpowers/sdd/phase-3c-facts.md` §1.3), and
//! both use `k = 1.2, b = 0.75`. They do not share `avg_len`: bm25's own default is 256.0
//! (`bm25.py`'s own default argument), minicoil's is 150.0 (`minicoil.py`'s own default argument, read in the
//! same facts file, §3.3 point 5). candding has no bm25 model to accidentally share this constant with — the
//! facts file's own non-goals section is why — but the two numbers are declared independently here rather than
//! one derived from the other, so a future bm25 port cannot silently inherit this model's average length by
//! reaching for what looks like the same formula.
//!
//! `count` is a count of whole, reconstructed *words* that share one identity — a resolved vocabulary id for a
//! recognized word, or a stem for one that fell back to a hash — not a count of subword tokens; `doc_len` is the
//! same word-level count summed over every identity in the row, which is what "computed over the word-level
//! (post-reconstruction) counts" (`phase-3c-facts.md` §3.3 point 5) rules out counting at the token level.

/// BM25's own tf-saturation curvature constant, shared by minicoil and bm25 alike; neither model exposes it as
/// configurable.
pub const K: f32 = 1.2;

/// BM25's own length-normalization strength, shared by minicoil and bm25 alike.
pub const B: f32 = 0.75;

/// minicoil's own declared average document length, in resolved words — **not** bm25's 256.0. Measured directly
/// from `fastembed/sparse/minicoil.py`'s own `_term_frequency` default argument (`phase-3c-facts.md` §3.3 point
/// 5); the two models' averages differ because they are separate, independently-tuned defaults, not the same
/// number read from two places.
pub const AVERAGE_LENGTH: f32 = 150.0;

/// `count·(k+1) / (count + k·(1 - b + b·doc_len/avg_len))`, evaluated at this model's own `K`, `B` and
/// `AVERAGE_LENGTH`. Never called with `count == 0`: a term this model emits an entry for is, by construction,
/// a term that occurred at least once, so there is no zero-count case here to guard against a
/// division that cannot occur — `doc_len == 0` never arises either, for the same reason (a row with no
/// surviving terms never reaches this function at all).
pub fn saturation(count: u32, doc_len: u32) -> f32 {
  let count = count as f32;
  let doc_len = doc_len as f32;
  count * (K + 1.0) / (count + K * (1.0 - B + B * doc_len / AVERAGE_LENGTH))
}

#[cfg(test)]
mod tests {
  use super::*;

  /// At `doc_len == AVERAGE_LENGTH` the length-normalization term collapses to exactly 1, so the whole
  /// denominator is `count + k`, and at `count == 1` that makes the ratio `(k+1)/(1+k) == 1` regardless of `k`
  /// or `b` — a clean, exact boundary rather than one that needs float tolerance.
  #[test]
  fn a_single_occurrence_at_the_average_length_weighs_exactly_one() {
    assert_eq!(saturation(1, 150), 1.0);
  }

  /// Same boundary, `count == 3`: the denominator is still `count + k = 4.2`, so the result is `3·2.2/4.2`,
  /// checked to a tight tolerance rather than asserted exact since the division is no longer even.
  #[test]
  fn repeated_occurrences_at_the_average_length_scale_by_the_bm25_ratio() {
    let got = saturation(3, 150);
    let want = 3.0 * 2.2 / 4.2;
    assert!((got - want).abs() < 1e-6, "{got} vs {want}");
  }

  /// A document shorter than the average discounts less (the length term is below 1), so one occurrence in a
  /// one-word document weighs more than one occurrence at the average length above.
  #[test]
  fn a_shorter_than_average_document_weighs_a_single_occurrence_higher() {
    let short = saturation(1, 1);
    let at_average = saturation(1, 150);
    assert!(short > at_average, "{short} vs {at_average}");
  }

  /// Pinned against hand arithmetic at inputs this model's own default port is likely to see often: one
  /// occurrence in a five-word row. `1 - 0.75 + 0.75·5/150 = 0.25 + 0.025 = 0.275`; denominator
  /// `1 + 1.2·0.275 = 1.33`; result `2.2/1.33`.
  #[test]
  fn matches_hand_arithmetic_at_a_short_row() {
    let got = saturation(1, 5);
    let want = 2.2 / 1.33;
    assert!((got - want).abs() < 1e-5, "{got} vs {want}");
  }
}
