use super::*;

/// The dense index for a known word, at the smallest possible id (`word_id = 1`, `component = 0`, `4`) and at
/// two larger boundaries this function does not distinguish between, because it does not know or care how large
/// the real vocabulary is: `word_id = 19125` — one past this vocabulary's real last id, 19124 — is `76503`, the
/// design spec's own *first*, since-superseded draft figure, not a claim about the real file; `word_id = 19124`
/// (the real last id) is `76499`, the spec's own corrected figure and the real boundary `head::MiniCoilSparse`
/// actually reaches. Pinning both is a property of the arithmetic itself either way — see `dense_index`'s own
/// doc comment and the phase-3c-part-2 report for why the draft and the corrected figure differ.
#[test]
fn dense_index_matches_the_designs_superseded_draft_boundary_and_the_corrected_one() {
  assert_eq!(dense_index(1, 0), 4);
  assert_eq!(dense_index(19125, 3), 76503);
  assert_eq!(dense_index(19124, 3), 76499);
}

/// Real data point, independently reconfirmed in this session against `Qdrant/minicoil-v1`'s own published
/// README and the real `minicoil.triplet.model.vocab`: `"fruit"` is word id 2248 there (list position 2247),
/// and `"bat"` is word id 4708 (list position 4707); the README's own worked example gives their dense indices
/// as `8992..=8995` and `18832..=18835`.
#[test]
fn dense_index_reproduces_the_readme_worked_example() {
  let fruit: Vec<u32> = (0..4).map(|c| dense_index(2248, c)).collect();
  assert_eq!(fruit, vec![8992, 8993, 8994, 8995]);
  let bat: Vec<u32> = (0..4).map(|c| dense_index(4708, c)).collect();
  assert_eq!(bat, vec![18832, 18833, 18834, 18835]);
}

/// Real data point: the README's own worked example for "baseball bat" gives the out-of-vocabulary fallback
/// index for "baseball" as `2068153269`. Independently reconfirmed in this session by running the reference's
/// own stemmer and hash directly: `stem_word("baseball") == "basebal"`, `abs(mmh3.hash("basebal")) ==
/// 2068025269`, and `128000 + 2068025269 % 2147355647 == 2068153269`.
#[test]
fn hashed_index_reproduces_the_readme_worked_example() {
  assert_eq!(hashed_index("baseball"), 2_068_153_269);
}

/// The same word through `bm25_hash`'s own formula — no modulo, no shift — is the plain stemmed hash measured
/// above, `2068025269`: a different number from `hashed_index`'s `2068153269` on the very same input. This is
/// the disagreement the design spec requires: the two functions must produce different indices for a shared
/// input, not merely be capable of it in principle.
#[test]
fn the_two_hash_functions_disagree_on_the_same_word() {
  let word = "baseball";
  assert_eq!(bm25_hash(word), 2_068_025_269);
  assert_ne!(hashed_index(word), bm25_hash(word));
}

/// `murmur_abs_hash` on a stem whose raw murmur output is positive as a signed 32-bit integer (high bit clear):
/// here the correct signed-then-abs value and the raw unsigned reinterpretation coincide, `87364033` either
/// way — measured against Python's `mmh3.hash("fruit", seed=0, signed=True) == 87364033` in this session. A
/// implementation that skipped the signed reinterpretation entirely would still pass on an input like this one.
#[test]
fn murmur_abs_hash_of_a_positive_raw_value_equals_the_raw_value() {
  assert_eq!(murmur_abs_hash("fruit"), 87_364_033);
}

/// `murmur_abs_hash` on a stem whose raw murmur output is negative as a signed 32-bit integer (high bit set):
/// Python's `mmh3.hash("bat", seed=0, signed=True) == -1528583113`, so the correct answer is `1528583113`, not
/// the same bits reinterpreted as an unsigned `u32` (`2766384183`, measured the same way) — the two differ by
/// far more than a relabeling, which is exactly the failure a port that treated the raw murmur output as
/// already-unsigned would produce.
#[test]
fn murmur_abs_hash_of_a_negative_raw_value_is_not_the_raw_unsigned_value() {
  let hash = murmur_abs_hash("bat");
  assert_eq!(hash, 1_528_583_113);
  assert_ne!(hash, 2_766_384_183);
}

/// Pins the derived constants directly: `SHIFT` and `RANGE` are the reference's own numbers for this
/// vocabulary's size, not approximations.
#[test]
fn shift_and_range_match_the_reference_derivation() {
  assert_eq!(SHIFT, 128_000);
  assert_eq!(RANGE, 2_147_355_647);
}
