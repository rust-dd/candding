//! `Qdrant/bm25`'s own hash, `compute_token_id`: the absolute murmur hash of an already-stemmed word, no modulo,
//! no shift, and no stemming inside this module either. Originally kept inside `minicoil::index` "only to prove
//! the two disagree," back when this crate had one hash-fallback head; moved here, alongside the primitive it
//! shares with `minicoil`'s own `hashed_index`, once `bm42` needed the identical stemming-then-hashing pattern
//! rather than a second copy of it — `bm42::pooling::pool_row` is `bm25_hash`'s first real caller, which is why
//! this module is private (`mod hash;` in `sparse/mod.rs`) and `bm25_hash` itself is `pub(crate)` rather than
//! fully `pub`: nothing outside this crate has ever named it, unlike before this head existed, when it was
//! `pub` only because it happened to sit inside two other `pub mod`s with nothing that needed it tighter.
//!
//! `hashed_index` and `bm25_hash` stay two independent call sites for the same reason they always have: neither
//! calls the other, so a port that collapsed them back into "one hash" cannot compile by accident
//! (`fastembed/sparse/utils/sparse_vectors_converter.py::unkn_word_token_id` vs. `fastembed/sparse/bm25.py::
//! compute_token_id`, read directly from the reference — both start from the same
//! `abs(murmur3_x86_32(stem, seed=0))`, computed the way Python's signed `mmh3.hash` computes it, but minicoil's
//! own fallback then reduces that value modulo a constant and adds a shift, where bm25's own `compute_token_id`
//! does neither).

/// `abs(mmh3.hash(word, seed=0, signed=True))`. Python's `mmh3.hash` returns the 32-bit murmur output
/// reinterpreted as a *signed* integer, and `abs()` on that is not the same value as the raw unsigned output:
/// for a hash whose high bit is set, the two differ by more than a relabeling — e.g. the stemmed word `"bat"`
/// measures raw-unsigned `2766384183` against the correct `1528583113` (both pinned in this module's tests).
/// `i32::unsigned_abs` computes the mathematical absolute value into a `u32` without the panic `i32::abs` would
/// raise on `i32::MIN`, matching Python's arbitrary-precision `abs()` exactly rather than merely resembling it.
///
/// `murmur3::murmur3_32` reads from anything implementing `Read` rather than taking a byte slice directly, so a
/// word's bytes are wrapped in a `Cursor` first; reading an in-memory `&[u8]` cannot fail, so the `io::Result`
/// it returns is unwrapped rather than threaded through this function's own signature.
pub(crate) fn murmur_abs_hash(word: &str) -> u32 {
  let raw = murmur3::murmur3_32(&mut std::io::Cursor::new(word.as_bytes()), 0)
    .expect("reading from an in-memory byte slice cannot fail");
  (raw as i32).unsigned_abs()
}

/// `Qdrant/bm25`'s own out-of-vocabulary index, `compute_token_id`, transcribed at the same width the reference
/// gives it: `abs(mmh3.hash(token))`, nothing else. **This function does not stem `word` itself** — the
/// reference calls it only after its own stemming step already ran (`Bm25._term_frequency`, never inside
/// `compute_token_id` itself), so a caller stems first and hands in the result; stemming an already-stemmed word
/// a second time here is not assumed to be a no-op, the same caution `minicoil`'s own `UnrecognizedGroup`
/// documents for its `representative` field. `bm42::pooling::pool_row` and `pool_query_row` both stem once, keep
/// the stem as their own max-fold key or hash-set member, and pass that same stem here — never the raw surface
/// word.
pub(crate) fn bm25_hash(word: &str) -> u32 {
  murmur_abs_hash(word)
}

#[cfg(test)]
mod tests {
  use super::*;

  /// `murmur_abs_hash` on a stem whose raw murmur output is positive as a signed 32-bit integer (high bit clear):
  /// here the correct signed-then-abs value and the raw unsigned reinterpretation coincide, `87364033` either
  /// way — measured against Python's `mmh3.hash("fruit", seed=0, signed=True) == 87364033` in Phase 3c.
  /// An implementation that skipped the signed reinterpretation entirely would still pass on an input like this one.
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

  /// `bm25_hash` does *not* stem: handed the raw surface word `"baseball"` it hashes exactly that string, a
  /// different (and wrong, for both references) number from hashing its stem `"basebal"`. A caller stems first.
  #[test]
  fn bm25_hash_does_not_stem_its_own_input() {
    assert_ne!(bm25_hash("baseball"), 2_068_025_269);
    assert_eq!(bm25_hash("basebal"), 2_068_025_269);
  }
}
