//! `Qdrant/bm25`'s hash: the absolute murmur3 of an already-stemmed word, no modulo and no shift.
//! miniCOIL's fallback adds both, so `hashed_index` and `bm25_hash` stay separate call sites.

/// `abs(mmh3.hash(word, seed=0, signed=True))`: Python's hash is signed, so the high-bit case differs from the
/// raw unsigned output; `unsigned_abs` also avoids `i32::abs`'s panic on `i32::MIN`.
pub(crate) fn murmur_abs_hash(word: &str) -> u32 {
  let raw = murmur3::murmur3_32(&mut std::io::Cursor::new(word.as_bytes()), 0)
    .expect("reading from an in-memory byte slice cannot fail");
  (raw as i32).unsigned_abs()
}

/// `compute_token_id`: `abs(mmh3.hash(token))`. Callers stem first; this never stems.
pub(crate) fn bm25_hash(word: &str) -> u32 {
  murmur_abs_hash(word)
}

#[cfg(test)]
mod tests {
  use super::*;

  /// Python's `mmh3.hash("fruit", seed=0, signed=True)` is the positive 87364033, so signed and unsigned agree
  /// here and this case alone cannot catch a skipped signed reinterpretation.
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
