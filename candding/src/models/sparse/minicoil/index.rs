//! The two ways a resolved (or unresolved) word becomes a sparse index.
//!
//! A word minicoil's own vocabulary recognizes gets a dense index: its one-based id times the model's four-wide
//! per-word output, plus the component. A word it does not recognize falls back to a hash of the stemmed word
//! — *not* the same hash `Qdrant/bm25` publishes, despite what this model's own README says (it names bm25's
//! "1D score" as the fallback). Both start from the same `abs(murmur3_x86_32(stem, seed=0))`, computed the way
//! Python's signed `mmh3.hash` computes it, but minicoil then reduces that modulo a constant and adds a shift,
//! where bm25's own `compute_token_id` does neither
//! (`fastembed/sparse/utils/sparse_vectors_converter.py::unkn_word_token_id` vs. `fastembed/sparse/bm25.py::
//! compute_token_id`, read directly from the reference). `hashed_index` and `bm25_hash` are written and tested
//! as two independent functions for exactly this reason: neither calls the other, so a port that collapsed them
//! back into "one hash" cannot compile by accident.

use super::stemmer::stem;

/// Per-word output width of minicoil's dedicated `(19125, 512, 4)` head matrix: every recognized word gets four
/// consecutive sparse entries, one per component of its own small projection. The matrix's first dimension is
/// the word count plus the reserved unrecognized id 0, not the word count alone — see
/// `VOCAB_SIZE_INCLUDING_UNRECOGNIZED`'s own doc for why the two are easy to conflate and must not be.
pub const EMBEDDING_SIZE: u32 = 4;

const GAP: u32 = 32_000;

/// The reference's own `unknown_words_shift` is computed from `VocabResolver.vocab_size()`, which returns
/// `len(words) + 1` — one more than the real word count, reserving a conceptual id 0 for "unrecognized" — not
/// from how many words are actually denseable. Measured directly against the real
/// `minicoil.triplet.model.vocab` in this session: 19124 real words, so `vocab_size` is 19125 and this
/// constant, not 19124, is what `SHIFT` below has to be built from; using 19124 here would compute a different
/// (and wrong) shift. `pub(super)` rather than private: `head::MiniCoilSparse::new`'s own error message names this
/// number for a human reading it, alongside the collision check built from `SHIFT` below.
pub(super) const VOCAB_SIZE_INCLUDING_UNRECOGNIZED: u32 = 19_125;

/// `((vocab_size * embedding_size) // GAP + 2) * GAP` in the reference
/// (`sparse_vectors_converter.py::embedding_to_vector`'s `unknown_words_shift`) — with this model's numbers,
/// `((19125 * 4) // 32000 + 2) * 32000 = 128000`. Chosen so the hashed range it starts, `[SHIFT, i32::MAX)`,
/// cannot collide with the dense range (see `dense_index`). `pub(super)` rather than private: this is a fixed,
/// compiled-in number, not derived from whatever matrix a caller actually loads, so `head::MiniCoilSparse::new`
/// checks a loaded matrix's own row count against it directly — a matrix and a vocabulary file can grow
/// together and stay self-consistent with each other while a dense index built from the grown vocabulary still
/// climbs past this fixed boundary and collides with the hashed range.
pub(super) const SHIFT: u32 = (VOCAB_SIZE_INCLUDING_UNRECOGNIZED * EMBEDDING_SIZE / GAP + 2) * GAP;

/// `INT32_MAX - shift` in the reference: the modulus the hashed value is reduced into before `SHIFT` is added.
const RANGE: u32 = i32::MAX as u32 - SHIFT;

/// The dense index a recognized word writes at, one entry per `0..EMBEDDING_SIZE` component:
/// `word_id * EMBEDDING_SIZE + component`, `word_id` being the one-based id `vocab::Vocab::resolve` returns.
/// For this model's real vocabulary (19124 words) this lands in `4..=76499`. The design note that first
/// described this range states `4` to `76503`, the same formula evaluated at `word_id = 19125` — one past this
/// vocabulary's real last id, `19124` — rather than at the real boundary; see the phase-3c-part-2 report for
/// the measurement behind this discrepancy.
pub fn dense_index(word_id: u32, component: u32) -> u32 {
  word_id * EMBEDDING_SIZE + component
}

/// The index an unrecognized word falls back to: `SHIFT + abs(murmur3_x86_32(stem(word))) % RANGE`. `word` is
/// stemmed inside this function, mirroring the reference's own `unkn_word_token_id`, which likewise receives an
/// already-assembled word and does only the hashing — stemming happens one call earlier there
/// (`clean_words`) and happens inside this function here, but in both cases hashing and stemming stay two
/// separate steps, and neither assumes the other already ran.
pub fn hashed_index(word: &str) -> u32 {
  SHIFT + murmur_abs_hash(&stem(word)) % RANGE
}

/// `Qdrant/bm25`'s own out-of-vocabulary index (`compute_token_id`): the absolute murmur hash of the stemmed
/// word, with no modulo and no shift. candding does not implement bm25 as a model — no tokenizer, no stopword
/// handling, no term-frequency formula for it exists here — this function exists only so `hashed_index` can be
/// tested against the one thing bm25 and minicoil's fallback genuinely share, and proven to disagree on
/// everything past that shared step.
pub fn bm25_hash(word: &str) -> u32 {
  murmur_abs_hash(&stem(word))
}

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
fn murmur_abs_hash(word: &str) -> u32 {
  let raw = murmur3::murmur3_32(&mut std::io::Cursor::new(word.as_bytes()), 0)
    .expect("reading from an in-memory byte slice cannot fail");
  (raw as i32).unsigned_abs()
}

#[cfg(test)]
mod tests;
