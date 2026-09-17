//! Per-row pooling: reconstructed words to a finished `SparseEmbedding`, the computation `head::MiniCoilSparse`
//! calls once per row of a batch. Nothing here owns a model; every input arrives by reference, which is what
//! lets the tests below drive it with hand-built tensors instead of a loaded checkpoint.
//!
//! **The memory question this design answers.** minicoil's own per-word matrix, `(19125, 512, 4)` in F32, is
//! `19125 × 512 × 4 × 4 = 156 672 000` bytes resident (≈149.41 MiB) — the same count the design spec derives from
//! the published file's own byte size minus its 128-byte header, so keeping the whole thing loaded costs nothing
//! close to alarming on this project's shared machine.
//!
//! The naive way to consume it is not the same question: gathering a `(512, 4)` slice *per token position*,
//! before any word-level pooling collapses repeated positions and multi-subword spans down to one slice per
//! resolved word, would build a `(batch, seq, 512, 4)` tensor. At this pipeline's own default batch of 8
//! (`embed::sparse::DEFAULT_BATCH_SIZE`) and `jinaai/jina-embeddings-v2-small-en`'s own registered
//! `default_max_length` of 8192 (`registry/jina_bert.rs`'s `jina()` helper), that is
//! `8 × 8192 × 512 × 4 × 4 = 536 870 912` bytes — exactly 512 MiB, more than three times the resident matrix
//! itself, for a tensor that exists only to be reduced away again.
//!
//! `pool_row` never builds that tensor. Word reconstruction and hidden-state averaging happen first, entirely in
//! `Vec<f32>` host memory (`RecognizedGroup`, below), so the only tensor gather this function ever issues,
//! `matrix.index_select` in `recognized_pairs`, selects one row per *distinct resolved word id actually present
//! in this one row* — never per token, never per occurrence, and never across the whole batch at once (each row
//! is gathered and released before the next row's own call). That count cannot exceed the row's own real-token
//! count, `jina-embeddings-v2-small-en`'s own 8192 cap in the worst case, but it also cannot exceed the matrix's
//! own 19124 real rows, since `index_select` can never select more distinct rows than a tensor has: the
//! pessimistic per-row ceiling is therefore `min(8192, 19124) × 512 × 4 × 4 = 67 108 864` bytes, exactly 64 MiB,
//! released before the next row runs. A real row's distinct-word count is ordinarily tens to low hundreds, not
//! thousands, so 64 MiB is a worst case rather than a typical one; gathering the whole batch's distinct words in
//! one call instead of one call per row would tighten this further (a word repeated across rows would be
//! fetched once rather than once per row that contains it), at the cost of a second indirection this
//! implementation does not add, because 64 MiB already leaves ample headroom on the machine this project
//! documents its budgets against.

use std::collections::HashMap;

use candle_core::Tensor;

use super::index;
use super::stemmer::stem;
use super::stopwords::Stopwords;
use super::term_frequency;
use super::vocab::Vocab;
use super::words;
use crate::error::Result;
use crate::sparse::SparseEmbedding;

/// `SparseVectorConverter.normalize_vector`'s own floor (`phase-3c-facts.md` §3.3 point 4): a norm below this is
/// clamped up to it rather than divided by, so a resolved word whose gathered projection happens to land at (or
/// numerically indistinguishable from) the zero vector normalizes to zero rather than to `NaN` or `Inf`.
const NORM_FLOOR: f32 = 1e-8;

/// `SparseVectorConverter.clean_words`'s own `unwanted_tokens` set (`phase-3c-facts.md` §3.3 point 3) is
/// punctuation-general-category **union** these five specials **union** the stopword list; this crate carries
/// only the specials and the stopword list here; general Unicode punctuation filtering is not implemented (see
/// this part's own report). A row that reconstructs a bare `[CLS]`/`[SEP]`/`[PAD]` as its own one-token "word" —
/// which every row does, at minimum, for the two real specials a WordPiece encoding always carries — must not
/// let it fall to the unrecognized-hash path and pollute every row's output with the same spurious index.
const SPECIAL_TOKENS: [&str; 5] = ["[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]"];

fn is_special_token(text: &str) -> bool {
  SPECIAL_TOKENS.contains(&text)
}

/// One resolved vocabulary id's running hidden-state sum, pooled the way `avg_by_vocab_ids`
/// (`phase-3c-facts.md` §3.3 point 4) pools it: flatly, over every token position tagged with this id, not as a
/// mean of per-occurrence means. Two occurrences of a one-subword word contribute two positions to the same
/// running sum either way, so the distinction is invisible on this part's own tests and is stated here rather
/// than proven by them; see this part's own report for why a flat pool was chosen over a nested one.
struct RecognizedGroup {
  token_sum: Vec<f32>,
  token_count: u32,
  /// Word-level occurrences resolving to this id, the term-frequency count — distinct from `token_count`, which
  /// counts sub-token positions: a single two-subword word occurrence adds 2 to `token_count` and 1 to this.
  word_count: u32,
}

impl RecognizedGroup {
  fn new(hidden_size: usize) -> Self {
    Self {
      token_sum: vec![0.0; hidden_size],
      token_count: 0,
      word_count: 0,
    }
  }

  fn add_token(&mut self, hidden: &[f32]) {
    for (sum, value) in self.token_sum.iter_mut().zip(hidden) {
      *sum += value;
    }
    self.token_count += 1;
  }

  /// `token_count` is never 0 when this is called: a group exists only because `add_token` was just called for
  /// every position in a non-empty `Word::tokens` range, so the mean is always over at least one position.
  fn average(&self) -> Vec<f32> {
    let count = self.token_count as f32;
    self.token_sum.iter().map(|sum| sum / count).collect()
  }
}

/// An unrecognized word's identity for grouping repeats: the *stem*, not the raw surface text, because
/// `index::hashed_index` hashes the stem — two surface forms sharing a stem land at the same output index
/// regardless of how this function groups them, so counting them apart would produce two term-frequency values
/// for one index and let `SparseEmbedding::from_pairs`'s max-fold pick between them arbitrarily. `representative`
/// keeps one original (unstemmed) surface form to hand to `hashed_index`, which stems internally; stemming the
/// already-stemmed key a second time is not assumed to be a no-op.
struct UnrecognizedGroup {
  representative: String,
  word_count: u32,
}

/// `tanh` output divided by its own L2 norm, floored at `NORM_FLOOR` first so a near-zero vector normalizes to
/// zero rather than to `NaN`. `x` is `(n, embedding_size)`; the norm is taken over axis 1 and kept for the
/// broadcast division.
fn l2_normalize(x: &Tensor) -> Result<Tensor> {
  let floor = Tensor::new(&[NORM_FLOOR], x.device())?;
  let norm = x.sqr()?.sum_keepdim(1)?.sqrt()?.broadcast_maximum(&floor)?;
  Ok(x.broadcast_div(&norm)?)
}

/// The one tensor operation this whole model needed that candding never had: a gather of one `(hidden,
/// embedding_size)` slice per distinct resolved word actually present, batched into one `index_select` and one
/// batched matmul rather than one call per word. See this module's own doc for why the result never grows past
/// the source matrix's own size regardless of batch or sequence length.
fn recognized_pairs(
  groups: &HashMap<u32, RecognizedGroup>,
  matrix: &Tensor,
  doc_len: u32,
  uniform_weight: bool,
) -> Result<Vec<(u32, f32)>> {
  if groups.is_empty() {
    return Ok(Vec::new());
  }
  let device = matrix.device();
  let hidden_size = matrix.dims()[1];
  let word_ids: Vec<u32> = groups.keys().copied().collect();
  let mut flat_avg = Vec::with_capacity(word_ids.len() * hidden_size);
  for &word_id in &word_ids {
    flat_avg.extend(groups[&word_id].average());
  }
  let ids = Tensor::from_vec(word_ids.clone(), word_ids.len(), device)?;
  let avg = Tensor::from_vec(flat_avg, (word_ids.len(), hidden_size), device)?;
  let gathered = matrix.index_select(&ids, 0)?;
  let projected = avg.unsqueeze(1)?.matmul(&gathered)?.squeeze(1)?;
  let normalized = l2_normalize(&projected.tanh()?)?;
  let values = normalized.to_vec2::<f32>()?;
  let mut pairs = Vec::with_capacity(word_ids.len() * index::EMBEDDING_SIZE as usize);
  for (row, &word_id) in values.iter().zip(&word_ids) {
    let tf = if uniform_weight {
      1.0
    } else {
      term_frequency::saturation(groups[&word_id].word_count, doc_len)
    };
    for (component, &value) in row.iter().enumerate() {
      pairs.push((index::dense_index(word_id, component as u32), value * tf));
    }
  }
  Ok(pairs)
}

/// One `(hash index, term-frequency weight)` pair per distinct unrecognized stem — never a 4-wide block, since
/// an unrecognized word never reaches the per-word matrix at all (`phase-3c-facts.md` §3.3 point 6).
fn unrecognized_pairs(
  groups: &HashMap<String, UnrecognizedGroup>,
  doc_len: u32,
  uniform_weight: bool,
) -> Vec<(u32, f32)> {
  groups
    .values()
    .map(|group| {
      let tf = if uniform_weight {
        1.0
      } else {
        term_frequency::saturation(group.word_count, doc_len)
      };
      (index::hashed_index(&group.representative), tf)
    })
    .collect()
}

/// The whole per-row computation: reconstruct whole words from `token_text.get(id)` looked up per entry of
/// `ids_row`, drop specials and stopwords, resolve each survivor against `vocab`, pool hidden states and count
/// occurrences by resolved identity, then gather, project, `tanh`, normalize and weight the recognized words
/// while hashing and weighting the rest. `uniform_weight` is the one switch between minicoil's two run modes:
/// `false` is the passage path's own term-frequency formula, `true` is the query path's uniform 1.0
/// (`phase-3c-facts.md` §3.3 point 5) — everything else in this function runs identically either way, which is
/// exactly the point: the query path is not a shortcut around the encoder or the per-word matrix, only around
/// this one multiplier.
///
/// `SparseEmbedding::from_pairs` folds the result, which means it also drops any component whose value is not
/// strictly positive. `tanh` followed by L2 normalization can produce a negative component, and the reference
/// keeps it (`values.append(value * tf)`, unconditional, `phase-3c-facts.md` §3.2); candding's own
/// `SparseEmbedding` was established by every prior (`relu`-based, always non-negative) sparse head to carry
/// only positive weights, and that invariant is not this part's to relax. A recognized word with a negative
/// normalized component therefore surfaces with **fewer than `EMBEDDING_SIZE` entries** here, silently, by the
/// same fold every other head already relies on — see this part's own report.
pub(super) fn pool_row(
  hidden_row: &[Vec<f32>],
  ids_row: &[u32],
  token_text: &[String],
  vocab: &Vocab,
  stopwords: &Stopwords,
  matrix: &Tensor,
  uniform_weight: bool,
) -> Result<SparseEmbedding> {
  let hidden_size = matrix.dims()[1];
  let texts: Vec<String> = ids_row
    .iter()
    .map(|&id| token_text.get(id as usize).cloned().unwrap_or_default())
    .collect();
  let mut recognized: HashMap<u32, RecognizedGroup> = HashMap::new();
  let mut unrecognized: HashMap<String, UnrecognizedGroup> = HashMap::new();
  let mut doc_len: u32 = 0;
  for word in words::reconstruct(&texts) {
    if is_special_token(&word.text) || stopwords.contains(&word.text) {
      continue;
    }
    doc_len += 1;
    match vocab.resolve(&word.text) {
      Some(word_id) => {
        let group = recognized
          .entry(word_id)
          .or_insert_with(|| RecognizedGroup::new(hidden_size));
        for position in word.tokens {
          group.add_token(&hidden_row[position]);
        }
        group.word_count += 1;
      }
      None => {
        let stem = stem(&word.text);
        unrecognized
          .entry(stem)
          .or_insert_with(|| UnrecognizedGroup {
            representative: word.text.clone(),
            word_count: 0,
          })
          .word_count += 1;
      }
    }
  }
  let mut pairs = recognized_pairs(&recognized, matrix, doc_len, uniform_weight)?;
  pairs.extend(unrecognized_pairs(&unrecognized, doc_len, uniform_weight));
  Ok(SparseEmbedding::from_pairs(pairs))
}
