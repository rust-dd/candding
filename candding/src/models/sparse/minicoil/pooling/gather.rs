//! The recognized-word half of `pool_row`: averaging a resolved word's own hidden states, gathering its
//! dedicated slice out of the per-word matrix, projecting, and normalizing — the counterpart to `clean_words`'
//! own unrecognized-word half, split into its own file for the same reason that one was: each half has its own
//! tensor shape and its own doc to carry without crowding the orchestration in `pool_row` itself.

use std::collections::HashMap;

use candle_core::Tensor;

use super::index;
use super::term_frequency;
use crate::error::Result;

/// `SparseVectorConverter.normalize_vector`'s own floor (`phase-3c-facts.md` §3.3 point 4): a norm below this is
/// clamped up to it rather than divided by, so a resolved word whose gathered projection happens to land at (or
/// numerically indistinguishable from) the zero vector normalizes to zero rather than to `NaN` or `Inf`.
const NORM_FLOOR: f32 = 1e-8;

/// One resolved vocabulary id's running hidden-state sum, pooled the way `avg_by_vocab_ids`
/// (`phase-3c-facts.md` §3.3 point 4) pools it: flatly, over every token position tagged with this id, not as a
/// mean of per-occurrence means. Two occurrences of a one-subword word contribute two positions to the same
/// running sum either way, so the distinction is invisible on this part's own tests and is stated here rather
/// than proven by them; see this part's own report for why a flat pool was chosen over a nested one.
pub(super) struct RecognizedGroup {
  token_sum: Vec<f32>,
  token_count: u32,
  /// Word-level occurrences resolving to this id, the term-frequency count — distinct from `token_count`, which
  /// counts sub-token positions: a single two-subword word occurrence adds 2 to `token_count` and 1 to this.
  /// `pub(super)` rather than a method: `pool_row` increments it once per occurrence, the same direct-field
  /// style `UnrecognizedGroup` uses for the same field one module up.
  pub(super) word_count: u32,
}

impl RecognizedGroup {
  pub(super) fn new(hidden_size: usize) -> Self {
    Self {
      token_sum: vec![0.0; hidden_size],
      token_count: 0,
      word_count: 0,
    }
  }

  pub(super) fn add_token(&mut self, hidden: &[f32]) {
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
/// batched matmul rather than one call per word. See `pooling`'s own module doc for why the result never grows
/// past the source matrix's own size regardless of batch or sequence length.
pub(super) fn pairs(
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
