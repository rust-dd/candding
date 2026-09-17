//! `naver/splade-code-06B`'s sparse head: the same max-pooled `relu(log1p(logits))` as `splade::SpladeSparse`,
//! decoding straight off the backbone's own tied token embedding table. This checkpoint's published weight file
//! carries no transform, no LayerNorm and no decoder bias at all — `lm_head.weight is embed_tokens.weight` at
//! runtime, and a name search across all 310 tensors matches nothing head-shaped (`.superpowers/sdd/phase-3b-facts.md`
//! §3) — so there is no separate head to load beyond reading that one tensor a second time, the way
//! `SpladeSparse` reads BERT's own tied embedding table rather than deriving it from `BertModel`.
//!
//! The tokenizer this checkpoint ships has no beginning or end token at all, so the empty string produces a
//! hidden state with zero positions rather than the single floor token every other sparse entry's tokenizer
//! still emits. `forward` and `pool_logits` each refuse that shape on their own terms, but only as backstops:
//! `embed::sparse`'s own all-empty-chunk short-circuit is what the shipping pipeline actually reaches first, so
//! neither of these two ever sees a genuinely empty sequence in today's pipeline. They stay because a caller
//! can still reach `SparseModel::forward` or `pool_logits` directly, outside that pipeline — exactly what
//! `tests::empty` does — and candle's own behaviour on a genuinely empty sequence was never measured before
//! this file existed.

use candle_core::DType;
use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Linear;
use candle_nn::VarBuilder;

use crate::error::Result;
use crate::models::Encoder;
use crate::models::EncoderInput;
use crate::models::SparseModel;
use crate::models::qwen3::Qwen3Config;
use crate::models::qwen3::Qwen3Model;
use crate::sparse::SparseEmbedding;

/// The same chunk size as `splade::CHUNK`, over a vocabulary 4.978x larger (151 936 against 30 522): one
/// chunk's own logits at this pipeline's real default batch of 8 are `8 x 64 x 151936 x 4 = 311,164,928` bytes
/// (296.75 MiB), about four times that once `relu`, `affine` and `log` each hold a live copy of their own
/// (~1.19 GiB) — against the existing entry's own ~238 MiB at the same batch and chunk. This number does not
/// grow with `default_max_length`: chunking bounds it to one chunk's own logits regardless of how many chunks
/// the loop below runs, which is `registry::sparse`'s own entry comment's point in choosing that field for a
/// different reason (bounding what an unchunked reproduction of the reference would cost, not this head's own
/// peak memory).
const CHUNK: usize = 64;

/// `naver/splade-code-06B`'s sparse head, built on `qwen3::Qwen3Model`.
pub struct SpladeTiedSparse {
  qwen3: Qwen3Model,
  /// `(vocab, hidden)`, read a second time from the same tensor `qwen3`'s own `embed_tokens` was built from.
  /// `Qwen3Model` keeps no `VarBuilder` of its own and its fields are private, the same reason `SpladeSparse`
  /// re-reads BERT's embedding table instead of reaching into `BertModel`. Unlike SPLADE's BERT head, there is
  /// no decoder bias to read beside it: the checkpoint's own `lm_head` has none.
  embed_tokens: Tensor,
  vocab_size: usize,
  chunk: usize,
}

impl SpladeTiedSparse {
  /// Builds the Qwen3 backbone at the checkpoint's own tensor names, then reads `embed_tokens.weight` a second
  /// time under whichever prefix `Qwen3Model::load` resolves it under (bare, or `model.`), mirroring that
  /// function's own detection rather than assuming one of the two.
  pub fn load(config: Qwen3Config, vb: VarBuilder) -> Result<Self> {
    let vocab_size = config.vocab_size;
    let hidden_size = config.hidden_size;
    let prefixed = if vb.contains_tensor("embed_tokens.weight") {
      vb.clone()
    } else {
      vb.pp("model")
    };
    let embed_tokens = prefixed
      .pp("embed_tokens")
      .get((vocab_size, hidden_size), "weight")?;
    let qwen3 = Qwen3Model::load(config, vb)?;
    Ok(Self {
      qwen3,
      embed_tokens,
      vocab_size,
      chunk: CHUNK,
    })
  }

  /// `hidden · embed_tokensᵀ`: no transform, no bias, the tied embedding table read a second time as a decoder.
  /// `Linear`'s own `(out, in)` convention already matches `embed_tokens`'s `(vocab, hidden)` shape, so this
  /// needs no transpose of its own to get right, unlike `SpladeSparse`'s own decoder weight.
  fn chunk_logits(&self, h_chunk: &Tensor) -> Result<Tensor> {
    let decoder = Linear::new(self.embed_tokens.clone(), None);
    Ok(decoder.forward(h_chunk)?)
  }

  /// Chunks `hidden` over its sequence axis and folds a running `(batch, vocab)` maximum, identically to
  /// `SpladeSparse::pool_logits` — see that function's own doc for the byte counts this avoids. Each chunk's
  /// logits are masked to 0 before `relu`, not after, so a padded position's logit can carry any sign without
  /// being able to win the max by coincidence.
  ///
  /// A zero-length `hidden` has nothing to chunk over: the loop below never runs and `pooled` stays `None`.
  /// Every row gets an empty `SparseEmbedding` instead of the panic `SpladeSparse::pool_logits`'s own
  /// `.expect("hidden carries at least one position: every EncoderInput has a CLS token")` would be here — that
  /// comment is true for BERT and false for this checkpoint's tokenizer, which emits no floor token for the
  /// empty string at all (`.superpowers/sdd/phase-3b-facts.md` §5/§6). Reachable on its own, independent of
  /// `forward`'s own early return: `tests::empty` calls this directly with a hand-built zero-length tensor.
  fn pool_logits(&self, hidden: &Tensor, attention_mask: &Tensor) -> Result<Vec<SparseEmbedding>> {
    let (batch, seq, _) = hidden.dims3()?;
    let mut pooled: Option<Tensor> = None;
    let mut start = 0;
    while start < seq {
      let len = self.chunk.min(seq - start);
      let h_chunk = hidden.narrow(1, start, len)?;
      let mask_chunk = attention_mask
        .narrow(1, start, len)?
        .to_dtype(hidden.dtype())?
        .unsqueeze(2)?;
      let masked = self.chunk_logits(&h_chunk)?.broadcast_mul(&mask_chunk)?;
      let weight = masked.relu()?.affine(1.0, 1.0)?.log()?;
      let chunk_max = weight.max(1)?;
      pooled = Some(match pooled {
        Some(prev) => prev.broadcast_maximum(&chunk_max)?,
        None => chunk_max,
      });
      start += len;
    }
    let Some(pooled) = pooled else {
      return Ok(vec![SparseEmbedding::from_pairs([]); batch]);
    };
    let rows = pooled.to_dtype(DType::F32)?.to_vec2::<f32>()?;
    Ok(
      rows
        .into_iter()
        .map(|row| {
          SparseEmbedding::from_pairs(row.into_iter().enumerate().map(|(i, v)| (i as u32, v)))
        })
        .collect(),
    )
  }

  /// A row batched alongside real ones can still be zero-length itself (`lengths[row] == 0` while the batch's
  /// own `seq` is not, because some other row is longer) — this checkpoint's tokenizer is the first in the
  /// catalog that can produce one at all. `AttentionMask::padding` floors every key of such a row, leaving every
  /// one of its query positions with no visible key; candle's Metal SDPA kernel divides a zero softmax sum in
  /// that case and returns `NaN` (`.claude/skills/device-compat/SKILL.md`'s own documented reason
  /// `AttentionMask::sliding` always keeps a position's own key — `padding` has no such term, because no
  /// bidirectional family before this one could ever reach a fully-masked row to need it). Rather than widen
  /// `padding`'s own mask from `(batch, 1, 1, seq)` to a per-query-row shape for every bidirectional family to
  /// guard a case only this checkpoint can hit, the real rows are gathered into their own contiguous batch —
  /// still at the same `seq` width, so no row's own padding changes — encoded and pooled exactly as `forward`
  /// does for an all-real batch, and a zero-length row is spliced back in as an empty `SparseEmbedding` without
  /// ever reaching the encoder at all.
  fn forward_with_empty_rows(&self, input: &EncoderInput) -> Result<Vec<SparseEmbedding>> {
    let mut rows = vec![SparseEmbedding::from_pairs([]); input.lengths.len()];
    let real_rows: Vec<usize> = input
      .lengths
      .iter()
      .enumerate()
      .filter(|&(_, &len)| len > 0)
      .map(|(i, _)| i)
      .collect();
    if real_rows.is_empty() {
      return Ok(rows);
    }
    let device = input.input_ids.device();
    let index: Vec<u32> = real_rows.iter().map(|&i| i as u32).collect();
    let index = Tensor::from_vec(index, real_rows.len(), device)?;
    let input_ids = input.input_ids.index_select(&index, 0)?;
    let attention_mask = input.attention_mask.index_select(&index, 0)?;
    let token_type_ids = input.token_type_ids.index_select(&index, 0)?;
    let lengths: Vec<usize> = real_rows.iter().map(|&i| input.lengths[i]).collect();
    let real_input = EncoderInput {
      input_ids: &input_ids,
      attention_mask: &attention_mask,
      token_type_ids: &token_type_ids,
      lengths: &lengths,
    };
    let hidden = self.qwen3.forward(&real_input)?;
    let real_rows_out = self.pool_logits(&hidden, &attention_mask)?;
    for (row, embedding) in real_rows.into_iter().zip(real_rows_out) {
      rows[row] = embedding;
    }
    Ok(rows)
  }
}

impl SparseModel for SpladeTiedSparse {
  /// Checked before the backbone ever runs, not only inside `pool_logits`: this tokenizer produces a
  /// zero-position row for the empty string, and the fix belongs before any tensor op sees that shape rather
  /// than inside one, since candle's own behaviour on a genuinely empty sequence carried no test of its own
  /// before this file existed. `pool_logits` still guards the same case, but `embed::sparse`'s all-empty-chunk
  /// short-circuit already catches every all-empty chunk before either check runs, so in the shipping pipeline
  /// this is a backstop rather than a second live line of the same defense — it stays reachable for a caller
  /// that reaches `SparseModel::forward` directly, outside that pipeline. A batch that mixes a zero-length row
  /// with real ones takes a third path, `forward_with_empty_rows`, for a reason specific to that shape rather
  /// than to an entirely empty one — genuinely load-bearing from the pipeline, unlike the check just above: see
  /// its own doc.
  fn forward(&self, input: &EncoderInput) -> Result<Vec<SparseEmbedding>> {
    let (batch, seq) = input.input_ids.dims2()?;
    if seq == 0 {
      return Ok(vec![SparseEmbedding::from_pairs([]); batch]);
    }
    if input.lengths.contains(&0) {
      return self.forward_with_empty_rows(input);
    }
    let hidden = self.qwen3.forward(input)?;
    self.pool_logits(&hidden, input.attention_mask)
  }

  fn vocab_size(&self) -> usize {
    self.vocab_size
  }

  fn max_position_embeddings(&self) -> usize {
    self.qwen3.max_position_embeddings()
  }
}

#[cfg(test)]
mod tests;
