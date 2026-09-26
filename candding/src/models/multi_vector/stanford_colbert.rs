//! Shared head for `colbert-ir/colbertv2.0` and `answerdotai/answerai-colbert-small-v1`: a root `linear.weight`
//! applied to every position of a plain BERT encoder's own hidden states, including the classification row,
//! which both checkpoints keep — the opposite of `m3_colbert::M3Colbert`'s own convention, not a variant of it
//! (`.superpowers/sdd/phase-4-facts.md` §1.2/§2.2 vs §5.2). One struct, parameterized by the registry's own
//! per-checkpoint `MultiVectorConventions`, serves both: they differ only in their projection's shape
//! (768→128, 384→96) and share every piece of the marker, padding and skiplist machinery around it.

use std::collections::HashSet;

use candle_core::DType;
use candle_core::Tensor;
use candle_nn::Linear;
use candle_nn::Module;
use candle_nn::VarBuilder;

use crate::error::CanddingError;
use crate::error::Result;
use crate::models::Encoder;
use crate::models::EncoderInput;
use crate::models::MultiVectorConventions;
use crate::models::MultiVectorModel;
use crate::models::bert::BertConfig;
use crate::models::bert::BertModel;
use crate::models::multi_vector::l2_normalize_rows;
use crate::multi_vector::MultiVectorEmbedding;

pub struct StanfordColbert {
  encoder: BertModel,
  /// The root-level `linear.weight`, `(projection_out, hidden_size)` — already `(out_features, in_features)`,
  /// `candle_nn::Linear`'s own convention.
  weight: Tensor,
  /// The root-level `linear.bias`, `(projection_out,)`, read only when `MultiVectorConventions::projection_bias`
  /// says this checkpoint carries one. `None` for both checkpoints registered today: neither one's own root
  /// `linear.weight` publishes a bias beside it (confirmed by reading both safetensors headers directly — a
  /// range request against `resolve/main/model.safetensors`, no tensor data downloaded — rather than assumed
  /// from `m3_colbert::M3Colbert`'s own bias-carrying head).
  bias: Option<Tensor>,
  /// Vocabulary ids for the 32 ASCII punctuation characters, resolved once at load time
  /// (`crate::tokenizer::ascii_punctuation_ids`) — the document-side skiplist both checkpoints publish
  /// (`mask_punctuation: true`). Never consulted by `forward_query`: the reference's own `skiplist_tasks`
  /// defaults to `["document"]`, and neither checkpoint's own metadata widens it to cover queries too.
  punctuation_ids: HashSet<u32>,
  /// The row width every `MultiVectorEmbedding` this head returns carries — `weight`'s own first dimension,
  /// recorded once at load time rather than hardcoded, so `dim()` reports what `forward` actually computes.
  dim: usize,
  /// Whether every row is L2-normalized after the projection, read from `MultiVectorConventions::normalize`
  /// rather than assumed — see `MultiVectorEntry::normalize`'s own doc for why this stays per-entry data even
  /// though both checkpoints registered today set it `true`.
  normalize: bool,
  /// Whether the classification row (position 0) survives `select_document_rows`'s own filter, read from
  /// `MultiVectorConventions::keeps_cls_row` — `true` for both checkpoints registered today, the opposite of
  /// `m3_colbert::M3Colbert`. See `MultiVectorEntry::keeps_cls_row`'s own doc for the measured fact this states.
  keeps_cls_row: bool,
}

impl StanfordColbert {
  /// `vb` is the same `VarBuilder` `BertModel::load` builds its own encoder from: this checkpoint's projection
  /// lives at the root of the identical safetensors file (`linear.weight (projection_out, hidden_size)`), not in
  /// a second pickle beside it the way `BAAI/bge-m3`'s `colbert_linear.pt` does — so there is no second file to
  /// resolve here, unlike `m3_colbert::M3Colbert::load`. `vb.get` both reads `linear.weight` and validates its
  /// shape against `conventions.projection_out`/`config.hidden_size`, so a registry entry whose numbers disagree
  /// with the checkpoint's own tensors fails loudly at load rather than building a `Linear` of the wrong shape
  /// silently; `conventions.projection_in` is checked against `config.hidden_size` directly, the same guard
  /// `MultiVectorEntry::projection_in`'s own doc names so a typo there cannot silently publish a wrong number on
  /// the catalog page. `linear.bias` is read only when `conventions.projection_bias` says to.
  pub fn load(
    config: BertConfig,
    vb: VarBuilder,
    punctuation_ids: HashSet<u32>,
    conventions: MultiVectorConventions,
  ) -> Result<Self> {
    if conventions.projection_in != config.hidden_size {
      return Err(CanddingError::ProjectionInMismatch {
        declared: conventions.projection_in,
        actual: config.hidden_size,
      });
    }
    let weight = vb.get(
      (conventions.projection_out, config.hidden_size),
      "linear.weight",
    )?;
    let bias = if conventions.projection_bias {
      Some(vb.get(conventions.projection_out, "linear.bias")?)
    } else {
      None
    };
    let encoder = BertModel::load(config, vb)?;
    Ok(Self {
      encoder,
      weight,
      bias,
      punctuation_ids,
      dim: conventions.projection_out,
      normalize: conventions.normalize,
      keeps_cls_row: conventions.keeps_cls_row,
    })
  }

  /// `normalize(linear(hidden))`, every position of the batch, before either row-selection method decides which
  /// rows survive — the one piece of work both share. Normalization is skipped when `self.normalize` says to.
  fn project(&self, hidden: &Tensor) -> Result<Vec<Vec<Vec<f32>>>> {
    let linear = Linear::new(self.weight.clone(), self.bias.clone());
    let projected_raw = linear.forward(hidden)?;
    let projected = if self.normalize {
      l2_normalize_rows(&projected_raw)?
    } else {
      projected_raw
    };
    Ok(projected.to_dtype(DType::F32)?.to_vec3::<f32>()?)
  }

  /// Every row kept except a padding position, a document-side punctuation token, or the classification row
  /// when `self.keeps_cls_row` says to drop it — a **masked gather**, not a prefix truncation
  /// (`.superpowers/sdd/phase-4-facts.md`: "the surviving rows are not a prefix of the original"), so the filter
  /// below walks every position rather than trimming a contiguous range: a punctuation token can sit anywhere in
  /// the middle of a real sentence. Position 0 is kept for both checkpoints registered today
  /// (`self.keeps_cls_row: true`, the opposite of `m3_colbert::M3Colbert`'s own default), and the document
  /// marker always survives regardless, since it is never ASCII punctuation and sits past position 0. Split from
  /// `MultiVectorModel::forward` so a test can hand this hand-built tensors directly, the same reason
  /// `m3_colbert::M3Colbert::project_rows` is its own method.
  fn select_document_rows(
    &self,
    hidden: &Tensor,
    ids: &[Vec<u32>],
    lengths: &[usize],
  ) -> Result<Vec<MultiVectorEmbedding>> {
    let batch = self.project(hidden)?;
    Ok(
      batch
        .into_iter()
        .zip(ids.iter().cloned())
        .zip(lengths)
        .map(|((positions, row_ids), &real_len)| {
          let kept = positions
            .into_iter()
            .zip(row_ids)
            .enumerate()
            .filter(|(position, (_, id))| {
              *position < real_len
                && !self.punctuation_ids.contains(id)
                && (self.keeps_cls_row || *position != 0)
            })
            .map(|(_, (row, _))| row);
          MultiVectorEmbedding::from_rows(self.dim, kept)
        })
        .collect(),
    )
  }

  /// Every position kept, unconditionally — no length trim, no skiplist. A query is tokenized to exactly the
  /// checkpoint's own fixed width (`embed::multi_vector`'s own query tokenizer, `MultiVectorDescriptor::
  /// query_length`), filled with `[MASK]` past the real content; `attend_to_mask_tokens: false` means those fill
  /// positions are already excluded from every other position's self-attention by the ordinary padding mask
  /// `EncoderInput.attention_mask` already carries, but they still carry a real forward-pass output vector that
  /// counts toward MaxSim (`.superpowers/sdd/phase-4-facts.md` §1.2) — reference-transcribed directly
  /// (`MultiVectorMask.forward`'s own query branch force-includes every expansion position in the *scoring* mask
  /// regardless of the encoder's own attention mask, and with the fixed strategy every position is either a real
  /// token or an expansion one, so the scoring mask is unconditionally all-real across the full width), so
  /// trimming here to `EncoderInput.lengths` would silently drop real, scored content rather than padding.
  fn select_query_rows(&self, hidden: &Tensor) -> Result<Vec<MultiVectorEmbedding>> {
    let batch = self.project(hidden)?;
    Ok(
      batch
        .into_iter()
        .map(|positions| MultiVectorEmbedding::from_rows(self.dim, positions))
        .collect(),
    )
  }
}

impl MultiVectorModel for StanfordColbert {
  fn forward(&self, input: &EncoderInput) -> Result<Vec<MultiVectorEmbedding>> {
    let hidden = self.encoder.forward(input)?;
    let ids = input.input_ids.to_vec2::<u32>()?;
    self.select_document_rows(&hidden, &ids, input.lengths)
  }

  fn forward_query(&self, input: &EncoderInput) -> Result<Vec<MultiVectorEmbedding>> {
    let hidden = self.encoder.forward(input)?;
    self.select_query_rows(&hidden)
  }

  fn dim(&self) -> usize {
    self.dim
  }

  fn max_position_embeddings(&self) -> usize {
    self.encoder.max_position_embeddings()
  }

  fn weights_dtype(&self) -> DType {
    self.encoder.weights_dtype()
  }
}

#[cfg(test)]
mod tests;
