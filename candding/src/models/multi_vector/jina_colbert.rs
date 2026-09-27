//! `jinaai/jina-colbert-v2`'s own head: the same shape of projection `stanford_colbert::StanfordColbert` applies
//! (a root `linear.weight`, bias-free, applied to every position, classification row included), but over
//! `models::xlm_roberta_flash::XlmRobertaFlashModel` rather than `models::bert::BertModel` — a fused-QKV, rotary,
//! post-norm encoder `StanfordColbert`'s own concretely-typed `encoder` field cannot hold, which is why this is
//! its own struct rather than a third checkpoint parameterizing that one (`.superpowers/sdd/phase-4-facts.md`
//! §3). The row-selection and punctuation-skiplist logic below is deliberately the same shape as
//! `StanfordColbert`'s own, not shared with it through a trait or a generic: the two heads' only genuinely shared
//! code is `l2_normalize_rows`, the same precedent `m3_colbert::M3Colbert` and `StanfordColbert` already set for
//! each other.
//!
//! What is genuinely new here, beyond the encoder type, is `attends_to_mask_tokens`: this checkpoint's own
//! self-attention **can** see the `[MASK]`-expansion positions a padded query carries past its real content,
//! where both `StanfordColbert` checkpoints cannot (`.superpowers/sdd/phase-4-facts.md` §1.2 vs §3.2). Read from
//! `MultiVectorConventions` rather than hardcoded, so a test can fail when the flag is flipped — the discipline
//! `.superpowers/sdd/phase-4a-review.md`'s own finding (I1) already forced on `keeps_cls_row`/`normalize`/
//! `projection_bias`, extended here to the fourth per-checkpoint convention this milestone's own brief names.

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
use crate::models::multi_vector::l2_normalize_rows;
use crate::models::xlm_roberta_flash::XlmRobertaFlashConfig;
use crate::models::xlm_roberta_flash::XlmRobertaFlashModel;
use crate::multi_vector::MultiVectorEmbedding;

pub struct JinaColbert {
  encoder: XlmRobertaFlashModel,
  /// The root-level `linear.weight`, `(128, 1024)` — already `(out_features, in_features)`, `candle_nn::Linear`'s
  /// own convention, the identical shape `StanfordColbert::weight`'s own doc describes for its two checkpoints.
  weight: Tensor,
  /// The root-level `linear.bias`, read only when `MultiVectorConventions::projection_bias` says this checkpoint
  /// carries one — `None` for `jinaai/jina-colbert-v2` (`.superpowers/sdd/phase-4-facts.md` §3.3: `linear.weight`
  /// publishes no accompanying bias), the same shape both `StanfordColbert` checkpoints already have.
  bias: Option<Tensor>,
  /// Vocabulary ids for the 32 ASCII punctuation characters, resolved once at load time — this checkpoint drops
  /// punctuation from the document side too (`.superpowers/sdd/phase-4-facts.md` §3.2: `mask_punctuation: true`),
  /// the identical fact and the identical resolution `StanfordColbert::punctuation_ids`'s own doc states.
  punctuation_ids: HashSet<u32>,
  /// The row width every `MultiVectorEmbedding` this head returns carries — `weight`'s own first dimension,
  /// recorded once at load time rather than hardcoded.
  dim: usize,
  /// Whether every row is L2-normalized after the projection, read from `MultiVectorConventions::normalize`.
  normalize: bool,
  /// Whether the classification row (position 0) survives `select_document_rows`'s own filter, read from
  /// `MultiVectorConventions::keeps_cls_row`.
  keeps_cls_row: bool,
  /// Whether this checkpoint's own encoder self-attention can see the `[MASK]`-expansion positions a padded
  /// query carries past its real content, read from `MultiVectorConventions::attends_to_mask_tokens` — `true` for
  /// this checkpoint, the fact that makes it a fourth per-checkpoint convention rather than a copy of
  /// `StanfordColbert`'s own query path. See `query_attention_mask`'s own doc for what reading `true` changes.
  attends_to_mask_tokens: bool,
}

impl JinaColbert {
  /// `vb` is the same `VarBuilder` `XlmRobertaFlashModel::load` builds its own encoder from: this checkpoint's
  /// projection lives at the root of the identical safetensors file, the same shape `StanfordColbert::load`'s own
  /// doc describes for its two checkpoints, not a second file the way `m3_colbert::M3Colbert::load` reads one.
  /// `vb.get` both reads `linear.weight` and validates its shape against `conventions.projection_out`/
  /// `config.hidden_size`, so a registry entry whose numbers disagree with the checkpoint's own tensors fails
  /// loudly at load rather than building a `Linear` of the wrong shape silently. `conventions.position_scheme`
  /// reaches the encoder, which refuses a `config.json` that names another scheme.
  pub fn load(
    config: XlmRobertaFlashConfig,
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
    let encoder = XlmRobertaFlashModel::load(config, vb, conventions.position_scheme)?;
    Ok(Self {
      encoder,
      weight,
      bias,
      punctuation_ids,
      dim: conventions.projection_out,
      normalize: conventions.normalize,
      keeps_cls_row: conventions.keeps_cls_row,
      attends_to_mask_tokens: conventions.attends_to_mask_tokens,
    })
  }

  /// `normalize(linear(hidden))`, every position of the batch — identical to `StanfordColbert::project`, not
  /// shared with it: the only genuinely common code between the two heads is `l2_normalize_rows` itself.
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

  /// Every row kept except a padding position, a document-side punctuation token, or the classification row when
  /// `self.keeps_cls_row` says to drop it — the identical masked-gather shape `StanfordColbert::
  /// select_document_rows`'s own doc explains in full, including why a punctuation token's position is not
  /// assumed contiguous.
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

  /// Every position kept, unconditionally — the same contract `StanfordColbert::select_query_rows`'s own doc
  /// states: a query is tokenized to exactly this checkpoint's own fixed width, filled with `[MASK]` past its
  /// real content, and every one of those fill positions carries a real forward-pass output vector that counts
  /// toward MaxSim regardless of `attends_to_mask_tokens` — that field changes what the *encoder* computes for a
  /// fill position (whether real tokens can attend to it), never whether this function keeps it.
  fn select_query_rows(&self, hidden: &Tensor) -> Result<Vec<MultiVectorEmbedding>> {
    let batch = self.project(hidden)?;
    Ok(
      batch
        .into_iter()
        .map(|positions| MultiVectorEmbedding::from_rows(self.dim, positions))
        .collect(),
    )
  }

  /// The attention mask this head's own encoder actually receives while embedding a query. Unchanged when
  /// `self.attends_to_mask_tokens` is `false`, the behaviour every `StanfordColbert` checkpoint gets for free:
  /// the ordinary padding mask a fixed-length, `[MASK]`-filled query already carries marks its own fill positions
  /// unattendable, since `layers::mask::AttentionMask::padding` builds its additive term straight from this
  /// tensor's own values. Replaced with a mask of all ones — every position attendable, fill positions included
  /// — when it is `true`: `jinaai/jina-colbert-v2`'s own measured convention
  /// (`.superpowers/sdd/phase-4-facts.md` §3.2, `attend_to_mask_tokens: true`), the fact that makes this
  /// checkpoint's own query path a genuinely different computation from `StanfordColbert`'s, not only a different
  /// encoder underneath the identical one. `lengths` is not touched: `AttentionMask::padding`'s own fast path
  /// (every row's real length equal to the batch width) reads `lengths` before it ever reads `attention_mask`,
  /// but a real query batch essentially never has every row's real content fill the whole fixed width, so the
  /// mask this function returns is what actually reaches that function's own `attention_mask`-driven branch.
  /// Split out from `forward_query` so a test can drive it with a hand-built tensor directly, with no real
  /// forward pass: the fact this function states is entirely about which mask reaches the encoder, not about
  /// anything the encoder itself computes from it.
  fn query_attention_mask(&self, attention_mask: &Tensor) -> Result<Tensor> {
    if self.attends_to_mask_tokens {
      Ok(Tensor::ones(
        attention_mask.shape(),
        attention_mask.dtype(),
        attention_mask.device(),
      )?)
    } else {
      Ok(attention_mask.clone())
    }
  }
}

impl MultiVectorModel for JinaColbert {
  fn forward(&self, input: &EncoderInput) -> Result<Vec<MultiVectorEmbedding>> {
    let hidden = self.encoder.forward(input)?;
    let ids = input.input_ids.to_vec2::<u32>()?;
    self.select_document_rows(&hidden, &ids, input.lengths)
  }

  fn forward_query(&self, input: &EncoderInput) -> Result<Vec<MultiVectorEmbedding>> {
    let mask = self.query_attention_mask(input.attention_mask)?;
    let effective = EncoderInput {
      input_ids: input.input_ids,
      attention_mask: &mask,
      token_type_ids: input.token_type_ids,
      lengths: input.lengths,
    };
    let hidden = self.encoder.forward(&effective)?;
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
