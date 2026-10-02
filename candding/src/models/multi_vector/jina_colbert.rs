//! `jinaai/jina-colbert-v2`'s head: `StanfordColbert`'s bias-free projection over the flash XLM-RoBERTa encoder, with
//! the same row selection and skiplist, and a query that attends to its mask-token padding when
//! `attends_to_mask_tokens` says so.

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
  /// The root `linear.bias`, read only when `MultiVectorConventions::projection_bias` says so; `None` for this
  /// checkpoint.
  bias: Option<Tensor>,
  /// Vocabulary ids of the 32 ASCII punctuation characters, resolved at load; the document side drops them, as in
  /// `StanfordColbert`.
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

  /// The attention mask the encoder receives for a query: unchanged when `attends_to_mask_tokens` is `false`, so the
  /// mask-token fill stays unattendable, and all ones when it is `true`; split out so a test can drive it directly.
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
