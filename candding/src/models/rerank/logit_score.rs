//! `RerankHead::LogitScore`: a causal language model's logit for `true_token_id` minus its logit for
//! `false_token_id`, at each prompt's last real position — the Qwen3 rerankers' `LogitScore` module
//! (`sentence_transformers.cross_encoder.modules.logit_score`), on the post-norm hidden state `Qwen3Model::forward`
//! returns (`.superpowers/sdd/phase-5b-facts.md` §8).
//!
//! The head keeps two rows of the unembedding matrix, never the whole matrix: the two-row score matches the
//! full-vocabulary projection to float32 rounding on all three sizes (facts §7). A tied checkpoint's rows are its
//! token embedding table's; an untied one's are its `lm_head.weight`'s, which is read on the processor and dropped
//! once the two rows are copied out, so only they reach the device. The untied rows are taken before the encoder
//! loads, so the whole matrix is never resident beside the encoder's own embedding table:
//! `Qwen/Qwen3-Reranker-8B`'s is 151 669 × 4096, 1.24 GB at BF16, the size of that table.

use candle_core::DType;
use candle_core::Device;
use candle_core::Tensor;
use candle_nn::VarBuilder;

use super::RerankModel;
use super::Unembedding;
use crate::error::CanddingError;
use crate::error::Result;
use crate::models::Encoder;
use crate::models::EncoderInput;
use crate::models::qwen3::Qwen3Config;
use crate::models::qwen3::Qwen3Model;
use crate::pooling;
use crate::pooling::Pooling;
use crate::rerank::RerankScore;
use crate::rerank::ScoreActivation;

pub struct LogitScoreRerank {
  encoder: Qwen3Model,
  /// `(hidden, 2)`: the true token's unembedding row then the false token's, transposed for the matmul, in the
  /// model dtype.
  rows: Tensor,
  score_activation: ScoreActivation,
}

impl LogitScoreRerank {
  /// `token_ids` is `[true_token_id, false_token_id]`. `unembedding` is the entry's statement of which matrix the
  /// rows come from; a checkpoint whose `config.json` `tie_word_embeddings` says otherwise is refused, and the answer
  /// is checked against the weights too: a tied checkpoint must carry no `lm_head.weight`, an untied one must carry it.
  pub fn load(
    model_type: &str,
    config_json: &str,
    vb: VarBuilder,
    token_ids: [u32; 2],
    unembedding: Unembedding,
    score_activation: ScoreActivation,
  ) -> Result<Self> {
    if model_type != "qwen3" {
      return Err(CanddingError::UnsupportedArchitecture(
        model_type.to_string(),
      ));
    }
    let config: Qwen3Config = serde_json::from_str(config_json)?;
    let (vocab_size, hidden) = (config.vocab_size, config.hidden_size);
    if let Some(&token_id) = token_ids.iter().find(|&&id| id as usize >= vocab_size) {
      return Err(CanddingError::LogitTokenOutOfRange {
        token_id,
        vocab_size,
      });
    }
    let tied = unembedding == Unembedding::Tied;
    if tied != config.tie_word_embeddings {
      return Err(CanddingError::UnembeddingDisagreesWithConfig {
        declared: unembedding.name().to_string(),
        tie_word_embeddings: config.tie_word_embeddings,
      });
    }
    let lm_head = vb.contains_tensor("lm_head.weight");
    let untied_rows = match (tied, lm_head) {
      (true, false) => None,
      (true, true) => return Err(CanddingError::TiedEmbeddingsWithLmHead),
      (false, true) => {
        let matrix = vb
          .clone()
          .set_device(Device::Cpu)
          .get((vocab_size, hidden), "lm_head.weight")?;
        Some(select_rows(&matrix, token_ids)?.to_device(vb.device())?)
      }
      (false, false) => return Err(CanddingError::MissingLmHead),
    };
    let encoder = Qwen3Model::load(config, vb.clone())?;
    let rows = match untied_rows {
      Some(rows) => rows,
      None => select_rows(encoder.embed_tokens(), token_ids)?,
    };
    Ok(Self {
      encoder,
      rows: rows.t()?.contiguous()?,
      score_activation,
    })
  }
}

/// Rows `token_ids` of a `(vocab, hidden)` matrix, as a `(2, hidden)` copy of its own.
fn select_rows(matrix: &Tensor, token_ids: [u32; 2]) -> Result<Tensor> {
  let index = Tensor::new(&token_ids, matrix.device())?;
  Ok(matrix.index_select(&index, 0)?)
}

impl RerankModel for LogitScoreRerank {
  /// The hidden state at `lengths - 1`, each row's last real position under right padding; the two logits and
  /// their difference in the model dtype, then the upcast, `LogitScore`'s own order (facts §1, §6); then the
  /// entry's activation.
  fn forward(&self, input: &EncoderInput) -> Result<Vec<RerankScore>> {
    let hidden = self.encoder.forward(input)?;
    let last = pooling::pool(
      Pooling::LastToken,
      &hidden,
      input.attention_mask,
      input.lengths,
    )?
    .contiguous()?;
    let logits = last.matmul(&self.rows)?;
    let difference = (logits.narrow(1, 0, 1)? - logits.narrow(1, 1, 1)?)?;
    let raw = difference
      .squeeze(1)?
      .to_dtype(DType::F32)?
      .to_vec1::<f32>()?;
    Ok(
      raw
        .into_iter()
        .map(|raw| RerankScore::new(self.score_activation.apply(raw)))
        .collect(),
    )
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
