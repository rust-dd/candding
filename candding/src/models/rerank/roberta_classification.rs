//! `RerankHead::RobertaClassificationHead`: `Linear(hidden, hidden)`, `tanh`, then `Linear(hidden, 1)` on the raw first
//! position, read from a root `classifier` beside an encoder under a `roberta.` prefix, with no pooler tensor; it
//! serves the bge rerankers' XLM-RoBERTa encoder and `jinaai/jina-reranker-v2-base-multilingual`'s flash one.

use candle_core::DType;
use candle_core::Tensor;
use candle_nn::Linear;
use candle_nn::Module;
use candle_nn::VarBuilder;

use super::RerankModel;
use crate::error::CanddingError;
use crate::error::Result;
use crate::models::Encoder;
use crate::models::EncoderInput;
use crate::models::xlm_roberta;
use crate::models::xlm_roberta_flash;
use crate::models::xlm_roberta_flash::PositionScheme;
use crate::pooling;
use crate::pooling::Pooling;
use crate::rerank::RerankScore;
use crate::rerank::ScoreActivation;

pub struct RobertaClassificationRerank {
  encoder: Box<dyn Encoder>,
  /// `classifier.dense`, `Linear(hidden, hidden)`, the head's first projection over the raw first position.
  dense: Linear,
  /// `classifier.out_proj.{weight,bias}`, `Linear(hidden, 1)`: the head's second and final projection, validated
  /// against the real tensor's own shape by `VarBuilder::get` rather than assumed from either checkpoint's
  /// config, the same guard `bert_pooler::BertPoolerRerank::load`'s own `classifier` applies.
  out_proj: Linear,
  /// Which of `ScoreActivation`'s two variants this checkpoint's own registry entry declares — see
  /// `bert_pooler::BertPoolerRerank`'s own field of the same name for why this is read once at load time and
  /// applied in `forward` rather than assumed.
  score_activation: ScoreActivation,
}

impl RobertaClassificationRerank {
  /// Takes the resolved architecture key, `xlm-roberta` or `xlm_roberta_flash::ARCHITECTURE`, and refuses any other by
  /// name; `position_scheme` is the entry's, which the flash encoder checks against its `config.json`.
  pub fn load(
    model_type: &str,
    config_json: &str,
    vb: VarBuilder,
    score_activation: ScoreActivation,
    position_scheme: Option<PositionScheme>,
  ) -> Result<Self> {
    let encoder: Box<dyn Encoder> = match model_type {
      "xlm-roberta" => {
        let config: xlm_roberta::XlmRobertaConfig = serde_json::from_str(config_json)?;
        Box::new(xlm_roberta::XlmRobertaModel::load(
          config,
          vb.pp("roberta"),
        )?)
      }
      xlm_roberta_flash::ARCHITECTURE => {
        let config: xlm_roberta_flash::XlmRobertaFlashConfig = serde_json::from_str(config_json)?;
        Box::new(xlm_roberta_flash::XlmRobertaFlashModel::load(
          config,
          vb.clone(),
          position_scheme,
        )?)
      }
      other => {
        return Err(CanddingError::UnsupportedArchitecture(other.to_string()));
      }
    };
    // The encoder's own real hidden size, not a width this head or its registry entry carries — the same
    // discipline `bert_pooler::BertPoolerRerank::load` follows and its own doc explains: `RerankEntry` declares
    // no `hidden_size` field at all, so a typo cannot silently publish a wrong number. `VarBuilder::get` below
    // still fails loudly if `hidden` disagrees with what `classifier.dense.weight`/`classifier.out_proj.weight`
    // actually store.
    let hidden = encoder.hidden_size();
    let head_vb = vb.pp("classifier");
    let dense_vb = head_vb.pp("dense");
    let dense = Linear::new(
      dense_vb.get((hidden, hidden), "weight")?,
      Some(dense_vb.get(hidden, "bias")?),
    );
    let out_proj_vb = head_vb.pp("out_proj");
    let out_proj = Linear::new(
      out_proj_vb.get((1, hidden), "weight")?,
      Some(out_proj_vb.get(1, "bias")?),
    );
    Ok(Self {
      encoder,
      dense,
      out_proj,
      score_activation,
    })
  }
}

impl RerankModel for RobertaClassificationRerank {
  /// `pool(Cls)` then `tanh(dense(cls))` then `out_proj(..)` — `RobertaClassificationHead`'s own composition
  /// (`transformers.models.roberta.modeling_roberta.RobertaClassificationHead.forward`), with no dropout modeled
  /// at inference (`nn.Dropout` is a no-op in eval mode, the same reason `BertPoolerRerank::forward` never models
  /// `self.dropout` either). Run in the encoder's own dtype throughout, upcast to F32 only for the final
  /// one-number-per-row extraction, mirroring `BertPoolerRerank::forward`'s own choice not to force F32 earlier.
  fn forward(&self, input: &EncoderInput) -> Result<Vec<RerankScore>> {
    let hidden = self.encoder.forward(input)?;
    // The same trap `bert_pooler::BertPoolerRerank::forward` already documents and fixes, reachable here for the
    // identical reason: `pool(Cls)` is a `narrow`+`squeeze` view, not a freshly materialized tensor, and this
    // head has no intervening dtype cast to materialize one for free the way the dense pipeline's own
    // `.to_dtype(F32)` step does. Metal's matmul kernel refuses a non-contiguous left operand outright
    // ("Invalid matmul arguments"), where the CPU backend silently tolerates it — `.contiguous()` makes the
    // materialization explicit rather than accidental.
    let cls =
      pooling::pool(Pooling::Cls, &hidden, input.attention_mask, input.lengths)?.contiguous()?;
    let projected = self.dense.forward(&cls)?.tanh()?;
    let logits: Vec<f32> = raw_logits(&self.out_proj.forward(&projected)?)?;
    Ok(
      logits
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

/// `logits` is `(batch, 1)`; one raw value per row, in F32 regardless of the model's own runtime dtype.
fn raw_logits(logits: &Tensor) -> Result<Vec<f32>> {
  Ok(logits.squeeze(1)?.to_dtype(DType::F32)?.to_vec1::<f32>()?)
}

#[cfg(test)]
mod tests;
