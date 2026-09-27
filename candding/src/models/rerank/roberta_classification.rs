//! `RerankHead::RobertaClassificationHead`: `Linear(hidden, hidden)`, `tanh`, then `Linear(hidden, 1)`, applied
//! directly to the raw classification position of `Family::XlmRoberta`'s own last hidden state — the shape
//! `BAAI/bge-reranker-base` and `BAAI/bge-reranker-v2-m3` both publish (`.superpowers/sdd/phase-5-facts.md`
//! §2.2/§3.2, both read from each checkpoint's own safetensors header: `classifier.dense.*`/
//! `classifier.out_proj.*`, no `pooler` tensor present in either — confirmed again in Phase 5a Part 3 by a fresh
//! header range-request against both repositories,
//! `.superpowers/sdd/evidence/phase-5-scratchpad/p5c/13-both-bge-safetensors-headers.txt`). Neither bge
//! checkpoint ships its own modelling code — a fresh `?blobs=true` file listing in Phase 5a Part 3
//! (`.superpowers/sdd/phase-5a-part-3-report.md`, from
//! `.superpowers/sdd/evidence/phase-5-scratchpad/p5c/10-both-bge-file-listings.txt`) found only `config.json`,
//! weights and tokenizer files for both, no `modeling_*.py`/`configuration_*.py` and no `auto_map`, unlike
//! `jinaai/jina-reranker-v1-tiny-en` (`.superpowers/sdd/phase-5a-part-2-report.md`'s own activation correction)
//! — so for them there is no per-checkpoint code-divergence branch to make here, only a shape to load correctly.
//!
//! Both checkpoints package their encoder as `self.roberta = XLMRobertaModel(config)`,
//! `self.classifier = RobertaClassificationHead(config)` — a `roberta.` prefix on the encoder and a root-level
//! `classifier`, confirmed against the real, published safetensors header for both repositories (an HTTP range
//! request against `model.safetensors`, not assumed from the class name alone): top-level tensor prefixes are
//! exactly `{"classifier", "roberta"}` for both, e.g. `roberta.embeddings.word_embeddings.weight`/
//! `roberta.encoder.layer.0.attention.self.query.weight` alongside root `classifier.dense.{weight,bias}`/
//! `classifier.out_proj.{weight,bias}`. This differs from candding's own already-shipped `Family::XlmRoberta`
//! checkpoints (`intfloat/multilingual-e5-base`, `BAAI/bge-m3`'s dense/sparse heads), which publish bare tensor
//! names with no `roberta.` prefix at all (`models::xlm_roberta::model`'s own doc: "no prefix probe") — those are
//! plain encoder-only exports, where these two are full `...ForSequenceClassification` saves that wrap the same
//! encoder one level deeper.
//!
//! `jinaai/jina-reranker-v2-base-multilingual` wraps the flash XLM-RoBERTa encoder (`models::xlm_roberta_flash`) the
//! same way, `roberta.` for the encoder and a root `classifier.dense [768, 768]`/`classifier.out_proj [1, 768]` with
//! no pooler (`.superpowers/sdd/phase-5c-facts.md` §4), and its own `XLMRobertaClassificationHead.forward` is this
//! composition on `features[:, 0, :]`, so the head reads either encoder, chosen by the architecture key `load` is
//! handed.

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
  /// `classifier.dense.{weight,bias}`, `Linear(hidden, hidden)`: the head's first projection, over the raw
  /// classification position — no pooler tensor exists in either checkpoint's own published weights: a header
  /// read with a `pooler` filter found zero tensors for both in Phase 5's facts session
  /// (`.superpowers/sdd/phase-5-facts.md` §2.2, §3.2), and Phase 5a Part 3's header read found only `classifier`
  /// and `roberta` at the top level of either
  /// (`.superpowers/sdd/evidence/phase-5-scratchpad/p5c/13-both-bge-safetensors-headers.txt`).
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
  /// `model_type` is the resolved architecture key: `"xlm-roberta"`, `loader::read_architecture`'s answer for both
  /// bge checkpoints (`.superpowers/sdd/phase-5-facts.md` §2.1/§3.1: both declare `"model_type": "xlm-roberta"`), or
  /// `xlm_roberta_flash::ARCHITECTURE`, which the rerank builder hands over for a `Family::XlmRobertaFlash` entry,
  /// whose `config.json` names no `model_type`. Anything else is refused by name, the same refusal
  /// `models::load_encoder` gives an architecture string it does not recognize, so a future family reaching this head
  /// fails loudly here rather than silently reusing arithmetic ported only against these two encoders' tensor layouts.
  /// `position_scheme` is the entry's, read by the flash encoder alone, which refuses a `config.json` that names
  /// another scheme or none.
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
