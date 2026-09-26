//! `RerankHead::BertPooler`: `tanh(Dense(hidden, hidden))` over the classification position, then
//! `Linear(hidden, 1)` — the shape `cross-encoder/ms-marco-MiniLM-L6-v2` and `jinaai/jina-reranker-v1-tiny-en`
//! both publish, over `Family::Bert` and `Family::JinaBert` respectively (`.superpowers/sdd/phase-5-facts.md`
//! §1.2/§4.2, both read from each checkpoint's own safetensors header and, for `ms-marco`, from a real forward
//! pass). One struct serves both families: neither the tensor names this head reads nor the arithmetic it runs
//! depends on which encoder produced the hidden states underneath it, only on `BertPooler`'s own shape, so
//! dispatch on `model_type` picks the encoder once, at load time, and `forward` never branches on it again.
//!
//! Both checkpoints package their encoder the identical `XForSequenceClassification` way
//! (`self.bert = XModel(config)`, `self.classifier = Linear(hidden, num_labels)`, confirmed for `ms-marco` by its
//! own safetensors header and for `jina-reranker-v1-tiny-en` by reading `JinaBertForSequenceClassification.
//! __init__` in the checkpoint's own `modeling_bert.py` directly) — a `bert.` prefix on the encoder and its own
//! `pooler.dense`, and a root-level `classifier`, is what the head's own name means, not a fact specific to
//! either checkpoint. `models::bert::BertModel::load` already auto-detects that prefix (it exists for the dense
//! catalog's own mixed convention), so the `bert` arm below hands it the unprefixed `vb` and lets that detection
//! run; `models::jina_bert::JinaBertModel::load` carries no such probe (true of every one of the six
//! `jina-embeddings-v2-*` checkpoints it already serves, none of which carries this prefix) so the `jina_bert` arm
//! strips it explicitly before that call, rather than teaching a six-checkpoint-verified loader a prefix none of
//! its existing callers ever publishes.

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
use crate::models::bert;
use crate::models::jina_bert;
use crate::pooling;
use crate::pooling::Pooling;
use crate::rerank::RerankScore;
use crate::rerank::ScoreActivation;

pub struct BertPoolerRerank {
  encoder: Box<dyn Encoder>,
  /// `bert.pooler.dense.{weight,bias}`: `tanh(Linear(hidden, hidden))` over the CLS position — present in every
  /// checkpoint this family already ships and never read until this head (`.superpowers/sdd/phase-5-facts.md`'s
  /// own intro: "`pooler.dense.*` is present in all six and is never requested").
  pooler: Linear,
  /// `classifier.{weight,bias}`, `Linear(hidden, 1)` — a single output, validated against the real tensor's own
  /// shape by `VarBuilder::get` rather than assumed from either checkpoint's config, the same guard
  /// `multi_vector::stanford_colbert::StanfordColbert::load` applies to its own root `linear.weight`.
  classifier: Linear,
  /// Which of `ScoreActivation`'s two variants this checkpoint's own registry entry declares — read once at load
  /// time and applied in `forward`, the trap this milestone's own brief names by name: a raw logit and a
  /// sigmoid-activated probability are both plausible numbers in the same range, so this field is what actually
  /// decides which one `forward` returns, not a formula this file could apply uniformly for every checkpoint that
  /// reaches it.
  score_activation: ScoreActivation,
}

impl BertPoolerRerank {
  /// `model_type` is `loader::read_architecture`'s own resolved key (`"bert"` or `"jina_bert"`), which the
  /// builder already has to compute to pick a `RerankEntry::family` variant, so this reads it directly rather
  /// than re-deriving it from `config_json` a second time or accepting a `registry::Family` this crate's own
  /// layering keeps out of `models` (`models::multi_vector`'s own doc: the registry depends on `models`, not the
  /// reverse). Any other value is refused by name — the same refusal `models::load_encoder` gives an
  /// architecture string neither family recognizes.
  ///
  /// `jina_alibi_variant` is ignored by the `"bert"` arm (plain BERT has no ALiBi to compute) and is
  /// `registry::rerank::RerankEntry::alibi_variant`, carried in rather than assumed, for the same reason
  /// `score_activation` is: which ALiBi slope formula a `Family::JinaBert` checkpoint's own reference code uses
  /// for a non-power-of-two head count is a fact about which repository that checkpoint's own `auto_map` names,
  /// unreadable from either the config or the weights (`jina_bert::AlibiSlopeVariant`'s own doc has the measured
  /// evidence). `None` means the family's own default (`Canonical`, true of every shipped `Family::JinaBert`
  /// embeddings checkpoint) — the only value `"bert"`'s own entries ever have reason to carry.
  pub fn load(
    model_type: &str,
    config_json: &str,
    vb: VarBuilder,
    score_activation: ScoreActivation,
    jina_alibi_variant: Option<jina_bert::AlibiSlopeVariant>,
  ) -> Result<Self> {
    let (encoder, bert_vb): (Box<dyn Encoder>, VarBuilder) = match model_type {
      "bert" => {
        let config: bert::BertConfig = serde_json::from_str(config_json)?;
        let encoder = bert::BertModel::load(config, vb.clone())?;
        (Box::new(encoder), vb.pp("bert"))
      }
      "jina_bert" => {
        let config: jina_bert::JinaBertConfig = serde_json::from_str(config_json)?;
        let bert_vb = vb.pp("bert");
        let variant = jina_alibi_variant.unwrap_or(jina_bert::AlibiSlopeVariant::Canonical);
        let encoder = jina_bert::JinaBertModel::load(config, bert_vb.clone(), variant)?;
        (Box::new(encoder), bert_vb)
      }
      other => return Err(CanddingError::UnsupportedArchitecture(other.to_string())),
    };
    // The encoder's own real hidden size, not a width this head or its registry entry carries: `RerankEntry`
    // declares no `hidden_size` field at all (`registry::rerank::entry`'s own doc), precisely so a typo cannot
    // silently publish a wrong number — `VarBuilder::get` below still fails loudly if `hidden` disagrees with
    // what `bert.pooler.dense.weight`/`classifier.weight` actually store.
    let hidden = encoder.hidden_size();
    let pooler_vb = bert_vb.pp("pooler").pp("dense");
    let pooler = Linear::new(
      pooler_vb.get((hidden, hidden), "weight")?,
      Some(pooler_vb.get(hidden, "bias")?),
    );
    let classifier_vb = vb.pp("classifier");
    let classifier = Linear::new(
      classifier_vb.get((1, hidden), "weight")?,
      Some(classifier_vb.get(1, "bias")?),
    );
    Ok(Self {
      encoder,
      pooler,
      classifier,
      score_activation,
    })
  }
}

impl RerankModel for BertPoolerRerank {
  /// `pool(Cls)` then `tanh(pooler(cls))` then `classifier(..)` — the classic `BertPooler` composition, run in
  /// the encoder's own dtype throughout (mirroring `multi_vector::stanford_colbert::StanfordColbert::project`'s
  /// own choice not to force F32 mid-computation), upcast to F32 only for the final one-number-per-row extraction
  /// `ScoreActivation::apply` and `RerankScore::new` both take plain `f32` arguments for.
  fn forward(&self, input: &EncoderInput) -> Result<Vec<RerankScore>> {
    let hidden = self.encoder.forward(input)?;
    // `pool(Cls)` is a `narrow` + `squeeze` view, not a freshly materialized tensor: the dense pipeline
    // (`embed::text::TextEmbedding::embed_chunk`) never feeds this straight into a `Linear`, because its own next
    // step, `.to_dtype(F32)`, happens to materialize a contiguous tensor as a side effect. This head has no such
    // step in between (§ this fn's own doc: the encoder's own dtype runs straight through to the classifier), so
    // the `.contiguous()` has to be explicit — Metal's matmul kernel refused the raw view outright ("Invalid
    // matmul arguments"), where the CPU backend silently tolerated it.
    let cls =
      pooling::pool(Pooling::Cls, &hidden, input.attention_mask, input.lengths)?.contiguous()?;
    let pooled = self.pooler.forward(&cls)?.tanh()?;
    let logits: Vec<f32> = raw_logits(&self.classifier.forward(&pooled)?)?;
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
