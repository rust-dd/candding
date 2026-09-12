use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Linear;
use candle_nn::VarBuilder;
use candle_nn::linear;

use super::config::JinaBertConfig;
use crate::error::Result;
use crate::layers::attention::scaled_dot_product;
use crate::layers::layer_norm::LayerNorm;
use crate::layers::mask::AttentionMask;

/// The attention tensor names are BERT's exactly — `self.{query,key,value}`, `output.dense`,
/// `output.LayerNorm` — and this is still the family's own block. It is the first time a family has matched BERT
/// on the name half of the Phase 2a precedent rule and still needed its own blocks, because the rule's second
/// clause decides it on the mechanism: a computed per-head term reaches every score, two of the six checkpoints
/// normalize the query and key projections, and `BertAttention` takes a `&BertConfig` this family never builds.
/// The name half is now known not to be sufficient evidence in either direction.
pub struct JinaBertAttention {
  query: Linear,
  key: Linear,
  value: Linear,
  output: Linear,
  layer_norm: LayerNorm,
  num_heads: usize,
  head_dim: usize,
}

impl JinaBertAttention {
  /// `vb` is `encoder.layer.{i}.attention`.
  pub fn load(config: &JinaBertConfig, vb: VarBuilder) -> Result<Self> {
    let hidden = config.hidden_size;
    Ok(Self {
      query: linear(hidden, hidden, vb.pp("self.query"))?,
      key: linear(hidden, hidden, vb.pp("self.key"))?,
      value: linear(hidden, hidden, vb.pp("self.value"))?,
      output: linear(hidden, hidden, vb.pp("output.dense"))?,
      layer_norm: LayerNorm::load(vb.pp("output.LayerNorm"), hidden, config.layer_norm_eps)?,
      num_heads: config.num_attention_heads,
      head_dim: config.head_dim(),
    })
  }

  /// `mask` was built once per forward by the model and already carries ALiBi. `scaled_dot_product` adds it after
  /// the scale on both paths, which is where `JinaBertSelfAttention` adds it: the fused path hands
  /// `attention_mask + bias` to `scaled_dot_product_attention`, which pre-scales the queries, and the fallback
  /// path divides by `sqrt(head_dim)` and then adds. Adding it before the scale instead divides every bias value
  /// by `sqrt(head_dim)` along with the scores, which at a head size of 64 shrinks it eightfold and costs a
  /// measured minimum cosine of 0.9461 on `small-en` and 0.9569 on `base-en`.
  pub fn forward(&self, hidden: &Tensor, mask: &AttentionMask) -> Result<Tensor> {
    let (batch, seq, _) = hidden.dims3()?;
    let split = |xs: Tensor| -> Result<Tensor> {
      Ok(
        xs.reshape((batch, seq, self.num_heads, self.head_dim))?
          .transpose(1, 2)?
          .contiguous()?,
      )
    };
    let q = split(self.query.forward(hidden)?)?;
    let k = split(self.key.forward(hidden)?)?;
    let v = split(self.value.forward(hidden)?)?;
    let scale = 1.0 / (self.head_dim as f64).sqrt();
    let context = scaled_dot_product(&q, &k, &v, mask, scale)?
      .transpose(1, 2)?
      .reshape((batch, seq, self.num_heads * self.head_dim))?;
    let projected = self.output.forward(&context)?;
    Ok(self.layer_norm.forward(&(projected + hidden)?)?)
  }
}
