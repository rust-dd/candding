use candle_core::Module;
use candle_core::Tensor;
use candle_nn::LayerNorm;
use candle_nn::LayerNormConfig;
use candle_nn::Linear;
use candle_nn::VarBuilder;
use candle_nn::layer_norm;
use candle_nn::linear;

use super::config::BertConfig;
use crate::error::Result;
use crate::layers::attention::scaled_dot_product;
use crate::layers::mask::AttentionMask;

pub struct BertAttention {
  query: Linear,
  key: Linear,
  value: Linear,
  output: Linear,
  layer_norm: LayerNorm,
  num_heads: usize,
  head_dim: usize,
}

impl BertAttention {
  pub fn load(config: &BertConfig, vb: VarBuilder) -> Result<Self> {
    let hidden = config.hidden_size;
    let norm_config = LayerNormConfig {
      eps: config.layer_norm_eps,
      ..Default::default()
    };
    Ok(Self {
      query: linear(hidden, hidden, vb.pp("self.query"))?,
      key: linear(hidden, hidden, vb.pp("self.key"))?,
      value: linear(hidden, hidden, vb.pp("self.value"))?,
      output: linear(hidden, hidden, vb.pp("output.dense"))?,
      layer_norm: layer_norm(hidden, norm_config, vb.pp("output.LayerNorm"))?,
      num_heads: config.num_attention_heads,
      head_dim: config.head_dim(),
    })
  }

  /// hidden is (batch, seq, hidden); the mask was built once per forward by the model.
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
