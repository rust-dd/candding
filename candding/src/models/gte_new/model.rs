//! The encoder: an optional `new.` prefix probe, embeddings, post-norm blocks over one rotary table, no final norm.

use candle_core::DType;
use candle_core::Tensor;
use candle_nn::VarBuilder;

use super::config::GteNewConfig;
use super::config::NativeConfig;
use super::embeddings::GteNewEmbeddings;
use super::layer::GteNewLayer;
use crate::error::Result;
use crate::layers::mask::AttentionMask;
use crate::layers::rope::RotaryEmbedding;
use crate::models::Encoder;
use crate::models::EncoderInput;

pub struct GteNewModel {
  embeddings: GteNewEmbeddings,
  layers: Vec<GteNewLayer>,
  rope: RotaryEmbedding,
  config: GteNewConfig,
}

/// Manual because the blocks don't derive `Debug`; the tests need it for `unwrap_err`.
impl std::fmt::Debug for GteNewModel {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("GteNewModel").finish_non_exhaustive()
  }
}

impl GteNewModel {
  /// Loads a checkpoint using the original NewConfig rotary parameters.
  pub fn load(config: GteNewConfig, vb: VarBuilder) -> Result<Self> {
    let theta = config.rope_theta_effective();
    let frequency_scale = config.rope_frequency_scale();
    Self::load_with_rope(config, vb, theta, frequency_scale)
  }

  pub(crate) fn load_checkpoint(
    model_type: &str,
    config_json: &str,
    vb: VarBuilder,
  ) -> Result<Self> {
    match model_type {
      "new" => Self::load(serde_json::from_str(config_json)?, vb),
      "gte" => {
        let config: NativeConfig = serde_json::from_str(config_json)?;
        let rope = config.rope_parameters;
        Self::load_with_rope(config.encoder, vb, rope.rope_theta, rope.frequency_scale()?)
      }
      other => Err(crate::error::CanddingError::UnsupportedArchitecture(
        other.to_string(),
      )),
    }
  }

  fn load_with_rope(
    config: GteNewConfig,
    vb: VarBuilder,
    theta: f64,
    frequency_scale: f64,
  ) -> Result<Self> {
    let vb = if vb.contains_tensor("new.embeddings.word_embeddings.weight") {
      vb.pp("new")
    } else {
      vb
    };
    config.ensure_supported()?;
    let embeddings = GteNewEmbeddings::load(&config, vb.clone())?;
    let layers = (0..config.num_hidden_layers)
      .map(|i| GteNewLayer::load(&config, vb.pp(format!("encoder.layer.{i}"))))
      .collect::<Result<Vec<_>>>()?;
    let rope = RotaryEmbedding::with_frequency_scale(
      config.head_dim(),
      config.max_position_embeddings,
      theta,
      frequency_scale,
      vb.dtype(),
      vb.device(),
    )?;
    Ok(Self {
      embeddings,
      layers,
      rope,
      config,
    })
  }

  /// `forward` reads the table through this accessor so it stays live outside tests.
  pub(super) fn rope(&self) -> &RotaryEmbedding {
    &self.rope
  }

  /// The sparse classifier uses F32 residual additions before LayerNorm. The projections and
  /// normalized hidden states retain their configured dtype.
  pub(crate) fn forward_with_residual_dtype(
    &self,
    input: &EncoderInput,
    residual_dtype: DType,
  ) -> Result<Tensor> {
    let mut hidden = self.embeddings.forward(input.input_ids)?;
    let dtype = hidden.dtype();
    let mask = AttentionMask::padding(
      input.attention_mask,
      input.lengths,
      self.config.num_attention_heads,
      self.config.head_dim(),
      dtype,
    )?;
    for layer in &self.layers {
      hidden = layer.forward(&hidden, &mask, self.rope(), residual_dtype)?;
    }
    Ok(hidden)
  }
}

impl Encoder for GteNewModel {
  /// `token_type_ids` is ignored; the config alone decides the token-type term.
  fn forward(&self, input: &EncoderInput) -> Result<Tensor> {
    self.forward_with_residual_dtype(input, self.weights_dtype())
  }

  fn hidden_size(&self) -> usize {
    self.config.hidden_size
  }

  /// The rotary table's size; a longer request would fail in `narrow`.
  fn max_position_embeddings(&self) -> usize {
    self.config.max_position_embeddings
  }

  fn weights_dtype(&self) -> DType {
    self.embeddings.weights_dtype()
  }
}

#[cfg(test)]
mod tests;
