//! The gated feed-forward: `up_gate_proj`'s output splits in half along its rows, the SECOND half activated with
//! the erf GELU and multiplied by the FIRST, raw half, then projected down by a biased `down_proj` — built over
//! `layers::mlp::GatedMlp`. The activated half is the opposite of ModernBERT's `Wi`, where the first half is
//! activated (`modernbert/mlp.rs`'s own `the_first_half_of_wi_is_activated` test).

use candle_core::Tensor;
use candle_nn::Linear;
use candle_nn::VarBuilder;
use candle_nn::linear;
use candle_nn::linear_no_bias;

use super::config::GteNewConfig;
use crate::error::Result;
use crate::layers::activation::Activation;
use crate::layers::mlp::GatedMlp;

/// One fused `up_gate_proj`, read whole and bias-free, split along its rows into the raw multiplier (rows
/// `0..intermediate`, `GatedMlp`'s `up`) and the activated half (rows `intermediate..2*intermediate`,
/// `GatedMlp`'s `gate`); a biased `down_proj` projects back down.
pub struct GteNewMlp {
  gated: GatedMlp,
}

impl GteNewMlp {
  /// `vb` is the layer's builder, `encoder.layer.{i}`, already past any prefix — the prefix probe is Task 4's
  /// `model.rs`. `up_gate_proj` has no bias (`linear_no_bias`; measured `up_gate_proj.bias is None`); `down_proj`
  /// does (`linear`; header `mlp.down_proj.bias [768]`).
  // Task 4's `model.rs` calls this; nothing in this crate does yet.
  #[allow(dead_code)]
  pub fn load(config: &GteNewConfig, vb: VarBuilder) -> Result<Self> {
    let hidden = config.hidden_size;
    let inter = config.intermediate_size;
    let up_gate = linear_no_bias(hidden, 2 * inter, vb.pp("mlp.up_gate_proj"))?;
    let up = up_gate.weight().narrow(0, 0, inter)?.contiguous()?;
    let gate = up_gate.weight().narrow(0, inter, inter)?.contiguous()?;
    Ok(Self {
      gated: GatedMlp::new(
        Linear::new(gate, None),
        Linear::new(up, None),
        linear(inter, hidden, vb.pp("mlp.down_proj"))?,
        Activation::Gelu,
      ),
    })
  }

  // Task 4's `model.rs` calls this; nothing in this crate does yet.
  #[allow(dead_code)]
  pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
    self.gated.forward(xs)
  }
}

#[cfg(test)]
mod tests {
  use candle_core::DType;
  use candle_core::Device;
  use candle_nn::VarBuilder;

  use super::*;

  /// This loads `GteNewMlp` directly, never through `GteNewConfig::ensure_supported`, so the fields that method
  /// would check are set at whatever value keeps the struct buildable at `hidden_size`/`intermediate_size` 1; the
  /// rest are the published `Alibaba-NLP/gte-base-en-v1.5` values.
  fn one_wide_config() -> GteNewConfig {
    GteNewConfig {
      hidden_size: 1,
      num_hidden_layers: 1,
      num_attention_heads: 1,
      intermediate_size: 1,
      vocab_size: 30_528,
      type_vocab_size: 0,
      hidden_act: "gelu".to_string(),
      layer_norm_type: "layer_norm".to_string(),
      layer_norm_eps: 1e-12,
      position_embedding_type: "rope".to_string(),
      rope_theta: 500_000.0,
      rope_scaling: None,
      max_position_embeddings: 8192,
      pack_qkv: true,
      unpad_inputs: false,
      use_memory_efficient_attention: false,
    }
  }

  /// `up_gate_proj` is `(2 * intermediate, hidden)` and the reference splits its output as `up_states, gate =
  /// split(·, intermediate)` — the FIRST half is the raw multiplier and the SECOND is the half the activation is
  /// applied to, the opposite of ModernBERT's `Wi`. With hidden 1, intermediate 1, `up_gate_proj = [[1], [3]]`,
  /// `down_proj = [[1]]` with a zero bias and input `[1]`, the block is `1 * gelu_erf(3) = 2.995950`; activating
  /// the first half instead gives `3 * gelu_erf(1) = 2.524034`, and the tanh approximation of GELU at 3 gives
  /// `2.9963626`. All three are computed, not measured, and a 1e-5 tolerance tells them apart.
  #[test]
  fn the_second_half_of_up_gate_proj_is_activated() {
    let mut tensors = std::collections::HashMap::new();
    tensors.insert(
      "mlp.up_gate_proj.weight".to_string(),
      Tensor::new(&[[1f32], [3.0]], &Device::Cpu).unwrap(),
    );
    tensors.insert(
      "mlp.down_proj.weight".to_string(),
      Tensor::new(&[[1f32]], &Device::Cpu).unwrap(),
    );
    tensors.insert(
      "mlp.down_proj.bias".to_string(),
      Tensor::new(&[0f32], &Device::Cpu).unwrap(),
    );
    let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
    let mlp = GteNewMlp::load(&one_wide_config(), vb).unwrap();
    let out = mlp
      .forward(&Tensor::new(&[[1f32]], &Device::Cpu).unwrap())
      .unwrap();
    let value = out.to_vec2::<f32>().unwrap()[0][0];
    assert!((value - 2.995_95).abs() < 1e-5, "{value}");
  }
}
