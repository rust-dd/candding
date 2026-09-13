//! The gated feed-forward, `fc2(fc11(x) * silu(fc12(x)))` — `fc12` is the gate, `fc11` the up-projection — built
//! over `layers::mlp::GatedMlp`.

use candle_core::Tensor;
use candle_nn::VarBuilder;
use candle_nn::linear_no_bias;

use super::config::NomicBertConfig;
use crate::error::Result;
use crate::layers::activation::Activation;
use crate::layers::mlp::GatedMlp;

pub struct NomicBertMlp {
  gated: GatedMlp,
}

impl NomicBertMlp {
  /// `vb` is `encoder.layers.{i}`. `fc11`, `fc12` and `fc2` are three separate, bias-free tensors, unlike
  /// JinaBERT's fused gate; each is read through `linear_no_bias`, the same helper `attention.rs` uses for `Wqkv`
  /// and `out_proj`, so a checkpoint-free instance gets `DEFAULT_KAIMING_NORMAL` init with no seeding required.
  pub fn load(config: &NomicBertConfig, vb: VarBuilder) -> Result<Self> {
    let hidden = config.n_embd;
    let intermediate = config.n_inner;
    let fc11 = linear_no_bias(hidden, intermediate, vb.pp("mlp.fc11"))?;
    let fc12 = linear_no_bias(hidden, intermediate, vb.pp("mlp.fc12"))?;
    let fc2 = linear_no_bias(intermediate, hidden, vb.pp("mlp.fc2"))?;
    Ok(Self {
      gated: GatedMlp::new(fc12, fc11, fc2, Activation::Silu),
    })
  }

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

  /// This test loads `NomicBertMlp` directly and never calls `ensure_supported`, so the fields that method would
  /// refuse are set at whatever value keeps the struct buildable at `n_embd`/`n_inner` of 1; their values do not
  /// matter here.
  fn one_wide_config() -> NomicBertConfig {
    NomicBertConfig {
      n_embd: 1,
      n_head: 1,
      n_layer: 1,
      n_inner: 1,
      activation_function: "swiglu".to_string(),
      qkv_proj_bias: false,
      mlp_fc1_bias: false,
      mlp_fc2_bias: false,
      prenorm: false,
      causal: false,
      rotary_emb_interleaved: false,
      norm_mlp: false,
      type_vocab_size: 2,
      vocab_size: 8,
      pad_token_id: None,
      layer_norm_epsilon: 1e-12,
      rotary_emb_fraction: 1.0,
      rotary_emb_base: 1000.0,
      rotary_emb_scale_base: None,
      rotary_scaling_factor: None,
      max_trained_positions: 8,
      max_position_embeddings: None,
    }
  }

  /// `fc12` is the gate and `fc11` the up-projection: `y = fc11(x) * silu(fc12(x))`. With a one-dimensional hidden
  /// state of 1, `fc11 = [1]` and `fc12 = [3]`, the block is `1 * silu(3) = 2.857722`; gating `fc11` instead gives
  /// `3 * silu(1) = 2.193176`. Both are finite, both are unit length after normalization, and only this number
  /// tells them apart before a golden run does.
  #[test]
  fn the_block_gates_fc12() {
    let tensors = std::collections::HashMap::from([
      (
        "mlp.fc11.weight".to_string(),
        Tensor::new(&[[1f32]], &Device::Cpu).unwrap(),
      ),
      (
        "mlp.fc12.weight".to_string(),
        Tensor::new(&[[3f32]], &Device::Cpu).unwrap(),
      ),
      (
        "mlp.fc2.weight".to_string(),
        Tensor::new(&[[1f32]], &Device::Cpu).unwrap(),
      ),
    ]);
    let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
    let mlp = NomicBertMlp::load(&one_wide_config(), vb).unwrap();
    let hidden = Tensor::new(&[[1f32]], &Device::Cpu).unwrap();
    let value = mlp
      .forward(&hidden)
      .unwrap()
      .flatten_all()
      .unwrap()
      .to_vec1::<f32>()
      .unwrap()[0];
    assert!((value - 2.857_722).abs() < 1e-5, "{value}");
  }
}
