use candle_core::Tensor;
use candle_nn::Linear;
use candle_nn::VarBuilder;
use candle_nn::linear;

use super::config::JinaBertConfig;
use crate::error::Result;
use crate::layers::activation::Activation;
use crate::layers::layer_norm::LayerNorm;
use crate::layers::mlp::GatedMlp;

/// Splits `mlp.gated_layers.weight`, the fused `(2I, H)` projection the reference applies in one matmul, into the
/// two `(I, H)` halves `GatedMlp` wants as separate `Linear`s. The product is identical either way, because the
/// fused matmul's output columns are exactly the two halves' outputs side by side.
///
/// `swapped` is which half the activation is applied to, and it is the checkpoint's own arrangement rather than a
/// preference: `JinaBertGLUMLP.forward` gates the **first** half and `base-code`'s `up_gated_layer` gates the
/// **second**. The `contiguous` calls cost nothing on a checkpoint tensor — a row range of a row-major `(2I, H)`
/// matrix is already contiguous — and say that the halves are split along the output dimension, which is the one
/// axis a split of a fused projection can take without permuting the rows it was trained with.
pub fn gate_and_up(fused: &Tensor, intermediate: usize, swapped: bool) -> Result<(Tensor, Tensor)> {
  let first = fused.narrow(0, 0, intermediate)?.contiguous()?;
  let second = fused.narrow(0, intermediate, intermediate)?.contiguous()?;
  Ok(if swapped {
    (second, first)
  } else {
    (first, second)
  })
}

/// The gated feed-forward. **`act` comes from `feed_forward_type`, not from `hidden_act`**: the reference's
/// constructor is `nn.ReLU()` for `reglu` and `nn.GELU()` for `geglu` and raises otherwise, so `hidden_act` is
/// read only by the non-gated `JinaBertIntermediate` that none of these six checkpoints instantiates.
/// `nn.GELU()` defaults to `approximate='none'`, the erf form, which `Activation::Gelu` matches; the two readings
/// agree for all six, and `JinaBertConfig::ensure_supported` refuses anything but `geglu` rather than letting the
/// family be right by accident.
///
/// The residual and the norm live **inside** this block for the base shape, which is why `JinaBertLayer::forward`
/// is just `mlp(attention_output)` with no add of its own. Dropping that residual is the family's most expensive
/// silent error, at a measured minimum cosine of 0.7169 on `small-en` and 0.3801 on `base-en`.
pub struct JinaBertMlp {
  gated: GatedMlp,
  layer_norm: LayerNorm,
}

impl JinaBertMlp {
  /// `vb` is `encoder.layer.{i}`. `mlp.gated_layers.weight` is `[2I, H]` with no bias and `mlp.wo` is
  /// `Linear(I, H)` with one.
  pub fn load(config: &JinaBertConfig, vb: VarBuilder) -> Result<Self> {
    let fused = vb.get(
      (2 * config.intermediate_size, config.hidden_size),
      "mlp.gated_layers.weight",
    )?;
    let (gate, up) = gate_and_up(&fused, config.intermediate_size, false)?;
    let down = linear(
      config.intermediate_size,
      config.hidden_size,
      vb.pp("mlp.wo"),
    )?;
    Ok(Self {
      gated: GatedMlp::new(
        Linear::new(gate, None),
        Linear::new(up, None),
        down,
        Activation::Gelu,
      ),
      layer_norm: LayerNorm::load(
        vb.pp("mlp.layernorm"),
        config.hidden_size,
        config.layer_norm_eps,
      )?,
    })
  }

  pub fn forward(&self, hidden: &Tensor) -> Result<Tensor> {
    let out = self.gated.forward(hidden)?;
    Ok(self.layer_norm.forward(&(out + hidden)?)?)
  }
}

#[cfg(test)]
mod tests {
  use candle_core::Device;

  use super::*;

  /// Both halves of the fused `(2I, H)` matrix, and which one the activation is applied to. The base shape gates
  /// the first half and `base-code` gates the second; swapping them is two characters and costs a measured
  /// minimum cosine of 0.6814 on `small-en` and 0.5396 on `base-en`, with no error anywhere. The cost on
  /// `base-code` is not stated because that shape does not load yet and the figure cannot be measured.
  #[test]
  fn the_fused_projection_splits_into_the_halves_each_shape_gates() {
    let mut values = vec![1f32; 2 * 3];
    values[3..].fill(2.0);
    let fused = Tensor::from_vec(values, (2, 3), &Device::Cpu).unwrap();
    let (gate, up) = gate_and_up(&fused, 1, false).unwrap();
    assert_eq!(
      gate.to_vec2::<f32>().unwrap(),
      vec![vec![1.0, 1.0, 1.0]],
      "base shape gates the first half"
    );
    assert_eq!(up.to_vec2::<f32>().unwrap(), vec![vec![2.0, 2.0, 2.0]]);
    let (gate, up) = gate_and_up(&fused, 1, true).unwrap();
    assert_eq!(
      gate.to_vec2::<f32>().unwrap(),
      vec![vec![2.0, 2.0, 2.0]],
      "base-code gates the second half"
    );
    assert_eq!(up.to_vec2::<f32>().unwrap(), vec![vec![1.0, 1.0, 1.0]]);
  }

  /// The block as a whole, not just the split: a one-dimensional hidden state through a fused matrix whose halves
  /// are 1 and 3 must give `gelu(1) * 3`, so gating the wrong half gives `gelu(3) * 1` and is a different number
  /// rather than a differently shaped tensor. That mistake is worth a measured minimum cosine of 0.6814 on
  /// `small-en` and 0.5396 on `base-en`, and nothing else in the family's tests reaches it: the model fixture's
  /// fused weight loads through `VarBuilder::get`, which initializes to zeros, so every model-level test computes
  /// this block with a dead feed-forward.
  #[test]
  fn the_block_gates_the_half_it_says_it_does() {
    let hidden = Tensor::new(&[[[1f32]]], &Device::Cpu).unwrap();
    let tensors = std::collections::HashMap::from([
      (
        "mlp.gated_layers.weight".to_string(),
        Tensor::new(&[[1f32], [3.0]], &Device::Cpu).unwrap(),
      ),
      (
        "mlp.wo.weight".to_string(),
        Tensor::new(&[[1f32]], &Device::Cpu).unwrap(),
      ),
      (
        "mlp.wo.bias".to_string(),
        Tensor::new(&[0f32], &Device::Cpu).unwrap(),
      ),
      (
        "mlp.layernorm.weight".to_string(),
        Tensor::new(&[1f32], &Device::Cpu).unwrap(),
      ),
      (
        "mlp.layernorm.bias".to_string(),
        Tensor::new(&[0f32], &Device::Cpu).unwrap(),
      ),
    ]);
    let vb = VarBuilder::from_tensors(tensors, candle_core::DType::F32, &Device::Cpu);
    let config: JinaBertConfig = serde_json::from_str(
      r#"{"vocab_size":8,"hidden_size":1,"num_hidden_layers":1,"num_attention_heads":1,
          "intermediate_size":1,"max_position_embeddings":8,"position_embedding_type":"alibi",
          "feed_forward_type":"geglu","type_vocab_size":2,"layer_norm_eps":1e-12}"#,
    )
    .unwrap();
    let mlp = JinaBertMlp::load(&config, vb).unwrap();
    let gated = mlp.gated.forward(&hidden).unwrap();
    let value = gated.flatten_all().unwrap().to_vec1::<f32>().unwrap()[0];
    assert!(
      (value - 2.524_034).abs() < 1e-5,
      "gelu(1) * 3 is 2.524034, gating the other half would give gelu(3) * 1 = 2.995950: {value}"
    );
  }
}
