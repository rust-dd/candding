//! Layer normalization that keeps its statistics in F32.
//!
//! candle's fused Metal kernel accumulates the mean and the variance in `float`, then casts both back to the input
//! dtype before it normalizes: in BF16 the subtraction `x - mean` therefore rounds two eight-bit mantissas against
//! each other, and a BERT encoder does it twenty-five times. The reference implementation normalizes in F32 and
//! casts the result, so candding upcasts here and hands the kernel an F32 tensor, which costs one cast per call and
//! keeps a half-precision run within the tolerance its dtype deserves.

use candle_core::DType;
use candle_core::Module;
use candle_core::Result;
use candle_core::Tensor;
use candle_nn::VarBuilder;

pub struct LayerNorm {
  inner: candle_nn::LayerNorm,
}

impl LayerNorm {
  /// Weight and bias are read in the checkpoint's layout and kept in F32, the dtype the statistics are computed in.
  pub fn load(vb: VarBuilder, size: usize, eps: f64) -> Result<Self> {
    let config = candle_nn::LayerNormConfig {
      eps,
      remove_mean: true,
      affine: true,
    };
    let inner = candle_nn::layer_norm(size, config, vb.set_dtype(DType::F32))?;
    Ok(Self { inner })
  }

  /// Weight only: a checkpoint with `norm_bias: false` has no bias tensor, and asking the VarBuilder for one fails
  /// the load. The statistics stay in F32 as in `load`.
  pub fn load_without_bias(vb: VarBuilder, size: usize, eps: f64) -> Result<Self> {
    let config = candle_nn::LayerNormConfig {
      eps,
      remove_mean: true,
      affine: false,
    };
    let inner = candle_nn::layer_norm(size, config, vb.set_dtype(DType::F32))?;
    Ok(Self { inner })
  }

  /// The output carries the input's dtype; only the normalization runs in F32.
  pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
    let dtype = xs.dtype();
    if dtype == DType::F32 {
      return self.inner.forward(xs);
    }
    self
      .inner
      .forward(&xs.to_dtype(DType::F32)?)?
      .to_dtype(dtype)
  }
}

#[cfg(test)]
mod tests {
  use candle_core::Device;
  use candle_nn::VarBuilder;
  use candle_nn::VarMap;

  use super::*;

  fn unit_norm(dtype: DType) -> LayerNorm {
    let mut varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, dtype, &Device::Cpu);
    let norm = LayerNorm::load(vb, 4, 1e-12).unwrap();
    varmap
      .set_one("weight", Tensor::ones(4, DType::F32, &Device::Cpu).unwrap())
      .unwrap();
    varmap
      .set_one("bias", Tensor::zeros(4, DType::F32, &Device::Cpu).unwrap())
      .unwrap();
    norm
  }

  #[test]
  fn output_keeps_the_input_dtype_and_is_centred() {
    let norm = unit_norm(DType::F32);
    let xs = Tensor::new(&[[1.0f32, 2.0, 3.0, 4.0]], &Device::Cpu).unwrap();
    let out = norm.forward(&xs).unwrap();
    assert_eq!(out.dtype(), DType::F32);
    let row = out.to_vec2::<f32>().unwrap().remove(0);
    let mean: f32 = row.iter().sum::<f32>() / 4.0;
    assert!(mean.abs() < 1e-5, "{row:?}");
  }

  /// The half-precision path must agree with the F32 one far more closely than a BF16 subtraction of two rounded
  /// values would: this is the deviation the fused kernel introduces.
  #[test]
  fn half_precision_tracks_the_f32_result() {
    let xs = Tensor::new(&[[10.0f32, 10.5, 11.0, 10.25]], &Device::Cpu).unwrap();
    let exact = unit_norm(DType::F32)
      .forward(&xs)
      .unwrap()
      .to_vec2::<f32>()
      .unwrap()
      .remove(0);
    let half = unit_norm(DType::F16)
      .forward(&xs.to_dtype(DType::F16).unwrap())
      .unwrap()
      .to_dtype(DType::F32)
      .unwrap()
      .to_vec2::<f32>()
      .unwrap()
      .remove(0);
    for (a, b) in exact.iter().zip(&half) {
      assert!((a - b).abs() < 2e-2, "{exact:?} vs {half:?}");
    }
  }

  /// A checkpoint whose norms have no bias tensor (ModernBERT's `norm_bias: false`) cannot be loaded through `load`,
  /// which asks for one; `load_without_bias` reads the weight alone and standardizes the same way.
  #[test]
  fn load_without_bias_reads_the_weight_alone() {
    let mut tensors = std::collections::HashMap::new();
    tensors.insert(
      "weight".to_string(),
      Tensor::new(&[1f32, 1.0, 1.0, 1.0], &Device::Cpu).unwrap(),
    );
    let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
    assert!(LayerNorm::load(vb.clone(), 4, 1e-5).is_err());
    let norm = LayerNorm::load_without_bias(vb, 4, 1e-5).unwrap();
    let out = norm
      .forward(&Tensor::new(&[[1f32, 2.0, 3.0, 6.0]], &Device::Cpu).unwrap())
      .unwrap();
    let expected = [-1.069045, -0.534522, 0.0, 1.603567];
    for (a, e) in out.to_vec2::<f32>().unwrap()[0].iter().zip(expected) {
      assert!((a - e).abs() < 1e-4, "{a} vs {e}");
    }
  }
}
