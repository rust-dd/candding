use candle_core::DType;
use candle_core::Device;
use candle_core::Tensor;
use serde::Deserialize;
use serde::Serialize;

use crate::error::Result;

/// `get_slopes_power_of_2` in closed form: `slope_i = 2^(-8(i+1)/n)`.
fn power_of_two_slopes(n: usize) -> Vec<f64> {
  let ratio = 2f64.powf(-8.0 / n as f64);
  (0..n).map(|i| ratio.powi(i as i32 + 1)).collect()
}

/// `_get_alibi_head_slopes`: past the largest power of two `c`, the heads take every second slope of the `2 * c`
/// sequence, so the order is not monotonic, matching the checkpoint's own `alibi` buffer.
pub fn head_slopes(n: usize) -> Vec<f64> {
  if n.is_power_of_two() {
    return power_of_two_slopes(n);
  }
  let c = n.next_power_of_two() / 2;
  let mut slopes = power_of_two_slopes(c);
  slopes.extend(
    power_of_two_slopes(2 * c)
      .into_iter()
      .step_by(2)
      .take(n - c),
  );
  slopes
}

/// The ALiBi slope formula of a JinaBERT checkpoint whose head count is not a power of two; the variants differ only
/// in the heads past the largest power of two.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum AlibiSlopeVariant {
  /// The shared JinaBERT implementation's slopes, for every embedding checkpoint.
  Canonical,
  /// Those slopes with the tail heads halved, as `jinaai/jina-reranker-v1-tiny-en`'s bundled code computes them.
  HalvedInterpolatedTail,
}

/// ALiBi as `JinaBertEncoder.rebuild_alibi_tensor` defines it: `alibi[0, h, i, j] = -slope_h * |i - j|`.
/// Built per forward at the batch's length; the reference's cached buffer at 8192 positions is 3.2 GB in F32.
pub struct AlibiBias {
  slopes: Vec<f64>,
}

impl AlibiBias {
  /// `variant` matters only when `num_heads` is not a power of two; it halves the slopes past `head_slopes`' `c`.
  pub fn new(num_heads: usize, variant: AlibiSlopeVariant) -> Self {
    let mut slopes = head_slopes(num_heads);
    if variant == AlibiSlopeVariant::HalvedInterpolatedTail && !num_heads.is_power_of_two() {
      let tail_start = num_heads.next_power_of_two() / 2;
      for slope in &mut slopes[tail_start..] {
        *slope /= 2.0;
      }
    }
    Self { slopes }
  }

  /// `(1, heads, seq, seq)` in F32, as the reference builds it; `AttentionMask::padding_with_bias` casts it.
  pub fn forward(&self, seq: usize, device: &Device) -> Result<Tensor> {
    let positions = Tensor::arange(0u32, seq as u32, device)?.to_dtype(DType::F32)?;
    let distance = positions
      .reshape((seq, 1))?
      .broadcast_sub(&positions.reshape((1, seq))?)?
      .abs()?;
    let negated: Vec<f32> = self.slopes.iter().map(|s| -(*s as f32)).collect();
    let slopes = Tensor::from_vec(negated, (self.slopes.len(), 1, 1), device)?;
    Ok(
      distance
        .broadcast_mul(&slopes)?
        .unsqueeze(0)?
        .contiguous()?,
    )
  }
}

#[cfg(test)]
mod tests;
