use candle_core::DType;
use candle_core::Device;
use candle_core::Tensor;
use candle_nn::rotary_emb::rope_i;

use crate::Result;

pub(super) struct VisionRotary {
  cos: Tensor,
  sin: Tensor,
}

impl VisionRotary {
  /// Within each head the first pairs rotate by patch row and the remaining pairs by column.
  /// The prepended zero-angle row leaves the class token unchanged in both projections.
  pub(super) fn new(
    grid: usize,
    trained_grid: usize,
    head_width: usize,
    dtype: DType,
    device: &Device,
  ) -> Result<Self> {
    let pairs = head_width / 4;
    let inv_freq: Vec<f32> = (0..pairs)
      .map(|i| 10_000.0f32.powf(-(i as f32) / pairs as f32))
      .collect();
    let mut angles = vec![0.0; head_width / 2];
    for row in 0..grid {
      for col in 0..grid {
        for coordinate in [row, col] {
          let position = coordinate as f32 / grid as f32 * trained_grid as f32;
          angles.extend(inv_freq.iter().map(|freq| position * freq));
        }
      }
    }
    let angles = Tensor::from_vec(angles, (1 + grid * grid, head_width / 2), device)?;
    Ok(Self {
      cos: angles.cos()?.to_dtype(dtype)?,
      sin: angles.sin()?.to_dtype(dtype)?,
    })
  }

  pub(super) fn apply(&self, projection: &Tensor) -> Result<Tensor> {
    Ok(rope_i(&projection.contiguous()?, &self.cos, &self.sin)?)
  }
}
