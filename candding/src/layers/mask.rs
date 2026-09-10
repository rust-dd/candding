//! Attention masks built once per forward pass and handed to every layer.

use candle_core::DType;
use candle_core::Device;
use candle_core::Result;
use candle_core::Tensor;

/// Most negative finite value for a dtype; `-inf` would turn fully masked rows into NaN.
pub fn mask_min(dtype: DType) -> f64 {
  match dtype {
    DType::F16 => -65504.0,
    DType::BF16 => -3.3895e38,
    _ => f32::MIN as f64,
  }
}

/// `additive` broadcasts to `(batch, heads, seq, seq)`; on Metal it is pre-broadcast and contiguous for candle's
/// SDPA kernel. `causal` is honoured by that kernel directly and folded into `additive` on every other path;
/// `padding` and `sliding` are bidirectional masks with a padding term.
pub struct AttentionMask {
  additive: Option<Tensor>,
  causal: bool,
}

impl AttentionMask {
  pub fn none() -> Self {
    Self {
      additive: None,
      causal: false,
    }
  }

  pub fn additive(&self) -> Option<&Tensor> {
    self.additive.as_ref()
  }

  pub fn is_causal(&self) -> bool {
    self.causal
  }

  /// Padding only, bidirectional: `(batch, 1, 1, seq)` with the dtype floor on padded keys, or nothing when no row
  /// is padded. `lengths` holds one real-token count per row.
  pub fn padding(
    attention_mask: &Tensor,
    lengths: &[usize],
    num_heads: usize,
    dtype: DType,
  ) -> Result<Self> {
    let (batch, seq) = attention_mask.dims2()?;
    debug_assert_eq!(lengths.len(), batch, "one length per row");
    if lengths.iter().all(|&len| len == seq) {
      return Ok(Self::none());
    }
    let inverted = attention_mask.to_dtype(DType::F32)?.affine(-1.0, 1.0)?;
    let mask = inverted
      .affine(mask_min(dtype), 0.0)?
      .to_dtype(dtype)?
      .reshape((batch, 1, 1, seq))?;
    Ok(Self {
      additive: Some(broadcast_for_device(mask, batch, num_heads, seq)?),
      causal: false,
    })
  }

  /// Causal attention. When candle's Metal kernel will run (Metal and a head size it accepts) the kernel applies causality itself and no tensor is built; every other path gets a (1, 1, seq, seq) upper-triangular floor. There is no padding term: with right padding a real token never attends to a padding position.
  pub fn causal(seq: usize, head_dim: usize, dtype: DType, device: &Device) -> Result<Self> {
    if crate::layers::attention::metal_sdpa_applies(device, head_dim) {
      return Ok(Self {
        additive: None,
        causal: true,
      });
    }
    let floor = mask_min(dtype) as f32;
    let values: Vec<f32> = (0..seq)
      .flat_map(|i| (0..seq).map(move |j| if j > i { floor } else { 0.0 }))
      .collect();
    let mask = Tensor::from_vec(values, (1, 1, seq, seq), device)?.to_dtype(dtype)?;
    Ok(Self {
      additive: Some(mask),
      causal: false,
    })
  }

  /// Bidirectional sliding window combined with padding: position `i` attends to `j` when `|i - j| < window` and
  /// `j` is a real token, transformers' Gemma3 rule with an exclusive window. Nothing is built when the window
  /// covers the whole sequence and no row is padded.
  pub fn sliding(
    attention_mask: &Tensor,
    lengths: &[usize],
    window: usize,
    num_heads: usize,
    dtype: DType,
  ) -> Result<Self> {
    let (batch, seq) = attention_mask.dims2()?;
    debug_assert_eq!(lengths.len(), batch, "one length per row");
    if seq <= window && lengths.iter().all(|&len| len == seq) {
      return Ok(Self::none());
    }
    let device = attention_mask.device();
    let positions = Tensor::arange(0u32, seq as u32, device)?.to_dtype(DType::F32)?;
    let distance = positions
      .reshape((seq, 1))?
      .broadcast_sub(&positions.reshape((1, seq))?)?
      .abs()?;
    let band = distance.lt(window as f32)?.reshape((1, 1, seq, seq))?;
    let keys = attention_mask
      .to_dtype(DType::U8)?
      .reshape((batch, 1, 1, seq))?;
    let visible = band.broadcast_mul(&keys)?;
    let mask = visible
      .to_dtype(DType::F32)?
      .affine(-1.0, 1.0)?
      .affine(mask_min(dtype), 0.0)?
      .to_dtype(dtype)?;
    Ok(Self {
      additive: Some(broadcast_for_device(mask, batch, num_heads, seq)?),
      causal: false,
    })
  }
}

/// candle's Metal SDPA kernel wants the full `(batch, heads, seq, seq)` mask, contiguous, in the query dtype.
fn broadcast_for_device(
  mask: Tensor,
  batch: usize,
  num_heads: usize,
  seq: usize,
) -> Result<Tensor> {
  if mask.device().is_metal() {
    return mask
      .broadcast_as((batch, num_heads, seq, seq))?
      .contiguous();
  }
  Ok(mask)
}

#[cfg(test)]
mod tests {
  use candle_core::Device;
  use candle_core::Tensor;

  use super::*;

  #[test]
  fn padding_mask_zeroes_real_tokens_and_floors_padding() {
    let attention_mask = Tensor::new(&[[1u32, 1, 0], [1, 1, 1]], &Device::Cpu).unwrap();
    let mask = AttentionMask::padding(&attention_mask, &[2, 3], 4, DType::F16).unwrap();
    let additive = mask.additive().expect("padded rows produce a mask");
    assert_eq!(additive.dims(), &[2, 1, 1, 3]);
    assert_eq!(additive.dtype(), DType::F16);
    let values = additive
      .to_dtype(DType::F32)
      .unwrap()
      .flatten_all()
      .unwrap()
      .to_vec1::<f32>()
      .unwrap();
    assert_eq!(values, vec![0.0, 0.0, -65504.0, 0.0, 0.0, 0.0]);
    assert!(!mask.is_causal());
  }

  #[test]
  fn padding_mask_is_none_without_padding() {
    let attention_mask = Tensor::new(&[[1u32, 1], [1, 1]], &Device::Cpu).unwrap();
    let mask = AttentionMask::padding(&attention_mask, &[2, 2], 2, DType::F32).unwrap();
    assert!(mask.additive().is_none() && !mask.is_causal());
  }

  #[test]
  fn causal_mask_is_upper_triangular_on_cpu() {
    let mask = AttentionMask::causal(3, 128, DType::F32, &Device::Cpu).unwrap();
    let values = mask
      .additive()
      .unwrap()
      .squeeze(0)
      .unwrap()
      .squeeze(0)
      .unwrap()
      .to_vec2::<f32>()
      .unwrap();
    let floor = f32::MIN;
    assert_eq!(
      values,
      vec![
        vec![0.0, floor, floor],
        vec![0.0, 0.0, floor],
        vec![0.0, 0.0, 0.0]
      ]
    );
    assert!(
      !mask.is_causal(),
      "the flag is only raised for the Metal kernel"
    );
  }

  #[test]
  fn causal_mask_materializes_for_a_head_size_the_kernel_rejects() {
    let mask = AttentionMask::causal(3, 40, DType::F32, &Device::Cpu).unwrap();
    assert!(mask.additive().is_some());
  }

  /// Window 3 over six positions: row 0 has no padding, row 1 has two padded keys.
  #[test]
  fn sliding_mask_combines_the_window_with_padding() {
    let attention_mask =
      Tensor::new(&[[1u32, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]], &Device::Cpu).unwrap();
    let mask = AttentionMask::sliding(&attention_mask, &[6, 4], 3, 2, DType::F32).unwrap();
    let additive = mask
      .additive()
      .expect("a window narrower than the sequence produces a mask");
    assert_eq!(additive.dims(), &[2, 1, 6, 6]);
    let rows = additive.squeeze(1).unwrap().to_vec3::<f32>().unwrap();
    let floor = f32::MIN;
    let (row0, row1) = (&rows[0], &rows[1]);
    for (i, (cols0, cols1)) in row0.iter().zip(row1.iter()).enumerate() {
      for (j, (&value0, &value1)) in cols0.iter().zip(cols1.iter()).enumerate() {
        let in_window = i.abs_diff(j) < 3;
        assert_eq!(value0 == 0.0, in_window, "row 0 ({i}, {j})");
        let visible1 = in_window && j < 4;
        assert_eq!(value1 == 0.0, visible1, "row 1 ({i}, {j})");
        if !visible1 {
          assert_eq!(value1, floor);
        }
      }
    }
    assert!(!mask.is_causal());
  }

  #[test]
  fn sliding_mask_is_none_when_the_window_covers_everything() {
    let attention_mask = Tensor::new(&[[1u32, 1, 1]], &Device::Cpu).unwrap();
    let mask = AttentionMask::sliding(&attention_mask, &[3], 3, 1, DType::F32).unwrap();
    assert!(mask.additive().is_none());
    let padded = Tensor::new(&[[1u32, 1, 0]], &Device::Cpu).unwrap();
    let mask = AttentionMask::sliding(&padded, &[2], 3, 1, DType::F16).unwrap();
    let additive = mask.additive().expect("padding still needs a mask");
    assert_eq!(additive.dtype(), DType::F16);
    let rows = additive
      .to_dtype(DType::F32)
      .unwrap()
      .squeeze(1)
      .unwrap()
      .to_vec3::<f32>()
      .unwrap();
    assert_eq!(rows[0][0][2], -65504.0);
    assert_eq!(rows[0][0][1], 0.0);
  }

  #[test]
  fn mask_floor_per_dtype() {
    assert_eq!(mask_min(DType::F16), -65504.0);
    assert_eq!(mask_min(DType::F32), f32::MIN as f64);
    assert!(mask_min(DType::BF16) < -3.0e38);
  }
}
