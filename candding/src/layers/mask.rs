//! Additive attention terms built once per forward pass and handed to every layer.
//!
//! A padding or causal mask is one such term, MPNet's learned relative position bias is another, and JinaBERT's
//! computed ALiBi term is a third: all are added to the scores after the scale and before the softmax, which is
//! the one place `layers::attention` applies this value on either path, so a family that needs a per-head bias
//! needs no change to the attention code at all.

use candle_core::DType;
use candle_core::Device;
use candle_core::Tensor;

use crate::error::CanddingError;
use crate::error::Result;

/// Most negative finite value for a dtype; `-inf` would turn fully masked rows into NaN.
pub fn mask_min(dtype: DType) -> f64 {
  match dtype {
    DType::F16 => -65504.0,
    DType::BF16 => -3.3895e38,
    _ => f32::MIN as f64,
  }
}

/// `additive` broadcasts to `(batch, heads, seq, seq)`; where candle's Metal SDPA kernel will run it carries that
/// shape already, as a view rather than a copy, and everywhere else it keeps the narrowest shape that broadcasts
/// on the matmul path. `causal` is honoured by the kernel directly and folded into `additive` on every other path;
/// `padding` and `sliding` are bidirectional masks with a padding term, and `padding_with_bias` is a padding term
/// composed with a per-head, per-query-row bias that is not a mask and never removes a key.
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
    head_dim: usize,
    dtype: DType,
  ) -> Result<Self> {
    let (batch, seq) = attention_mask.dims2()?;
    check_lengths(lengths, batch)?;
    if lengths.iter().all(|&len| len == seq) {
      return Ok(Self::none());
    }
    let inverted = attention_mask.to_dtype(DType::F32)?.affine(-1.0, 1.0)?;
    let mask = inverted
      .affine(mask_min(dtype), 0.0)?
      .to_dtype(dtype)?
      .reshape((batch, 1, 1, seq))?;
    Ok(Self {
      additive: Some(broadcast_for_device(mask, batch, num_heads, head_dim, seq)?),
      causal: false,
    })
  }

  /// Padding composed with a per-head additive bias, bidirectional. `bias` is `(1, heads, seq, seq)` in F32, the
  /// same tensor for every row of the batch; the result is `(batch, heads, seq, seq)` when any row is padded and
  /// keeps the bias's leading 1 when none is. The head broadcast is mandatory rather than an optimization: a
  /// padding mask is the same for every head and every query row and a bias is not.
  ///
  /// The composition is a selection rather than an addition, so a masked key column is exactly `mask_min(dtype)`
  /// and a real one is exactly the bias. Adding a bias of -11.27 to `mask_min(F16)`'s -65504 in F32 and casting
  /// happens to round back rather than to `-inf`, but only by about five half-precision steps, and `-inf` in a
  /// fully padded row is `NaN` after the softmax. This never returns `none()`: the bias has to reach every layer
  /// whether or not anything is padded.
  pub fn padding_with_bias(
    attention_mask: &Tensor,
    lengths: &[usize],
    bias: &Tensor,
    num_heads: usize,
    head_dim: usize,
    dtype: DType,
  ) -> Result<Self> {
    let (batch, seq) = attention_mask.dims2()?;
    check_lengths(lengths, batch)?;
    let combined = if lengths.iter().all(|&len| len == seq) {
      bias.to_dtype(dtype)?
    } else {
      let keep = attention_mask
        .to_dtype(DType::F32)?
        .reshape((batch, 1, 1, seq))?;
      let floor = keep.affine(-1.0, 1.0)?.affine(mask_min(dtype), 0.0)?;
      bias
        .broadcast_mul(&keep)?
        .broadcast_add(&floor)?
        .to_dtype(dtype)?
    };
    Ok(Self {
      additive: Some(broadcast_for_device(
        combined, batch, num_heads, head_dim, seq,
      )?),
      causal: false,
    })
  }

  /// Causal attention. When candle's Metal kernel will run (Metal and a head size it accepts) the kernel applies causality itself and no tensor is built; every other path gets a (1, 1, seq, seq) upper-triangular floor. There is no padding term: with right padding a real token never attends to a padding position.
  pub fn causal(seq: usize, head_dim: usize, dtype: DType, device: &Device) -> Result<Self> {
    if crate::layers::attention::metal_sdpa_applies(device, head_dim, dtype) {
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
  /// covers the whole sequence and no row is padded. Every position keeps its own key: a padding position further
  /// than the window from every real token would otherwise have no visible key at all, and candle's Metal kernel
  /// turns such a row into NaN when it divides by a zero softmax sum. Pooling discards those rows, so the value
  /// they carry does not matter, only that it is finite.
  pub fn sliding(
    attention_mask: &Tensor,
    lengths: &[usize],
    window: usize,
    num_heads: usize,
    head_dim: usize,
    dtype: DType,
  ) -> Result<Self> {
    let (batch, seq) = attention_mask.dims2()?;
    check_lengths(lengths, batch)?;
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
    let own_key = Tensor::eye(seq, DType::U8, device)?.reshape((1, 1, seq, seq))?;
    let visible = band.broadcast_mul(&keys)?.broadcast_maximum(&own_key)?;
    let mask = visible
      .to_dtype(DType::F32)?
      .affine(-1.0, 1.0)?
      .affine(mask_min(dtype), 0.0)?
      .to_dtype(dtype)?;
    Ok(Self {
      additive: Some(broadcast_for_device(mask, batch, num_heads, head_dim, seq)?),
      causal: false,
    })
  }
}

/// `lengths` is what every constructor above reads to decide whether a row is padded, and `all()` over a slice
/// that does not cover the batch is vacuously true for the rows it never reaches: a short slice returns an
/// unmasked attention, which reads padding as text. Wrong output rather than a failure is worth a returned error
/// rather than a `debug_assert`, which is compiled out of exactly the build where the mistake would go unseen.
pub(crate) fn check_lengths(lengths: &[usize], batch: usize) -> Result<()> {
  if lengths.len() != batch {
    return Err(CanddingError::LengthsMismatch {
      lengths: lengths.len(),
      rows: batch,
    });
  }
  Ok(())
}

/// candle's Metal SDPA kernel wants the full `(batch, heads, seq, seq)` mask in the query dtype, but only as a
/// shape: it offsets the mask pointer by the batch and head strides it is handed and loads every fragment with the
/// query-row stride it is handed, taking a unit stride on the last dimension alone, so a broadcast view with a
/// zero on each axis it repeats reaches it intact. Materializing those axes would cost `heads * seq` times the
/// memory of a padding term that is the same for every head and every query row. The head size and dtype decide
/// whether the kernel runs at all: the matmul path broadcasts the mask itself and wants the narrowest shape.
fn broadcast_for_device(
  mask: Tensor,
  batch: usize,
  num_heads: usize,
  head_dim: usize,
  seq: usize,
) -> Result<Tensor> {
  if crate::layers::attention::metal_sdpa_applies(mask.device(), head_dim, mask.dtype()) {
    return Ok(mask.broadcast_as((batch, num_heads, seq, seq))?);
  }
  Ok(mask)
}

#[cfg(test)]
mod tests;
