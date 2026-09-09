//! Steps applied to pooled vectors: truncation, normalization, extraction.

use candle_core::DType;
use candle_core::Tensor;

use crate::error::CanddingError;
use crate::error::Result;

/// L2-normalizes each row; the norm is clamped at 1e-12 to avoid dividing by zero.
pub fn normalize(xs: &Tensor) -> Result<Tensor> {
  let norms = xs.sqr()?.sum_keepdim(1)?.sqrt()?.maximum(1e-12)?;
  Ok(xs.broadcast_div(&norms)?)
}

/// Keeps the first `dim` columns, the Matryoshka prefix.
pub fn truncate_dim(xs: &Tensor, dim: usize) -> Result<Tensor> {
  let full = xs.dim(1)?;
  if dim == 0 || dim > full {
    return Err(CanddingError::InvalidDim {
      requested: dim,
      dim: full,
    });
  }
  Ok(xs.narrow(1, 0, dim)?)
}

pub fn to_rows(xs: &Tensor) -> Result<Vec<Vec<f32>>> {
  Ok(xs.to_dtype(DType::F32)?.to_vec2::<f32>()?)
}

#[cfg(test)]
mod tests {
  use candle_core::Device;

  use super::*;

  #[test]
  fn normalize_gives_unit_rows() {
    let xs = Tensor::new(&[[3f32, 4.0], [0.0, 2.0]], &Device::Cpu).unwrap();
    let rows = to_rows(&normalize(&xs).unwrap()).unwrap();
    assert_eq!(rows, vec![vec![0.6, 0.8], vec![0.0, 1.0]]);
  }

  #[test]
  fn truncate_keeps_prefix_and_rejects_bad_dims() {
    let xs = Tensor::new(&[[1f32, 2.0, 3.0]], &Device::Cpu).unwrap();
    assert_eq!(
      to_rows(&truncate_dim(&xs, 2).unwrap()).unwrap(),
      vec![vec![1.0, 2.0]]
    );
    assert!(matches!(
      truncate_dim(&xs, 4).unwrap_err(),
      CanddingError::InvalidDim {
        requested: 4,
        dim: 3
      }
    ));
    assert!(truncate_dim(&xs, 0).is_err());
  }
}
