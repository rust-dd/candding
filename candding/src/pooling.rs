//! Pooling of per-token hidden states into one vector per sequence.

use candle_core::DType;
use candle_core::Result;
use candle_core::Tensor;
use serde::Deserialize;
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pooling {
  Cls,
  Mean,
  LastToken,
}

/// `hidden` is `(batch, seq, hidden)`, `mask` is `(batch, seq)` in any dtype, `lengths` count real tokens per row.
pub fn pool(pooling: Pooling, hidden: &Tensor, mask: &Tensor, lengths: &[usize]) -> Result<Tensor> {
  match pooling {
    Pooling::Cls => hidden.narrow(1, 0, 1)?.squeeze(1),
    Pooling::Mean => mean(hidden, mask),
    Pooling::LastToken => last_token(hidden, lengths),
  }
}

/// Mask-weighted mean; the divisor is clamped at 1e-9 like sentence-transformers. Padded positions are selected
/// away rather than multiplied by zero: a padding row attends to little and can grow past the range of a half
/// dtype, and `inf * 0` is `NaN`, which would poison the whole vector.
fn mean(hidden: &Tensor, mask: &Tensor) -> Result<Tensor> {
  let keep = mask
    .to_dtype(DType::U8)?
    .unsqueeze(2)?
    .broadcast_as(hidden.shape())?;
  let summed = keep.where_cond(hidden, &hidden.zeros_like()?)?.sum(1)?;
  let counts = mask
    .to_dtype(hidden.dtype())?
    .unsqueeze(2)?
    .sum(1)?
    .maximum(1e-9)?;
  summed.broadcast_div(&counts)
}

/// Gathers position `length - 1` of every row, which is the last real token under right padding.
fn last_token(hidden: &Tensor, lengths: &[usize]) -> Result<Tensor> {
  let (batch, _, hidden_size) = hidden.dims3()?;
  let index: Vec<u32> = lengths.iter().map(|l| l.saturating_sub(1) as u32).collect();
  let index = Tensor::from_vec(index, (batch, 1, 1), hidden.device())?
    .broadcast_as((batch, 1, hidden_size))?
    .contiguous()?;
  hidden.gather(&index, 1)?.squeeze(1)
}

#[cfg(test)]
mod tests {
  use candle_core::Device;

  use super::*;

  fn sample() -> (Tensor, Tensor, Vec<usize>) {
    let hidden = Tensor::new(
      &[
        [[1f32, 2.0], [3.0, 4.0], [5.0, 6.0]],
        [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
      ],
      &Device::Cpu,
    )
    .unwrap();
    let mask = Tensor::new(&[[1u32, 1, 0], [1, 1, 1]], &Device::Cpu).unwrap();
    (hidden, mask, vec![2, 3])
  }

  fn rows(t: Tensor) -> Vec<Vec<f32>> {
    t.to_vec2::<f32>().unwrap()
  }

  #[test]
  fn cls_takes_first_token() {
    let (h, m, l) = sample();
    assert_eq!(
      rows(pool(Pooling::Cls, &h, &m, &l).unwrap()),
      vec![vec![1.0, 2.0], vec![1.0, 1.0]]
    );
  }

  #[test]
  fn mean_ignores_padding() {
    let (h, m, l) = sample();
    assert_eq!(
      rows(pool(Pooling::Mean, &h, &m, &l).unwrap()),
      vec![vec![2.0, 3.0], vec![2.0, 2.0]]
    );
  }

  #[test]
  fn last_token_uses_lengths() {
    let (h, m, l) = sample();
    assert_eq!(
      rows(pool(Pooling::LastToken, &h, &m, &l).unwrap()),
      vec![vec![3.0, 4.0], vec![3.0, 3.0]]
    );
  }

  #[test]
  fn serializes_snake_case() {
    assert_eq!(
      serde_json::to_string(&Pooling::LastToken).unwrap(),
      "\"last_token\""
    );
  }

  /// A padding position can overflow a half dtype and arrive as `inf`; multiplying it by a zero mask would give
  /// `NaN` and poison the row.
  #[test]
  fn mean_survives_a_non_finite_padded_position() {
    let hidden = Tensor::from_vec(
      vec![1.0f32, 3.0, f32::INFINITY, f32::INFINITY],
      (1, 2, 2),
      &Device::Cpu,
    )
    .unwrap();
    let mask = Tensor::new(&[[1u32, 0]], &Device::Cpu).unwrap();
    let pooled = pool(Pooling::Mean, &hidden, &mask, &[1])
      .unwrap()
      .to_vec2::<f32>()
      .unwrap();
    assert_eq!(pooled, vec![vec![1.0, 3.0]]);
  }
}
