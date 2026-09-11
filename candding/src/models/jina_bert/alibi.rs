use candle_core::DType;
use candle_core::Device;
use candle_core::Tensor;

use crate::error::Result;

/// `get_slopes_power_of_2` in closed form: its `start = 2 ** (-(2 ** -(log2(n) - 3)))` is `2^(-8/n)` and its
/// `[start * start**i]` is `slope_i = 2^(-8(i+1)/n)`. For eight heads that is `2^-1` down to `2^-8`.
fn power_of_two_slopes(n: usize) -> Vec<f64> {
  let ratio = 2f64.powf(-8.0 / n as f64);
  (0..n).map(|i| ratio.powi(i as i32 + 1)).collect()
}

/// `_get_alibi_head_slopes`. For a head count that is not a power of two the reference recurses, and the
/// recursion is one level deep for every input: `c` is the largest power of two at or below `n`, so `2 * c` is a
/// power of two and the recursive call takes the branch above. The tail is that sequence's every second entry,
/// `2^(-4(2k+1)/c)`, which for twelve heads appends `2^-0.5, 2^-1.5, 2^-2.5, 2^-3.5` **after** the eight powers
/// of two. The result is therefore not monotonic in head order, and that is the checkpoint's own arrangement:
/// `model.encoder.alibi[0, :, 0, 1]` of `jina-embeddings-v2-base-en` is exactly the negatives of this sequence.
#[allow(
  dead_code,
  reason = "this family's first caller is JinaBertModel::load in Task 5"
)]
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

/// ALiBi as `JinaBertEncoder.rebuild_alibi_tensor` defines it: `alibi[0, h, i, j] = -slope_h * |i - j|`.
///
/// It holds the slope vector and nothing else, which is what makes a cache impossible to add by accident. The
/// reference caches — `register_buffer("alibi", rebuild_alibi_tensor(size=config.max_position_embeddings))` at
/// construction, which is 3.221 GB in F32 for twelve heads at 8192 before a single token is embedded — and that
/// is the one thing this family must not do. Building it per forward at the batch's own length costs about a
/// quarter of a percent of the attention matmuls it feeds.
#[allow(
  dead_code,
  reason = "this family's first caller is JinaBertModel::load in Task 5"
)]
pub struct AlibiBias {
  slopes: Vec<f64>,
}

#[allow(
  dead_code,
  reason = "this family's first caller is JinaBertModel::load in Task 5"
)]
impl AlibiBias {
  pub fn new(num_heads: usize) -> Self {
    Self {
      slopes: head_slopes(num_heads),
    }
  }

  /// `(1, heads, seq, seq)` in F32, the dtype the reference builds it in, cast to the hidden dtype by
  /// `AttentionMask::padding_with_bias`. The distance is `|i - j|`, symmetric and non-negative, which is the same
  /// `arange`, `broadcast_sub` and `abs` idiom `layers::mask::sliding` already uses.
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
mod tests {
  use std::f64::consts::FRAC_1_SQRT_2;

  use super::*;

  /// `2^(-8(i+1)/n)` for every power of two the catalog can produce and two it cannot, which is the closed form
  /// of `get_slopes_power_of_2`. Eight heads is `small-en`.
  #[test]
  fn the_power_of_two_slopes_are_the_closed_form() {
    for n in [1usize, 2, 4, 8, 16] {
      let slopes = head_slopes(n);
      assert_eq!(slopes.len(), n);
      for (i, slope) in slopes.iter().enumerate() {
        let expected = 2f64.powf(-8.0 * (i + 1) as f64 / n as f64);
        assert!(
          (slope - expected).abs() < 1e-12,
          "n={n} head={i}: {slope} vs {expected}"
        );
      }
    }
    assert_eq!(head_slopes(8)[0], 0.5);
    assert_eq!(head_slopes(8)[7], 2f64.powi(-8));
  }

  /// Twelve heads takes the interpolated branch, and this is the published sequence: the eight powers of two
  /// first, then every second entry of the sixteen-head sequence. Heads 8 through 11 carry four of the five
  /// largest slopes and sit last, which is why a `sort()` or a `flip` is a silent error worth cosine 0.9020.
  #[test]
  fn the_twelve_head_slopes_are_the_interpolated_sequence() {
    let expected = [
      0.5,
      0.25,
      0.125,
      0.0625,
      0.03125,
      0.015625,
      0.0078125,
      0.00390625,
      FRAC_1_SQRT_2,
      0.3535533905932738,
      0.1767766952966369,
      0.08838834764831845,
    ];
    let slopes = head_slopes(12);
    assert_eq!(slopes.len(), 12);
    assert_eq!(slopes[0], 0.5, "head 0 is exactly 2^-1, the ratio at c = 8");
    assert!(
      (slopes[8] - 2f64.powf(-0.5)).abs() < 1e-12,
      "head 8 is 2^-0.5"
    );
    for (i, (got, want)) in slopes.iter().zip(expected).enumerate() {
      assert!((got - want).abs() < 1e-12, "head {i}: {got} vs {want}");
    }
  }

  /// The sequence is not sorted, and the test exists because sorting it is the well-meaning edit that breaks it:
  /// the slopes look like a decaying series until head 8.
  #[test]
  fn the_slopes_are_not_monotonic_in_head_order() {
    let slopes = head_slopes(12);
    let mut sorted = slopes.clone();
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
    assert_ne!(
      slopes, sorted,
      "heads 8..11 carry the large slopes and sit last"
    );
    assert!(slopes[8] > slopes[0], "head 8 is larger than head 0");
  }

  /// `(1, heads, seq, seq)` in F32, zero on the diagonal, never positive, and **symmetric** in its last two axes.
  /// The symmetry is the opposite of MPNet's assertion and it is the test that fails if someone transcribes
  /// ALiBi from a causal-decoder implementation: `JinaBertEncoder.rebuild_alibi_tensor` takes
  /// `torch.abs(memory_position - context_position)` and says in its own comment that the causal trick of
  /// exploiting softmax's shift invariance does not apply when no causal mask follows.
  #[test]
  fn the_bias_is_symmetric_negative_and_zero_on_the_diagonal() {
    let bias = AlibiBias::new(12).forward(5, &Device::Cpu).unwrap();
    assert_eq!(bias.dims(), &[1, 12, 5, 5]);
    assert_eq!(bias.dtype(), DType::F32);
    let flat = bias.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let at = |h: usize, i: usize, j: usize| flat[(h * 5 + i) * 5 + j];
    for h in 0..12 {
      for i in 0..5 {
        assert_eq!(at(h, i, i), 0.0, "head {h} diagonal {i}");
        for j in 0..5 {
          assert!(at(h, i, j) <= 0.0, "head {h} ({i},{j}) is {}", at(h, i, j));
          assert_eq!(
            at(h, i, j),
            at(h, j, i),
            "head {h} ({i},{j}) is not symmetric"
          );
        }
      }
    }
  }

  /// The first off-diagonal is the negated slope for its head, in head order, which pins the head axis and the
  /// sign together. Reversing the head order or dropping the negation both fail here.
  #[test]
  fn the_first_offdiagonal_is_the_negated_slope_of_its_head() {
    let slopes = head_slopes(8);
    let bias = AlibiBias::new(8).forward(4, &Device::Cpu).unwrap();
    let flat = bias.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    for (h, slope) in slopes.iter().enumerate() {
      let got = flat[(h * 4) * 4 + 1];
      assert!(
        (got - -(*slope as f32)).abs() < 1e-7,
        "head {h}: {got} vs {}",
        -slope
      );
      let far = flat[(h * 4) * 4 + 3];
      assert!(
        (far - -3.0 * *slope as f32).abs() < 1e-6,
        "head {h} at distance 3"
      );
    }
  }

  /// The tensor depends only on the head count and the sequence length — never on the weights, never on the
  /// batch, never on the row lengths — which is what makes it safe to build once per forward outside the layer
  /// loop and hand the same value to every layer.
  #[test]
  fn the_bias_depends_only_on_the_head_count_and_the_length() {
    let a = AlibiBias::new(4).forward(7, &Device::Cpu).unwrap();
    let b = AlibiBias::new(4).forward(7, &Device::Cpu).unwrap();
    assert_eq!(
      a.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
      b.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    );
  }
}
