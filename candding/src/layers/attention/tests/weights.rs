//! `scaled_dot_product_with_weights`: the sibling that hands back the softmax weights
//! `scaled_dot_product` computes and immediately discards.

use super::*;

/// On CPU `scaled_dot_product` never takes the fused path, so both functions run the same shared
/// `matmul_attention` for the same inputs. Proves the sibling has not drifted from the function it shadows on
/// the path they both actually share.
#[test]
fn scaled_dot_product_and_the_weighted_sibling_agree_on_cpu() {
  let q = Tensor::randn(0f32, 1.0, (2, 4, 3, 8), &Device::Cpu).unwrap();
  let k = Tensor::randn(0f32, 1.0, (2, 4, 3, 8), &Device::Cpu).unwrap();
  let v = Tensor::randn(0f32, 1.0, (2, 4, 3, 8), &Device::Cpu).unwrap();
  let attention_mask = Tensor::new(&[[1u32, 1, 0], [1, 1, 1]], &Device::Cpu).unwrap();
  let mask = AttentionMask::padding(&attention_mask, &[2, 3], 4, 8, DType::F32).unwrap();
  let plain = scaled_dot_product(&q, &k, &v, &mask, 0.5).unwrap();
  let (with_weights, _weights) = scaled_dot_product_with_weights(&q, &k, &v, &mask, 0.5).unwrap();
  let diff = max_diff(&plain, &with_weights);
  assert!(diff < 1e-6, "cpu context max abs diff {diff}");
}

/// The one case where the two functions genuinely run different code: on Metal, at a head size the fused kernel
/// accepts, `scaled_dot_product` takes `candle_nn::ops::sdpa` and `scaled_dot_product_with_weights` still takes
/// the matmul path, because the fused kernel has no intermediate to hand back. Their contexts must still agree —
/// two algorithms computing the same softmax-weighted sum — to a looser tolerance than the CPU case above, since
/// the fused kernel is free to accumulate in a different order. Context agreement alone is not enough to prove the
/// sibling stayed off the fused path, though: a mutant that took the fused path for the context too would still
/// pass that check, since it would be comparing the fused kernel to itself. The row-sums-to-one check below is
/// what actually distinguishes them, because the fused kernel has no softmax tensor to hand back — a version that
/// took it would have to fabricate one, and a fabricated tensor summing to exactly 1 in every row is not
/// plausible. This is the only test that can catch the sibling taking the fused path at all: `metal_sdpa_applies`
/// is false on CPU regardless of which path either function requests, so the CPU test above cannot.
#[cfg(feature = "metal")]
#[test]
fn scaled_dot_product_and_the_weighted_sibling_agree_on_metal() {
  let device = Device::new_metal(0).expect("a metal device");
  let head_dim = 64;
  assert!(metal_sdpa_applies(&device, head_dim, DType::F32));
  let q = Tensor::randn(0f32, 1.0, (2, 4, 5, head_dim), &device).unwrap();
  let k = Tensor::randn(0f32, 1.0, (2, 4, 5, head_dim), &device).unwrap();
  let v = Tensor::randn(0f32, 1.0, (2, 4, 5, head_dim), &device).unwrap();
  let scale = 1.0 / (head_dim as f64).sqrt();
  let fused = scaled_dot_product(&q, &k, &v, &AttentionMask::none(), scale).unwrap();
  let (matmul, weights) =
    scaled_dot_product_with_weights(&q, &k, &v, &AttentionMask::none(), scale).unwrap();
  let diff = max_diff(
    &fused.to_device(&Device::Cpu).unwrap(),
    &matmul.to_device(&Device::Cpu).unwrap(),
  );
  assert!(diff < 1e-4, "fused vs matmul max abs diff {diff}");
  let sums = values(&weights.sum(3).unwrap().to_device(&Device::Cpu).unwrap());
  for sum in sums {
    assert!((sum - 1.0).abs() < 1e-4, "{sum}");
  }
}

/// `scaled_dot_product_with_weights` on two query rows against the same keys the file's other hand computation
/// uses: row 0 sees scores `[0, ln 3]`, softmax `[0.25, 0.75]`; row 1 sees equal scores `[0, 0]`, softmax
/// `[0.5, 0.5]`. Two different rows from one call, both checked against arithmetic worked out here rather than a
/// recorded snapshot. `v` is deliberately not the identity matrix: the softmax weights do not depend on `v` at
/// all, but a `v` of `I` would make the context numerically equal to the weights, so a mutant that returned the
/// context in the weights slot would still pass this assertion by coincidence.
#[test]
fn weights_match_hand_computation() {
  let q = t(&[1.0, 0.0, 0.0, 1.0], (1, 1, 2, 2));
  let k = t(&[0.0, 0.0, 3f32.ln(), 0.0], (1, 1, 2, 2));
  let v = t(&[2.0, 3.0, 5.0, 7.0], (1, 1, 2, 2));
  let (_, weights) =
    scaled_dot_product_with_weights(&q, &k, &v, &AttentionMask::none(), 1.0).unwrap();
  let rows = weights
    .squeeze(0)
    .unwrap()
    .squeeze(0)
    .unwrap()
    .to_vec2::<f32>()
    .unwrap();
  assert!(
    (rows[0][0] - 0.25).abs() < 1e-6 && (rows[0][1] - 0.75).abs() < 1e-6,
    "{rows:?}"
  );
  assert!(
    (rows[1][0] - 0.5).abs() < 1e-6 && (rows[1][1] - 0.5).abs() < 1e-6,
    "{rows:?}"
  );
}

/// The property that makes a softmax output a set of weights at all, whatever the scores were: every row sums to
/// one.
#[test]
fn each_row_of_the_weights_sums_to_one() {
  let q = Tensor::randn(0f32, 1.0, (2, 3, 4, 5), &Device::Cpu).unwrap();
  let k = Tensor::randn(0f32, 1.0, (2, 3, 4, 5), &Device::Cpu).unwrap();
  let v = Tensor::randn(0f32, 1.0, (2, 3, 4, 5), &Device::Cpu).unwrap();
  let (_, weights) =
    scaled_dot_product_with_weights(&q, &k, &v, &AttentionMask::none(), 0.4).unwrap();
  let sums = values(&weights.sum(3).unwrap());
  for sum in sums {
    assert!((sum - 1.0).abs() < 1e-5, "{sum}");
  }
}

/// A masked key's score is floored to `mask_min`, whose softmax weight is indistinguishable from zero: the real
/// query's own weights row, not just the context it produces, must carry that zero forward rather than some
/// residual mass leaking through the softmax. `v` is deliberately not the identity matrix, for the same reason as
/// `weights_match_hand_computation`: with `v = I` the context and the weights are numerically the same tensor,
/// which would hide a mutant that swapped one for the other.
#[test]
fn a_padded_position_contributes_nothing_to_a_real_positions_row() {
  let q = t(&[1.0, 0.0], (1, 1, 1, 2));
  let k = t(&[0.0, 0.0, 3f32.ln(), 0.0], (1, 1, 2, 2));
  let v = t(&[9.0, 4.0, 6.0, 2.0], (1, 1, 2, 2));
  let attention_mask = Tensor::new(&[[1u32, 0]], &Device::Cpu).unwrap();
  let mask = AttentionMask::padding(&attention_mask, &[1], 1, 2, DType::F32).unwrap();
  let (_, weights) = scaled_dot_product_with_weights(&q, &k, &v, &mask, 1.0).unwrap();
  let row = values(&weights);
  assert!(
    (row[0] - 1.0).abs() < 1e-6 && row[1].abs() < 1e-6,
    "{row:?}"
  );
}
