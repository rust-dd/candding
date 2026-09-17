//! The invariants beyond the two headline tests: padding, the decoder's transpose, and the output's sortedness.

use super::*;

/// A padded position's logit can be any sign; masking it away before `relu` must make it invisible to the max no
/// matter how extreme it is, not merely absent because it happened to be small. Two features would not stress this:
/// `LayerNorm` over exactly two values always normalizes to `±weight`, independent of how extreme the input was, so
/// this uses three, where the padded position's raw hidden vector is far more lopsided than any real position's.
#[test]
fn padded_positions_never_contribute() {
  let identity = Tensor::new(
    &[[1f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    &Device::Cpu,
  )
  .unwrap();
  let zero_bias = Tensor::new(&[0f32, 0.0, 0.0], &Device::Cpu).unwrap();
  let norm_weight = Tensor::new(&[1f32, 1.0, 1.0], &Device::Cpu).unwrap();
  // Picks out the first of the three post-`LayerNorm` features as the (single-column) logit.
  let decoder_weight = Tensor::new(&[[1f32, 0.0, 0.0]], &Device::Cpu).unwrap();
  let decoder_bias = Tensor::new(&[0f32], &Device::Cpu).unwrap();

  let build = || {
    head(
      Linear::new(identity.clone(), Some(zero_bias.clone())),
      norm(norm_weight.clone(), zero_bias.clone(), 3, 1e-12),
      decoder_weight.clone(),
      decoder_bias.clone(),
      CHUNK,
    )
  };

  // Real positions are nearly uniform across their three features, so their first feature survives `LayerNorm`
  // close to 0. The padded position is lopsided (one large feature, two very negative ones), which `LayerNorm`
  // turns into a clearly positive first feature — large enough to change the max if it were not masked away.
  let alone_hidden = Tensor::new(&[[[0.3f32, 0.3, 0.3], [0.31, 0.29, 0.3]]], &Device::Cpu).unwrap();
  let alone_mask = Tensor::new(&[[1u32, 1]], &Device::Cpu).unwrap();
  let padded_hidden = Tensor::new(
    &[[[0.3f32, 0.3, 0.3], [0.31, 0.29, 0.3], [50.0, -50.0, -50.0]]],
    &Device::Cpu,
  )
  .unwrap();
  let padded_mask = Tensor::new(&[[1u32, 1, 0]], &Device::Cpu).unwrap();

  let alone = build().pool_logits(&alone_hidden, &alone_mask).unwrap();
  let padded = build().pool_logits(&padded_hidden, &padded_mask).unwrap();
  assert_rows_close(&alone, &padded);
}

/// A tiny vocabulary where `decoder_weight` is not its own transpose: decoding without transposing computes a
/// different, dimensionally-valid answer instead of failing outright, so only the values catch the mistake.
#[test]
fn the_decoder_is_the_embedding_transposed() {
  let transform_weight = Tensor::new(&[[0f32, 0.0], [0.0, 0.0]], &Device::Cpu).unwrap();
  let transform_bias = Tensor::new(&[0f32, 0.0], &Device::Cpu).unwrap();
  // Both features collapse to their LayerNorm bias regardless of what `transform` computes, fixing the pre-decode
  // vector at [1.0, 2.0].
  let transform_norm = norm(
    Tensor::new(&[1f32, 1.0], &Device::Cpu).unwrap(),
    Tensor::new(&[1f32, 2.0], &Device::Cpu).unwrap(),
    2,
    1e-12,
  );
  let decoder_weight = Tensor::new(&[[1f32, 10.0], [100.0, 1000.0]], &Device::Cpu).unwrap();
  let decoder_bias = Tensor::new(&[0f32, 0.0], &Device::Cpu).unwrap();
  let model = head(
    Linear::new(transform_weight, Some(transform_bias)),
    transform_norm,
    decoder_weight,
    decoder_bias,
    CHUNK,
  );

  let hidden = Tensor::new(&[[[0f32, 0.0]]], &Device::Cpu).unwrap();
  let mask = Tensor::new(&[[1u32]], &Device::Cpu).unwrap();
  let rows = model.pool_logits(&hidden, &mask).unwrap();

  // Transposed (correct): logits = [1,2] · row_j of decoder_weight = [1·1+2·10, 1·100+2·1000] = [21, 2100].
  // Untransposed would instead contract the other axis: [1·1+2·100, 1·10+2·1000] = [201, 2010].
  assert_eq!(rows[0].indices, vec![0, 1]);
  let expected = [22f32.ln(), 2101f32.ln()];
  for (got, want) in rows[0].values.iter().zip(expected) {
    assert!((got - want).abs() < 1e-4, "{got} vs {want}");
  }
}

/// The head's own output is exactly `SparseEmbedding::from_pairs`'s contract: ascending indices, a column whose
/// weight is exactly 0 dropped rather than kept, and — since `relu` output is never negative — every surviving
/// value here is positive, even though the contract itself only promises nonzero.
#[test]
fn output_is_sorted_and_positive() {
  let transform = Linear::new(
    Tensor::new(&[[0f32]], &Device::Cpu).unwrap(),
    Some(Tensor::new(&[0f32], &Device::Cpu).unwrap()),
  );
  let transform_norm = norm(
    Tensor::new(&[1f32], &Device::Cpu).unwrap(),
    Tensor::new(&[2f32], &Device::Cpu).unwrap(),
    1,
    1e-12,
  );
  // logits = 2.0 · [-1, 1, 0.5] = [-2.0, 2.0, 1.0]; column 0's weight is exactly 0 after `relu` and drops out.
  let decoder_weight = Tensor::new(&[[-1f32], [1.0], [0.5]], &Device::Cpu).unwrap();
  let decoder_bias = Tensor::new(&[0f32, 0.0, 0.0], &Device::Cpu).unwrap();
  let model = head(
    transform,
    transform_norm,
    decoder_weight,
    decoder_bias,
    CHUNK,
  );

  let hidden = Tensor::new(&[[[0f32]]], &Device::Cpu).unwrap();
  let mask = Tensor::new(&[[1u32]], &Device::Cpu).unwrap();
  let rows = model.pool_logits(&hidden, &mask).unwrap();

  assert_eq!(rows[0].indices, vec![1, 2]);
  assert!(rows[0].indices.windows(2).all(|w| w[0] < w[1]));
  assert!(rows[0].values.iter().all(|&v| v > 0.0));
  let expected = [3f32.ln(), 2f32.ln()];
  for (got, want) in rows[0].values.iter().zip(expected) {
    assert!((got - want).abs() < 1e-5, "{got} vs {want}");
  }
}
