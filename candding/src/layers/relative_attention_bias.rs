use candle_core::DType;
use candle_core::Device;
use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Embedding;
use candle_nn::VarBuilder;
use candle_nn::embedding;

use crate::error::CanddingError;
use crate::error::Result;

pub(crate) const DEFAULT_NUM_BUCKETS: usize = 32;
pub(crate) const DEFAULT_MAX_DISTANCE: usize = 128;

/// T5 and MPNet split their buckets by direction. Near distances have one bucket each, farther ones
/// share logarithmically wider buckets. A positive offset places the key to the right of the query.
fn bucket(relative: i64, num_buckets: usize, max_distance: usize) -> u32 {
  let distance = relative.unsigned_abs() as usize;
  let half = num_buckets / 2;
  let exact = half / 2;
  let offset = if distance < exact {
    distance
  } else {
    let scaled =
      (distance as f32 / exact as f32).ln() / (max_distance as f64 / exact as f64).ln() as f32;
    (exact + (scaled * (half - exact) as f32) as usize).min(half - 1)
  };
  (if relative > 0 { half + offset } else { offset }) as u32
}

/// A learned per-head bias, shared across every encoder layer and every row in the batch.
pub(crate) struct RelativeAttentionBias {
  table: Embedding,
  num_buckets: usize,
  max_distance: usize,
}

impl RelativeAttentionBias {
  /// Loaded in F32: the bias composes with the padding floor in F32, with one cast at the end.
  pub(crate) fn load(
    vb: VarBuilder,
    num_buckets: usize,
    max_distance: usize,
    heads: usize,
  ) -> Result<Self> {
    if num_buckets < 4 || num_buckets > u32::MAX as usize || max_distance <= num_buckets / 4 {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "relative attention with {num_buckets} buckets and maximum distance {max_distance}"
      )));
    }
    Ok(Self {
      table: embedding(num_buckets, heads, vb.set_dtype(DType::F32))?,
      num_buckets,
      max_distance,
    })
  }

  /// Consecutive keys in a query row traverse consecutive relative offsets. Bucket each offset once.
  pub(crate) fn forward(&self, seq: usize, device: &Device) -> Result<Tensor> {
    let span = seq as i64 - 1;
    let offsets: Vec<u32> = (-span..=span)
      .map(|rel| bucket(rel, self.num_buckets, self.max_distance))
      .collect();
    let mut buckets = Vec::with_capacity(seq * seq);
    for start in (0..seq).rev() {
      buckets.extend_from_slice(&offsets[start..start + seq]);
    }
    let indices = Tensor::from_vec(buckets, (seq, seq), device)?;
    Ok(
      self
        .table
        .forward(&indices)?
        .permute((2, 0, 1))?
        .unsqueeze(0)?
        .contiguous()?,
    )
  }
}

#[cfg(test)]
mod tests {
  use std::collections::BTreeSet;

  use super::*;

  fn relative_position_bucket(rel: i64) -> u32 {
    bucket(rel, DEFAULT_NUM_BUCKETS, DEFAULT_MAX_DISTANCE)
  }

  /// `(first_distance, offset)` pairs read off `relative_position_bucket` for distances 0 to 400, past the catalog's 384 tokens.
  const OFFSETS: &[(i64, i64)] = &[
    (0, 0),
    (1, 1),
    (2, 2),
    (3, 3),
    (4, 4),
    (5, 5),
    (6, 6),
    (7, 7),
    (8, 8),
    (12, 9),
    (16, 10),
    (23, 11),
    (32, 12),
    (46, 13),
    (64, 14),
    (91, 15),
  ];

  fn expected_offset(distance: i64) -> i64 {
    OFFSETS
      .iter()
      .rev()
      .find(|(first, _)| distance >= *first)
      .expect("a non-negative distance")
      .1
  }

  /// The past half starts at bucket 0, the future half at 16, and a key right of its query lands in the future half.
  #[test]
  fn every_distance_lands_in_the_reference_bucket() {
    for rel in -400..=400i64 {
      let expected = if rel > 0 {
        (DEFAULT_NUM_BUCKETS as i64 / 2) + expected_offset(rel)
      } else {
        expected_offset(-rel)
      };
      assert_eq!(relative_position_bucket(rel) as i64, expected, "rel {rel}");
    }
  }

  /// Bucket 16 is unreachable, and the checkpoint agrees: its row is the only one within 0.006 of zero.
  /// A backwards sign convention would put the diagonal in that untrained row.
  #[test]
  fn bucket_sixteen_is_never_reached() {
    let used: BTreeSet<u32> = (-400..=400).map(relative_position_bucket).collect();
    assert!(!used.contains(&16), "the future half starts at 17");
    assert_eq!(used.len(), DEFAULT_NUM_BUCKETS - 1);
    assert_eq!(used.first().copied(), Some(0));
    assert_eq!(used.last().copied(), Some(DEFAULT_NUM_BUCKETS as u32 - 1));
  }

  /// A transposed bias or a `context - memory` subtraction inverts the sign, costing cosine 0.5371.
  #[test]
  fn the_diagonal_and_its_neighbours_pin_the_sign_convention() {
    assert_eq!(relative_position_bucket(0), 0);
    assert_eq!(relative_position_bucket(-1), 1);
    assert_eq!(relative_position_bucket(1), 17);
    assert_eq!(relative_position_bucket(-8), 8);
    assert_eq!(relative_position_bucket(8), 24);
  }

  /// The `min` against `half - 1` bites at distance 91, before `MAX_DISTANCE`, as in the reference.
  #[test]
  fn distant_keys_share_one_bucket_per_direction() {
    for rel in [91, 128, 200, 384, 400] {
      assert_eq!(relative_position_bucket(rel), 31, "rel {rel}");
      assert_eq!(relative_position_bucket(-rel), 15, "rel -{rel}");
    }
    assert_ne!(relative_position_bucket(90), relative_position_bucket(91));
  }

  #[test]
  fn a_checkpoint_can_change_both_the_bucket_count_and_the_logarithmic_scale() {
    assert_eq!(bucket(0, 16, 16), 0);
    assert_eq!(bucket(-4, 16, 16), 4);
    assert_eq!(bucket(4, 16, 16), 12);
    assert_eq!(bucket(8, 16, 16), 14);
    assert_eq!(bucket(8, 16, 64), 13);
    assert_eq!(bucket(100, 16, 64), 15);
  }
}
