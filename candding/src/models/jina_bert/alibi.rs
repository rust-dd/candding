use candle_core::DType;
use candle_core::Device;
use candle_core::Tensor;
use serde::Deserialize;
use serde::Serialize;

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

/// Which formula a `Family::JinaBert` checkpoint's own reference code computes for a head count that is **not**
/// a power of two. Every power-of-two head count (`small-en`'s eight, among others) takes `head_slopes`'s own
/// `if` branch on both sides, so the two variants can never disagree there — this only ever matters for a
/// checkpoint like `base-en`'s twelve heads or this reranker's own twelve.
///
/// `Canonical` is `jinaai/jina-bert-implementation`'s own `_get_alibi_head_slopes` — the shared upstream
/// repository every one of the six shipped `Family::JinaBert` embeddings checkpoints' `auto_map` names
/// (`registry::jina_bert`'s own doc comments), fetched directly from that repository's `main` branch and
/// confirmed to compute exactly `head_slopes` below, no halving anywhere in it.
///
/// `jinaai/jina-reranker-v1-tiny-en` does not name that shared repository: its own `config.json`'s `auto_map`
/// points at a `modeling_bert.py` bundled inside its own repository, and that file's own
/// `_get_alibi_head_slopes` (commit `aca45de6945b5dc6399abcd2a9c55ded5dc9111f`, fetched and read directly) halves
/// the interpolated tail after computing it, with the checkpoint's own comment: `# quick fix on large jump at
/// header=12`. That is a real, measured divergence between the two repositories' own published code, not a
/// numerical accident: patching a live forward pass of the checkpoint to use `Canonical` instead of its own
/// bundled code brought its output to within `6e-7` of candding's already-recorded one (ten components of the
/// CLS vector), where the checkpoint's own unpatched code disagreed by `1.03e-2` on the same ten components —
/// see `.superpowers/sdd/jina-bert-narrow-head-report.md` for the full forward-pass evidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum AlibiSlopeVariant {
  Canonical,
  /// `jinaai/jina-reranker-v1-tiny-en` alone, among every checkpoint this crate registers today.
  HalvedInterpolatedTail,
}

/// ALiBi as `JinaBertEncoder.rebuild_alibi_tensor` defines it: `alibi[0, h, i, j] = -slope_h * |i - j|`.
///
/// It holds the slope vector and nothing else, which is what makes a cache impossible to add by accident. The
/// reference caches — `register_buffer("alibi", rebuild_alibi_tensor(size=config.max_position_embeddings))` at
/// construction, which is 3.221 GB in F32 for twelve heads at 8192 before a single token is embedded — and that
/// is the one thing this family must not do. Building it per forward at the batch's own length costs about a
/// quarter of a percent of the attention matmuls it feeds.
pub struct AlibiBias {
  slopes: Vec<f64>,
}

impl AlibiBias {
  /// `variant` only ever changes the result when `num_heads` is not a power of two: `head_slopes` never reaches
  /// its own interpolated-tail branch otherwise, so there is nothing for `HalvedInterpolatedTail` to halve
  /// (`a_power_of_two_head_count_is_unaffected_by_either_variant` pins this). `tail_start` is `head_slopes`'s own
  /// `c`, recomputed rather than threaded out of it, because halving is a fact about which *checkpoint* this is,
  /// not about the closed-form slope formula itself.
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
mod tests;
