//! Rotary embeddings for the family's three checkpoints: a base of 1000 for every one of them, dynamic NTK
//! rescaling past the trained length for `v1` and the Snowflake checkpoint (`rotary_scaling_factor` some), and
//! the same base at every length for `v1.5` (`rotary_scaling_factor` null). `layers::rope::RotaryEmbedding` builds
//! and applies the actual tables; this module only decides which base and which length to build one at.

use candle_core::DType;
use candle_core::Device;

use super::config::NomicBertConfig;
use crate::error::Result;
use crate::layers::rope::RotaryEmbedding;

/// The reference's dynamic-NTK rescaling, evaluated in f64 throughout:
/// `base * ((factor * seq / max_trained) - (factor - 1)) ^ (dim / (dim - 2))`.
/// Returns `base` unchanged at or below `max_trained`, where the reference does not rescale at all.
#[allow(dead_code)] // called only from this module's own tests until Task 6 wires NomicRotary into the encoder
pub fn dynamic_ntk_base(base: f64, factor: f64, max_trained: usize, seq: usize, dim: usize) -> f64 {
  if seq <= max_trained {
    return base;
  }
  let scaled = (factor * seq as f64 / max_trained as f64) - (factor - 1.0);
  base * scaled.powf(dim as f64 / (dim as f64 - 2.0))
}

/// One rotary table per `NomicBertConfig`: `cached` covers `0..max_trained_positions` at the configured base and
/// is reused for every batch at or below that length; a longer batch gets a fresh table instead of growing it.
#[allow(dead_code)] // constructed only by this module's own tests until Task 6 wires it into the encoder
pub struct NomicRotary {
  base: f64,
  factor: Option<f64>,
  max_trained: usize,
  head_dim: usize,
  dtype: DType,
  device: Device,
  cached: RotaryEmbedding,
}

impl NomicRotary {
  #[allow(dead_code)] // called only from this module's own tests until Task 6 wires NomicRotary into the encoder
  pub fn new(config: &NomicBertConfig, dtype: DType, device: &Device) -> Result<Self> {
    let head_dim = config.head_dim();
    let max_trained = config.max_trained_positions;
    let base = config.rotary_emb_base;
    let cached = RotaryEmbedding::new(head_dim, max_trained, base, dtype, device)?;
    Ok(Self {
      base,
      factor: config.scaling_factor(),
      max_trained,
      head_dim,
      dtype,
      device: device.clone(),
      cached,
    })
  }

  /// At or below the trained length this hands back the cached table, narrowed the same way it always is; past
  /// it, a fresh table is built at the dynamic-NTK base for a configured factor, or at the plain configured base
  /// for `v1.5`, whose `factor` is `None`.
  ///
  /// Two divergences from the reference, neither exercised by a fixture: it rescales by the *batch's* padded
  /// length rather than a row's own, so the same text embedded beside a longer neighbour gets a different table
  /// than it would embedded alone; and its cache only ever grows, remembering the longest length any batch has
  /// reached, where this recomputes a fresh table each time and keeps none of them. Every fixture batch is at or
  /// under the trained length, where both implementations agree exactly, which is why no fixture depends on
  /// either fact.
  #[allow(dead_code)] // called only from this module's own tests until Task 6 wires NomicRotary into the encoder
  pub fn for_length(&self, seq: usize) -> Result<Table<'_>> {
    if seq <= self.max_trained {
      return Ok(Table::Cached(&self.cached));
    }
    let base = self.factor.map_or(self.base, |factor| {
      dynamic_ntk_base(self.base, factor, self.max_trained, seq, self.head_dim)
    });
    Ok(Table::Fresh(RotaryEmbedding::new(
      self.head_dim,
      seq,
      base,
      self.dtype,
      &self.device,
    )?))
  }
}

/// The table `NomicRotary::for_length` hands back: the shared one for a batch within the trained length, or a
/// freshly built one at the rescaled base for a longer batch.
#[allow(dead_code)] // named only by this module's own tests until Task 6 wires NomicRotary into the encoder
pub enum Table<'a> {
  Cached(&'a RotaryEmbedding),
  Fresh(RotaryEmbedding),
}

impl Table<'_> {
  #[allow(dead_code)] // called only from this module's own tests until Task 6 wires NomicRotary into the encoder
  fn as_rope(&self) -> &RotaryEmbedding {
    match self {
      Table::Cached(rope) => rope,
      Table::Fresh(rope) => rope,
    }
  }
}

#[cfg(test)]
mod tests;
