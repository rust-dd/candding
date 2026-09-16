//! Compact static form of a sparse catalog entry, and its public runtime form.

use crate::models::SparseHead;
use crate::registry::BackendSupport;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;

/// Compact static form of a sparse catalog entry, parallel to `registry::Entry`: no pooling, no templates and no
/// `dense_dirs`, because a sparse head's own forward pass is the whole postprocessing step — there is no separate
/// pooling stage outside it to describe.
pub(crate) struct SparseEntry {
  pub id: &'static str,
  pub family: Family,
  pub head: SparseHead,
  pub vocab_size: usize,
  pub default_max_length: usize,
  pub cpu: Support,
  pub metal: Support,
  pub cuda: Support,
  pub dtypes: DtypeSupport,
  pub license: &'static str,
  pub size_gb: f32,
  pub phase: u8,
  pub weights: WeightsFormat,
  pub gated: bool,
}

impl SparseEntry {
  pub fn descriptor(&self) -> SparseDescriptor {
    SparseDescriptor {
      id: self.id.to_string(),
      family: self.family,
      head: self.head,
      vocab_size: self.vocab_size,
      default_max_length: self.default_max_length,
      backends: BackendSupport {
        cpu: self.cpu,
        metal: self.metal,
        cuda: self.cuda,
      },
      dtypes: self.dtypes,
      license: self.license.to_string(),
      size_gb: self.size_gb,
      phase: self.phase,
      weights: self.weights,
      gated: self.gated,
    }
  }
}

/// Everything the library knows about a sparse model beyond its weights, parallel to `ModelDescriptor` but with no
/// `dim`, `pooling` or `normalize`: a sparse row's width is `vocab_size`, and its head decides what pooled and
/// normalized mean, which is not the mean-then-unit-norm pipeline `ModelDescriptor` otherwise describes.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseDescriptor {
  pub id: String,
  pub family: Family,
  pub head: SparseHead,
  pub vocab_size: usize,
  pub default_max_length: usize,
  pub backends: BackendSupport,
  pub dtypes: DtypeSupport,
  pub license: String,
  pub size_gb: f32,
  pub phase: u8,
  pub weights: WeightsFormat,
  pub gated: bool,
}
