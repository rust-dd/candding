use super::BackendSupport;
use super::Family;
use super::ModelDescriptor;
use super::Support;
use crate::pooling::Pooling;

/// Compact static form of a descriptor; every entry normalizes, has no Dense modules and no MRL.
pub(crate) struct Entry {
  pub id: &'static str,
  pub family: Family,
  pub dim: usize,
  pub default_max_length: usize,
  pub pooling: Pooling,
  pub metal: Support,
  pub cuda: Support,
  pub query_template: Option<&'static str>,
  pub passage_template: Option<&'static str>,
  pub license: &'static str,
  pub size_gb: f32,
  pub phase: u8,
}

impl Entry {
  pub fn descriptor(&self) -> ModelDescriptor {
    ModelDescriptor {
      id: self.id.to_string(),
      family: self.family,
      dim: self.dim,
      default_max_length: self.default_max_length,
      pooling: self.pooling,
      normalize: true,
      query_template: self.query_template.map(str::to_string),
      passage_template: self.passage_template.map(str::to_string),
      default_instruction: None,
      dense_dirs: Vec::new(),
      mrl: false,
      license: self.license.to_string(),
      size_gb: self.size_gb,
      gated: false,
      phase: self.phase,
      backends: BackendSupport {
        cpu: Support::Verified,
        metal: self.metal,
        cuda: self.cuda,
      },
    }
  }
}
