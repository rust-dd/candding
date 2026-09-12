use candle_core::DType;

use super::BackendSupport;
use super::DtypeSupport;
use super::Family;
use super::ModelDescriptor;
use super::Support;
use super::WeightsFormat;
use crate::pooling::Pooling;

/// Compact static form of a descriptor.
pub(crate) struct Entry {
  pub id: &'static str,
  pub family: Family,
  pub dim: usize,
  pub default_max_length: usize,
  pub pooling: Pooling,
  pub cpu: Support,
  pub metal: Support,
  pub cuda: Support,
  pub query_template: Option<&'static str>,
  pub passage_template: Option<&'static str>,
  pub default_instruction: Option<&'static str>,
  pub dense_dirs: &'static [&'static str],
  pub mrl: bool,
  /// A LayerNorm with no affine parameters over the pooled vector, after the Dense modules and before Matryoshka
  /// truncation. On the descriptor rather than `Entry`-only because the reference generator reads the descriptor
  /// and has to apply the same step.
  pub layer_norm_after_pooling: bool,
  pub gated: bool,
  pub default_dtype: DType,
  pub dtypes: DtypeSupport,
  pub license: &'static str,
  pub size_gb: f32,
  pub phase: u8,
  /// Off `ModelDescriptor` on purpose: the JSON schema, the website types and the generated table do not change
  /// for one model. It moves when a second entry needs it.
  pub weights: WeightsFormat,
  /// Dtypes this checkpoint computes correctly on an accelerator and not on the CPU, which `DtypeSupport` cannot
  /// say because it is per dtype and `Support` is per device, with no cross product between them. Off
  /// `ModelDescriptor` for the same reason `weights` is: two entries need it and no generated artifact changes.
  ///
  /// The case it exists for is candle's CPU f16 matmul, which accumulates in f16 where the Metal path does not:
  /// `jina-embeddings-v2-base-de` returns an all-NaN vector for every input measured and `-base-zh` for some
  /// inputs and not others. Marking f16 `Unsupported` instead would refuse the Metal runs that pass, so the
  /// registry keeps f16 `Verified` on the accelerator's evidence and the builder refuses the one combination.
  pub accel_only_dtypes: &'static [DType],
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
      default_instruction: self.default_instruction.map(str::to_string),
      dense_dirs: self.dense_dirs.iter().map(|d| d.to_string()).collect(),
      mrl: self.mrl,
      layer_norm_after_pooling: self.layer_norm_after_pooling,
      license: self.license.to_string(),
      size_gb: self.size_gb,
      gated: self.gated,
      phase: self.phase,
      backends: BackendSupport {
        cpu: self.cpu,
        metal: self.metal,
        cuda: self.cuda,
      },
      default_dtype: self.default_dtype,
      dtypes: self.dtypes,
    }
  }
}
