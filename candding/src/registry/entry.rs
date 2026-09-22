use candle_core::DType;

use super::BackendSupport;
use super::DtypeBackendSupport;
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
  /// Dtypes this checkpoint computes correctly on an accelerator and not on the CPU: the one fact `dtype_backends`
  /// cannot derive from `dtypes`/`cpu`/`metal`/`cuda` alone, since those four say what a dtype does on every
  /// device or what a device does for every dtype, never a dtype narrowed to one specific device. Off
  /// `ModelDescriptor` for the same reason `weights` is: two entries need it and no generated artifact changes.
  ///
  /// The case it exists for is candle's CPU f16 matmul, which accumulates in f16 where the Metal path does not:
  /// `jina-embeddings-v2-base-de` returns an all-NaN vector for every input measured and `-base-zh` for some
  /// inputs and not others. Marking f16 `Unsupported` instead would refuse the Metal runs that pass, so the
  /// registry keeps f16 `Verified` here and `dtype_backends` turns that, plus this field, into a `cpu:
  /// Unsupported, metal: Verified` row directly; the builder refuses the one combination that row names.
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
      dtype_backends: self.dtype_backends(),
    }
  }

  /// Derives the per-device breakdown this entry never states as 35 hand-written rows — see
  /// `DtypeBackendSupport`'s own doc for why a derivation off the two facts this struct already carries is safer
  /// than a new literal per entry. Three rules, applied per dtype and then per device:
  ///
  /// A flatly `Unsupported` dtype (`google/embeddinggemma-300m`'s own f16, whose residual overflows the format
  /// regardless of which device computes the matmul) reads `Unsupported` on every device: the flat status already
  /// refused it everywhere, and narrowing that to one device would let a caller reach a combination the catalog
  /// has always refused. `accel_only_dtypes` narrows the processor alone, and only when the flat status is not
  /// already `Unsupported` — `jinaai/jina-embeddings-v2-base-de`'s and `-base-zh`'s own f16, measured `Verified`
  /// on Metal and measured broken on the CPU (candle's own CPU f16 matmul accumulates in f16 where the Metal path
  /// does not), is the one case this axis exists for. Everywhere else, a device this entry's own model-wide
  /// `cpu`/`metal`/`cuda` field already calls `Untested` cannot suddenly carry a dtype-specific `Verified`:
  /// nothing was ever run there for this model, at any dtype, so the per-dtype cell for that device stays
  /// `Untested` too rather than inheriting a flat claim a device-blind reading of the old shape would have let it
  /// inherit — `Qwen/Qwen3-Embedding-8B`'s own f32 (flatly `Untested`, its 32 GB weights never run) and every
  /// entry's own cuda column (no workflow in this repository has ever built the cuda feature) both take this
  /// branch.
  fn dtype_backends(&self) -> DtypeBackendSupport {
    let row = |dtype: DType, flat: Support| -> BackendSupport {
      let for_device = |device_status: Support, accel_only_here: bool| -> Support {
        if flat == Support::Unsupported || accel_only_here {
          Support::Unsupported
        } else if device_status == Support::Untested {
          Support::Untested
        } else {
          flat
        }
      };
      BackendSupport {
        cpu: for_device(self.cpu, self.accel_only_dtypes.contains(&dtype)),
        metal: for_device(self.metal, false),
        cuda: for_device(self.cuda, false),
      }
    };
    DtypeBackendSupport {
      f32: row(DType::F32, self.dtypes.f32),
      f16: row(DType::F16, self.dtypes.f16),
      bf16: row(DType::BF16, self.dtypes.bf16),
    }
  }
}
