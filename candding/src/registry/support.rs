//! Verification status types every catalog shares: whether a model's output has been checked on a backend or in a
//! dtype, the per-device dtype axis derived from those two, and the serde shape a `DType` field uses.

mod cells;

use candle_core::DType;
use candle_core::Device;
pub(crate) use cells::Backend;
pub(crate) use cells::CellException;
use serde::Deserialize;
use serde::Serialize;

/// Whether a model's output has been checked on a backend or in a dtype with the golden or parity suites.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Support {
  Verified,
  Pending,
  Untested,
  /// Checked and found not to work: the run missed the tolerance or the combination cannot execute.
  Unsupported,
  /// There is no such axis for this entry: not "not yet checked" (`Untested`) and not "checked and refused"
  /// (`Unsupported`), because there is no device and no numeric format anywhere in the computation for either of
  /// those to describe. `Qdrant/bm25` is the one entry this applies to today, on every backend and every dtype
  /// alike, since string and scalar arithmetic runs the same way regardless of which `Device` or `DType` a caller
  /// never supplies.
  NotApplicable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendSupport {
  pub cpu: Support,
  pub metal: Support,
  pub cuda: Support,
}

impl BackendSupport {
  /// Descriptors built from a snapshot rather than the registry start unverified everywhere.
  pub fn untested() -> Self {
    Self {
      cpu: Support::Untested,
      metal: Support::Untested,
      cuda: Support::Untested,
    }
  }

  /// Whether this row is a dtype that runs only on an accelerator: refused on the processor and not refused on
  /// Metal. Every catalog's `dtype_needs_accelerator` answers with this, from the same row its builder refuses
  /// from, so the answer cannot disagree with what a build does. BF16 reads `true` wherever Metal does not refuse
  /// it, because the processor refuses BF16 for every entry.
  pub fn needs_accelerator(&self) -> bool {
    self.cpu == Support::Unsupported && self.metal != Support::Unsupported
  }

  /// No device axis exists for this entry at all — `Qdrant/bm25`'s own shape, not a stronger or weaker claim
  /// than `untested()`: `Untested` says a check could run here and has not; this says there is no `Device` this
  /// computation ever touches for a check to run against.
  pub const fn not_applicable() -> Self {
    Self {
      cpu: Support::NotApplicable,
      metal: Support::NotApplicable,
      cuda: Support::NotApplicable,
    }
  }

  /// Picks the field a runtime `&Device` addresses, so a caller holding one never has to spell out its own
  /// `if device.is_cpu() { .. } else if device.is_metal() { .. } else { .. }` to read a triple this type already
  /// names by field.
  pub fn for_device(&self, device: &Device) -> Support {
    self.get(Backend::of(device))
  }
}

/// Per-dtype verification status, one per numeric format and shared by every device: the fact each catalog entry
/// states, which `DtypeBackendSupport::derive` turns into the per-device rows its descriptor carries. Crate-private,
/// because no descriptor carries it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DtypeSupport {
  pub f32: Support,
  pub f16: Support,
  pub bf16: Support,
}

impl DtypeSupport {
  /// A new entry before its first golden run; `registry/tests/mod.rs` asserts unconditionally that no entry is left this way, so a milestone's last task fails loudly if it forgot a flip.
  pub const fn pending() -> Self {
    Self {
      f32: Support::Pending,
      f16: Support::Pending,
      bf16: Support::Pending,
    }
  }

  /// No numeric-format axis exists for this entry at all — the dtype counterpart of `BackendSupport::
  /// not_applicable`, for the same one entry: a computation with no tensor has no `DType` for `f32`/`f16`/`bf16`
  /// to describe the verification of.
  pub const fn not_applicable() -> Self {
    Self {
      f32: Support::NotApplicable,
      f16: Support::NotApplicable,
      bf16: Support::NotApplicable,
    }
  }

  /// Every dtype measured against the reference: the BERT, Qwen3, XLM-RoBERTa, MPNet, JinaBERT, NomicBERT and ModernBERT entries.
  pub const fn verified() -> Self {
    Self {
      f32: Support::Verified,
      f16: Support::Verified,
      bf16: Support::Verified,
    }
  }

  pub fn status(&self, dtype: DType) -> Support {
    match dtype {
      DType::F16 => self.f16,
      DType::BF16 => self.bf16,
      _ => self.f32,
    }
  }
}

/// `BackendSupport`'s own cpu/metal/cuda triple, once per numeric format instead of once per entry: the cross
/// product neither `DtypeSupport` (one status per format, shared by every device) nor `Support` alone (one status
/// per device, shared by every format) can say on its own. Every catalog's descriptor carries it —
/// `ModelDescriptor`, `SparseDescriptor`, `MultiVectorDescriptor` and `RerankDescriptor` — because the catalogs
/// hold dtypes a checkpoint computes correctly on the accelerator and not on the processor: BF16 for every entry
/// with a processor, two dense jina-embeddings-v2 checkpoints' F16, and among the others `BAAI/bge-m3`'s sparse
/// head, the MiniCOIL entry and every reranker, all F16.
///
/// No entry states these nine cells by hand. `derive` builds every field from the facts each entry literal already
/// carries — `dtypes`, the model-wide `cpu`/`metal`/`cuda` and `accel_only_dtypes` — so one function, not one
/// transcription per entry, is the place a conversion can go wrong. The one exception is a cell a run decided that
/// those rules cannot state, which a rerank entry lists as a `CellException` with the run that decided it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DtypeBackendSupport {
  pub f32: BackendSupport,
  pub f16: BackendSupport,
  pub bf16: BackendSupport,
}

impl DtypeBackendSupport {
  /// Descriptors built from a snapshot rather than the registry start unverified everywhere, the same rule
  /// `BackendSupport::untested` states for one row instead of three.
  pub fn untested() -> Self {
    Self {
      f32: BackendSupport::untested(),
      f16: BackendSupport::untested(),
      bf16: BackendSupport::untested(),
    }
  }

  /// The full cpu/metal/cuda row for one format, for a caller that wants more than one cell of it (`describe`'s
  /// own per-dtype line, the builder's refusal check, which needs to tell a model-wide miss from a cpu-only one).
  pub fn row(&self, dtype: DType) -> BackendSupport {
    match dtype {
      DType::F16 => self.f16,
      DType::BF16 => self.bf16,
      _ => self.f32,
    }
  }

  /// One format on one device — `DtypeSupport::status`'s own signature with a `Device` added, for a call site
  /// that already holds one and wants a single `Support` rather than the row it came from.
  pub fn status(&self, dtype: DType, device: &Device) -> Support {
    self.row(dtype).for_device(device)
  }

  /// The derivation every catalog entry's `descriptor()` calls. Four rules, per dtype and then per device:
  ///
  /// A flatly `Unsupported` dtype reads `Unsupported` on every device (`google/embeddinggemma-300m`'s own F16,
  /// whose residual overflows the format whichever device computes the matmul): narrowing it to one device would
  /// let a caller reach a combination the catalog has always refused. BF16 reads `Unsupported` on the processor
  /// for every entry that has one, because candle has no CPU BF16 matmul and `resolve_dtype` refuses an explicit
  /// BF16 there for every model. A dtype in `accel_only` reads `Unsupported` on the processor alone and keeps its
  /// flat status elsewhere — candle's CPU F16 matmul accumulates in F16 where the Metal path does not. Otherwise a
  /// device whose model-wide status is `Untested` reads `Untested` for every dtype, since nothing ran there for
  /// this model at any dtype (`Qwen/Qwen3-Embedding-8B`'s processor, every entry's CUDA column), one whose status is
  /// `Pending` reads `Pending` for every dtype, since its run has not landed (`Qwen/Qwen3-Reranker-4B`'s processor,
  /// whose F32 run did not fit the machine when the entry was registered), and every other device takes the flat
  /// status, which is how `Qdrant/bm25`'s `NotApplicable` reaches all nine cells. A cell a run decided that these
  /// rules cannot state is entry data instead, a `CellException`, which `with_exceptions` applies after this.
  pub(crate) fn derive(
    backends: BackendSupport,
    dtypes: DtypeSupport,
    accel_only: &[DType],
  ) -> Self {
    let row = |dtype: DType| -> BackendSupport {
      let flat = dtypes.status(dtype);
      let cell = |device_status: Support, refused_here: bool| -> Support {
        if flat == Support::Unsupported || refused_here {
          Support::Unsupported
        } else if matches!(device_status, Support::Untested | Support::Pending) {
          device_status
        } else {
          flat
        }
      };
      let no_cpu_bf16 = dtype == DType::BF16 && backends.cpu != Support::NotApplicable;
      BackendSupport {
        cpu: cell(backends.cpu, no_cpu_bf16 || accel_only.contains(&dtype)),
        metal: cell(backends.metal, false),
        cuda: cell(backends.cuda, false),
      }
    };
    Self {
      f32: row(DType::F32),
      f16: row(DType::F16),
      bf16: row(DType::BF16),
    }
  }
}

/// `DType` as the lowercase name the CLI, the JSON and the docs use; only the three float dtypes are descriptor values.
pub(crate) mod dtype_serde {
  use candle_core::DType;
  use serde::Deserialize;
  use serde::Deserializer;
  use serde::Serializer;

  pub fn serialize<S: Serializer>(dtype: &DType, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(dtype.as_str())
  }

  pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<DType, D::Error> {
    let name = String::deserialize(deserializer)?;
    match name.as_str() {
      "f32" => Ok(DType::F32),
      "f16" => Ok(DType::F16),
      "bf16" => Ok(DType::BF16),
      other => Err(serde::de::Error::custom(format!(
        "unsupported model dtype `{other}`; expected f32, f16 or bf16"
      ))),
    }
  }
}

#[cfg(test)]
mod tests;
