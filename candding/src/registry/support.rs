//! Verification status types shared by the dense and sparse catalogs: whether a model's output has been checked
//! on a backend or in a dtype, and the serde shape a `DType` field uses. Split out of `registry/mod.rs` once that
//! file crossed the house 300-line cap; nothing here changed, only moved.

use candle_core::DType;
use serde::Deserialize;
use serde::Serialize;

/// Whether a model's output has been checked on a backend or in a dtype with the golden or parity suites.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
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
}

/// Per-dtype verification status; the golden suite runs each Phase 1 model in every dtype candle can load.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DtypeSupport {
  pub f32: Support,
  pub f16: Support,
  pub bf16: Support,
}

impl DtypeSupport {
  pub const fn untested() -> Self {
    Self {
      f32: Support::Untested,
      f16: Support::Untested,
      bf16: Support::Untested,
    }
  }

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
