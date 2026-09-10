//! Built-in model descriptors.

mod bert;
mod entry;
mod qwen3;

use candle_core::DType;
use entry::Entry;
use serde::Deserialize;
use serde::Serialize;

use crate::pooling::Pooling;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Family {
  Bert,
  Qwen3,
}

impl Family {
  /// Maps `config.json` `model_type` values to a family.
  pub fn from_model_type(model_type: &str) -> Option<Family> {
    match model_type {
      "bert" => Some(Family::Bert),
      "qwen3" => Some(Family::Qwen3),
      _ => None,
    }
  }
}

/// Whether a model's output has been checked on a backend or in a dtype with the golden or parity suites.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Support {
  Verified,
  Pending,
  Untested,
  /// Checked and found not to work: the run missed the tolerance or the combination cannot execute.
  Unsupported,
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

  /// F32 verified and the half dtypes not yet run: every BERT entry.
  pub const fn f32_only() -> Self {
    Self {
      f32: Support::Verified,
      f16: Support::Untested,
      bf16: Support::Untested,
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
mod dtype_serde {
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

/// Everything the library needs to know about a model beyond its weights.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelDescriptor {
  pub id: String,
  pub family: Family,
  pub dim: usize,
  pub default_max_length: usize,
  pub pooling: Pooling,
  pub normalize: bool,
  pub query_template: Option<String>,
  pub passage_template: Option<String>,
  pub default_instruction: Option<String>,
  pub dense_dirs: Vec<String>,
  pub mrl: bool,
  pub license: String,
  pub size_gb: f32,
  pub gated: bool,
  pub phase: u8,
  pub backends: BackendSupport,
  /// The dtype the builder loads when the caller sets none; BF16 on CPU falls back to F32.
  #[serde(with = "dtype_serde")]
  pub default_dtype: DType,
  pub dtypes: DtypeSupport,
}

/// Case-insensitive lookup by repository id.
pub fn lookup(id: &str) -> Option<ModelDescriptor> {
  entries()
    .find(|entry| entry.id.eq_ignore_ascii_case(id))
    .map(Entry::descriptor)
}

pub fn all() -> Vec<ModelDescriptor> {
  entries().map(Entry::descriptor).collect()
}

pub fn by_phase(phase: u8) -> Vec<ModelDescriptor> {
  entries()
    .filter(|entry| entry.phase == phase)
    .map(Entry::descriptor)
    .collect()
}

fn entries() -> impl Iterator<Item = &'static Entry> {
  bert::ENTRIES.iter().chain(qwen3::ENTRIES.iter())
}

#[cfg(test)]
mod tests {
  use std::collections::HashSet;

  use super::*;

  #[test]
  fn ids_are_unique_and_lowercase_lookup_works() {
    let ids: HashSet<String> = all()
      .into_iter()
      .map(|d| d.id.to_ascii_lowercase())
      .collect();
    assert_eq!(ids.len(), all().len());
    assert_eq!(lookup("baai/bge-small-en-v1.5").unwrap().dim, 384);
    assert!(lookup("nope/nothing").is_none());
  }

  #[test]
  fn phase_zero_has_thirteen_bert_models() {
    let phase0 = by_phase(0);
    assert_eq!(phase0.len(), 13);
    assert!(phase0.iter().all(|d| d.family == Family::Bert));
    assert!(
      phase0
        .iter()
        .all(|d| d.dim > 0 && d.default_max_length <= 512 && d.normalize)
    );
  }

  #[test]
  fn descriptor_round_trips_through_json() {
    let descriptor = lookup("BAAI/bge-small-en-v1.5").unwrap();
    let json = serde_json::to_string(&descriptor).unwrap();
    assert!(json.contains("\"pooling\":\"cls\""));
    assert!(json.contains("\"family\":\"bert\""));
    let back: ModelDescriptor = serde_json::from_str(&json).unwrap();
    assert_eq!(back, descriptor);
  }

  #[test]
  fn family_from_model_type() {
    assert_eq!(Family::from_model_type("bert"), Some(Family::Bert));
    assert_eq!(Family::from_model_type("qwen3"), Some(Family::Qwen3));
    assert_eq!(Family::from_model_type("gemma3_text"), None);
  }

  #[test]
  fn phase_zero_is_verified_on_cpu() {
    assert!(
      by_phase(0)
        .iter()
        .all(|d| d.backends.cpu == Support::Verified)
    );
  }

  #[test]
  fn cpu_status_is_never_unsupported() {
    assert!(all().iter().all(|d| d.backends.cpu != Support::Unsupported));
  }

  #[test]
  fn phase_one_has_the_three_qwen3_embedding_models() {
    let phase1 = by_phase(1);
    assert_eq!(
      phase1.iter().map(|d| d.dim).collect::<Vec<_>>(),
      vec![1024, 2560, 4096]
    );
    for d in &phase1 {
      assert_eq!(d.family, Family::Qwen3, "{}", d.id);
      assert_eq!(d.pooling, Pooling::LastToken, "{}", d.id);
      assert!(
        d.mrl && d.normalize && d.passage_template.is_none(),
        "{}",
        d.id
      );
      assert_eq!(
        d.query_template.as_deref(),
        Some("Instruct: {instruction}\nQuery:{text}"),
        "{}",
        d.id
      );
      assert!(d.default_instruction.is_some(), "{}", d.id);
      assert_eq!(d.default_max_length, 8192, "{}", d.id);
      assert!(d.dense_dirs.is_empty() && !d.gated, "{}", d.id);
    }
    assert_eq!(
      lookup("Qwen/Qwen3-Embedding-0.6B").unwrap().default_dtype,
      DType::F32
    );
    assert_eq!(
      lookup("Qwen/Qwen3-Embedding-4B").unwrap().default_dtype,
      DType::BF16
    );
    assert_eq!(
      lookup("Qwen/Qwen3-Embedding-8B").unwrap().dtypes.f32,
      Support::Untested
    );
  }

  #[test]
  fn phase_zero_is_verified_on_metal_and_untested_on_cuda() {
    for descriptor in by_phase(0) {
      assert_eq!(
        descriptor.backends.metal,
        Support::Verified,
        "{}",
        descriptor.id
      );
      assert_eq!(
        descriptor.backends.cuda,
        Support::Untested,
        "{}",
        descriptor.id
      );
    }
  }

  #[test]
  fn backends_serialize_snake_case() {
    let json = serde_json::to_string(&lookup("BAAI/bge-small-en-v1.5").unwrap()).unwrap();
    assert!(json.contains(
      "\"backends\":{\"cpu\":\"verified\",\"metal\":\"verified\",\"cuda\":\"untested\"}"
    ));
  }

  #[test]
  fn default_dtype_is_never_unsupported() {
    for descriptor in all() {
      assert_ne!(
        descriptor.dtypes.status(descriptor.default_dtype),
        Support::Unsupported,
        "{}",
        descriptor.id
      );
    }
  }

  #[test]
  fn dtype_fields_serialize_by_name() {
    let json = serde_json::to_string(&lookup("BAAI/bge-small-en-v1.5").unwrap()).unwrap();
    assert!(json.contains("\"default_dtype\":\"f32\""), "{json}");
    assert!(
      json.contains("\"dtypes\":{\"f32\":\"verified\",\"f16\":\"untested\",\"bf16\":\"untested\"}"),
      "{json}"
    );
    assert_eq!(
      serde_json::to_string(&Support::Unsupported).unwrap(),
      "\"unsupported\""
    );
  }

  #[test]
  fn unknown_dtype_name_is_rejected() {
    let json = serde_json::to_string(&lookup("BAAI/bge-small-en-v1.5").unwrap())
      .unwrap()
      .replace("\"default_dtype\":\"f32\"", "\"default_dtype\":\"u8\"");
    assert!(serde_json::from_str::<ModelDescriptor>(&json).is_err());
  }

  #[test]
  fn dense_dirs_follow_the_sentence_transformers_layout() {
    for descriptor in all() {
      for dir in &descriptor.dense_dirs {
        let number = dir.strip_suffix("_Dense").unwrap_or("");
        assert!(
          !number.is_empty() && number.chars().all(|c| c.is_ascii_digit()),
          "{}: {dir}",
          descriptor.id
        );
      }
    }
  }
}
