//! Built-in model descriptors.

mod bert;
mod entry;

use entry::Entry;
use serde::Deserialize;
use serde::Serialize;

use crate::pooling::Pooling;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Family {
  Bert,
}

impl Family {
  /// Maps `config.json` `model_type` values to a family.
  pub fn from_model_type(model_type: &str) -> Option<Family> {
    match model_type {
      "bert" => Some(Family::Bert),
      _ => None,
    }
  }
}

/// Whether a model's output has been checked on a backend with the golden or parity suites.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Support {
  Verified,
  Pending,
  Untested,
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
  bert::ENTRIES.iter()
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
    assert_eq!(Family::from_model_type("qwen3"), None);
  }

  #[test]
  fn every_entry_is_verified_on_cpu() {
    assert!(all().iter().all(|d| d.backends.cpu == Support::Verified));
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
}
