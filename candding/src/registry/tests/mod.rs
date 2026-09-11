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
  assert_eq!(Family::from_model_type("gemma3_text"), Some(Family::Gemma3));
  assert_eq!(Family::from_model_type("mpnet"), Some(Family::Mpnet));
  assert_eq!(
    Family::from_model_type("xlm-roberta"),
    Some(Family::XlmRoberta)
  );
}

/// `#[serde(rename_all = "snake_case")]` turns the variant into the string `models.json`, the family page's file
/// name, its frontmatter and `ModelTableClient`'s link all share.
#[test]
fn the_mpnet_family_serializes_as_its_page_name() {
  assert_eq!(serde_json::to_string(&Family::Mpnet).unwrap(), "\"mpnet\"");
  assert_eq!(
    serde_json::from_str::<Family>("\"mpnet\"").unwrap(),
    Family::Mpnet
  );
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

/// The two Phase 2b entries land `Pending` and are flipped by the commit whose golden and parity runs prove them.
/// Both ids are listed from the first commit even though they arrive in different ones, because the allowlist is a
/// statement about the milestone rather than about one entry; an id that is already `Verified` passes either way.
/// The milestone's last commit deletes this list and restores the unconditional assertion.
const PENDING_ALLOWED: &[&str] = &[
  "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
  "sentence-transformers/all-mpnet-base-v2",
];

/// No catalog entry may be `Pending` outside the milestone in flight.
#[test]
fn no_status_is_pending_after_phase_two_landed() {
  for d in all() {
    if PENDING_ALLOWED.contains(&d.id.as_str()) {
      continue;
    }
    assert_ne!(d.backends.cpu, Support::Pending, "{}", d.id);
    assert_ne!(d.backends.metal, Support::Pending, "{}", d.id);
    assert_ne!(d.backends.cuda, Support::Pending, "{}", d.id);
    for status in [d.dtypes.f32, d.dtypes.f16, d.dtypes.bf16] {
      assert_ne!(status, Support::Pending, "{}", d.id);
    }
  }
}

/// Only bge-m3 publishes a pickle; every other entry, and any id outside the registry, is safetensors.
#[test]
fn only_the_pickle_entry_reports_pickle() {
  for d in all() {
    let expected = if d.id == "BAAI/bge-m3" {
      WeightsFormat::Pickle
    } else {
      WeightsFormat::Safetensors
    };
    assert_eq!(weights_format(&d.id), expected, "{}", d.id);
  }
  assert_eq!(weights_format("nope/nothing"), WeightsFormat::Safetensors);
}

mod entries;
