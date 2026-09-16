use std::collections::HashSet;

use super::*;

/// Ids allowed to report `Support::Pending` on a sparse entry. The dense registry's own rule
/// (`no_status_is_pending_after_phase_two_landed`) never allows `Pending` to reach a commit; a sparse entry's
/// metadata can land before the golden run that proves it, so this names the ids that rule does not cover.
// Task 7 is the first commit that reads this list.
#[allow(dead_code)]
const PENDING_ALLOWED: &[&str] = &["prithivida/Splade_PP_en_v1", "BAAI/bge-m3"];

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
  assert_eq!(Family::from_model_type("jina_bert"), Some(Family::JinaBert));
  assert_eq!(Family::from_model_type("mpnet"), Some(Family::Mpnet));
  assert_eq!(
    Family::from_model_type("modernbert"),
    Some(Family::ModernBert)
  );
  assert_eq!(
    Family::from_model_type("nomic_bert"),
    Some(Family::NomicBert)
  );
  assert_eq!(
    Family::from_model_type("xlm-roberta"),
    Some(Family::XlmRoberta)
  );
  assert_eq!(Family::from_model_type("new"), Some(Family::GteNew));
}

/// The argument is the architecture key `loader::read_architecture` resolved, not the checkpoint's `model_type`.
/// All six jina repositories say `bert`, and a resolution that let them reach `Family::Bert` would register them
/// in the catalog as BERT models: the load would fail on a missing position table, and the model table,
/// `models.json` and the family page would be wrong with every test green.
#[test]
fn the_jina_bert_key_does_not_reach_the_bert_family() {
  assert_ne!(Family::from_model_type("jina_bert"), Some(Family::Bert));
  assert_eq!(Family::from_model_type("bert"), Some(Family::Bert));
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

/// `#[serde(rename_all = "snake_case")]` turns the variant into the string `models.json`, the family page's file
/// name, its frontmatter and `ModelTableClient`'s link all share.
#[test]
fn the_jina_bert_family_serializes_as_its_page_name() {
  assert_eq!(
    serde_json::to_string(&Family::JinaBert).unwrap(),
    "\"jina_bert\""
  );
  assert_eq!(
    serde_json::from_str::<Family>("\"jina_bert\"").unwrap(),
    Family::JinaBert
  );
}

/// The three NomicBERT repositories declare `"model_type": "nomic_bert"`, a string nothing else in the catalog
/// carries, so the key reaches the family with no discriminator.
#[test]
fn the_nomic_bert_key_reaches_its_own_family() {
  assert_eq!(
    Family::from_model_type("nomic_bert"),
    Some(Family::NomicBert)
  );
  assert_ne!(Family::from_model_type("nomic_bert"), Some(Family::Bert));
}

/// The serde name is the page file name, the frontmatter `family` and the table link.
#[test]
fn the_nomic_bert_family_serializes_as_its_page_name() {
  assert_eq!(
    serde_json::to_string(&Family::NomicBert).unwrap(),
    "\"nomic_bert\""
  );
}

/// `Alibaba-NLP/gte-modernbert-base` declares `"model_type": "modernbert"`, a string nothing else in the catalog
/// carries, so the key reaches the family with no discriminator.
#[test]
fn the_modernbert_key_reaches_its_own_family() {
  assert_eq!(
    Family::from_model_type("modernbert"),
    Some(Family::ModernBert)
  );
  assert_ne!(Family::from_model_type("modernbert"), Some(Family::Bert));
}

/// The serde name is the page file name, the frontmatter `family` and the table link.
#[test]
fn the_modernbert_family_serializes_as_its_page_name() {
  assert_eq!(
    serde_json::to_string(&Family::ModernBert).unwrap(),
    "\"modernbert\""
  );
}

/// Both GTE `new` checkpoints declare `"model_type": "new"` — the bare English word, from `NewConfig.model_type`
/// in the shared `Alibaba-NLP/new-impl` code. Nothing else in the catalog carries it, so the key reaches the family
/// with no discriminator; the name the enum and the page use is the roadmap's, not the config's.
#[test]
fn the_gte_new_key_reaches_its_own_family() {
  assert_eq!(Family::from_model_type("new"), Some(Family::GteNew));
  assert_ne!(Family::from_model_type("new"), Some(Family::Bert));
}

/// The serde name is the page file name, the frontmatter `family` and the table link.
#[test]
fn the_gte_new_family_serializes_as_its_page_name() {
  assert_eq!(
    serde_json::to_string(&Family::GteNew).unwrap(),
    "\"gte_new\""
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

/// No catalog entry may be `Pending`: every entry starts there and the commit whose golden and parity runs prove
/// it flips every status in that same commit, so an entry whose flip was forgotten fails here by name rather than
/// leaving the catalog, `models.json` and the family page disagreeing with a passing suite.
#[test]
fn no_status_is_pending_after_phase_two_landed() {
  for d in all() {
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
mod gte_new;
mod jina_bert;
mod modernbert;
mod nomic_bert;
mod sparse;
