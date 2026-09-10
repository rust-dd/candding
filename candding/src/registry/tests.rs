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
  assert_eq!(
    Family::from_model_type("xlm-roberta"),
    Some(Family::XlmRoberta)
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

#[test]
fn phase_one_has_the_three_qwen3_embedding_models() {
  let phase1: Vec<_> = by_phase(1)
    .into_iter()
    .filter(|d| d.family == Family::Qwen3)
    .collect();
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
fn phase_one_has_embeddinggemma() {
  let d = lookup("google/embeddinggemma-300m").expect("registered");
  assert_eq!(d.family, Family::Gemma3);
  assert_eq!((d.dim, d.default_max_length), (768, 2048));
  assert_eq!(d.pooling, Pooling::Mean);
  assert_eq!(
    d.dense_dirs,
    vec!["2_Dense".to_string(), "3_Dense".to_string()]
  );
  assert!(d.mrl && d.normalize && d.gated);
  assert_eq!(
    d.query_template.as_deref(),
    Some("task: {instruction} | query: {text}")
  );
  assert_eq!(d.default_instruction.as_deref(), Some("search result"));
  assert_eq!(
    d.passage_template.as_deref(),
    Some("title: none | text: {text}")
  );
  assert_eq!(d.default_dtype, DType::F32);
  assert_eq!(
    d.dtypes.f16,
    Support::Unsupported,
    "f16 overflows this model's residual stream"
  );
  assert_eq!(
    (d.dtypes.f32, d.dtypes.bf16),
    (Support::Verified, Support::Verified)
  );
  assert_eq!(by_phase(1).len(), 4);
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
  assert!(
    json
      .contains("\"backends\":{\"cpu\":\"verified\",\"metal\":\"verified\",\"cuda\":\"untested\"}")
  );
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
    json.contains("\"dtypes\":{\"f32\":\"verified\",\"f16\":\"verified\",\"bf16\":\"verified\"}"),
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

/// `intfloat/multilingual-e5-small` is a BERT checkpoint carrying the XLM-R tokenizer, so it holds `Family::Bert`
/// while its three siblings hold `Family::XlmRoberta`; the family comes from `config.json`'s `model_type`, never
/// from the repository name. The count becomes four when bge-m3 lands.
#[test]
fn phase_two_has_the_multilingual_e5_models() {
  let phase2 = by_phase(2);
  assert_eq!(
    phase2.iter().map(|d| d.id.as_str()).collect::<Vec<_>>(),
    vec![
      "intfloat/multilingual-e5-small",
      "intfloat/multilingual-e5-base",
      "intfloat/multilingual-e5-large",
      "BAAI/bge-m3",
    ]
  );
  assert_eq!(
    lookup("intfloat/multilingual-e5-small").unwrap().family,
    Family::Bert
  );
  let e5: Vec<_> = phase2
    .iter()
    .filter(|d| d.id.starts_with("intfloat/"))
    .collect();
  assert_eq!(e5.len(), 3);
  for d in &e5 {
    assert_eq!(d.pooling, Pooling::Mean, "{}", d.id);
    assert_eq!(d.default_max_length, 512, "{}", d.id);
    assert_eq!(
      d.query_template.as_deref(),
      Some("query: {text}"),
      "{}",
      d.id
    );
    assert_eq!(
      d.passage_template.as_deref(),
      Some("passage: {text}"),
      "{}",
      d.id
    );
    assert_eq!(d.default_dtype, DType::F32, "{}", d.id);
    assert_eq!(d.backends.cuda, Support::Untested, "{}", d.id);
    assert!(
      d.default_instruction.is_none() && !d.mrl && !d.gated,
      "{}",
      d.id
    );
    assert!(d.dense_dirs.is_empty() && d.normalize, "{}", d.id);
  }
  let xlm: Vec<_> = phase2
    .iter()
    .filter(|d| d.family == Family::XlmRoberta)
    .collect();
  assert_eq!(
    xlm.iter().map(|d| d.dim).collect::<Vec<_>>(),
    vec![768, 1024, 1024]
  );
}

/// The catalog's only CLS-pooled XLM-RoBERTa, the only entry whose `size_gb` comes from a pickle byte count, and
/// the only one that keeps a five-figure default length.
#[test]
fn phase_two_has_bge_m3() {
  let d = lookup("BAAI/bge-m3").expect("registered");
  assert_eq!(d.family, Family::XlmRoberta);
  assert_eq!((d.dim, d.default_max_length), (1024, 8192));
  assert_eq!(d.pooling, Pooling::Cls);
  assert!(d.query_template.is_none() && d.passage_template.is_none());
  assert!(d.default_instruction.is_none() && !d.mrl && !d.gated);
  assert!(d.dense_dirs.is_empty() && d.normalize);
  assert_eq!(d.default_dtype, DType::F32);
  assert_eq!(weights_format("BAAI/bge-m3"), WeightsFormat::Pickle);
  assert_eq!(by_phase(2).len(), 4);
}

/// `Pending` is allowed only inside the phase that is in flight; Phase 2a's last commit restores the global form.
#[test]
fn landed_phases_have_no_pending_status() {
  for d in all().into_iter().filter(|d| d.phase < 2) {
    assert_ne!(d.backends.cpu, Support::Pending, "{}", d.id);
    assert_ne!(d.backends.metal, Support::Pending, "{}", d.id);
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
