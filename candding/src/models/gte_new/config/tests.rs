use super::*;

/// `Alibaba-NLP/gte-multilingual-base`'s published `config.json`, verbatim (`facts.md` section 2, 1429 bytes).
const MULTILINGUAL: &str = r#"{
  "architectures": [
    "NewModel",
    "NewForTokenClassification"
  ],
  "attention_probs_dropout_prob": 0.0,
  "auto_map": {
    "AutoConfig": "Alibaba-NLP/new-impl--configuration.NewConfig",
    "AutoModelForMaskedLM": "Alibaba-NLP/new-impl--modeling.NewForMaskedLM",
    "AutoModel": "Alibaba-NLP/new-impl--modeling.NewModel",
    "AutoModelForMultipleChoice": "Alibaba-NLP/new-impl--modeling.NewForMultipleChoice",
    "AutoModelForQuestionAnswering": "Alibaba-NLP/new-impl--modeling.NewForQuestionAnswering",
    "AutoModelForSequenceClassification": "Alibaba-NLP/new-impl--modeling.NewForSequenceClassification",
    "AutoModelForTokenClassification": "Alibaba-NLP/new-impl--modeling.NewForTokenClassification"
  },
  "classifier_dropout": 0.0,
  "hidden_act": "gelu",
  "hidden_dropout_prob": 0.1,
  "hidden_size": 768,
  "initializer_range": 0.02,
  "intermediate_size": 3072,
  "layer_norm_eps": 1e-12,
  "layer_norm_type": "layer_norm",
  "max_position_embeddings": 8192,
  "model_type": "new",
  "num_attention_heads": 12,
  "num_hidden_layers": 12,
  "num_labels": 1,
  "pack_qkv": true,
  "pad_token_id": 1,
  "position_embedding_type": "rope",
  "rope_scaling": {
    "factor": 8.0,
    "type": "ntk"
  },
  "rope_theta": 20000,
  "torch_dtype": "float16",
  "transformers_version": "4.39.1",
  "type_vocab_size": 1,
  "unpad_inputs": false,
  "use_memory_efficient_attention": false,
  "vocab_size": 250048
}"#;

/// `Alibaba-NLP/gte-base-en-v1.5`'s published `config.json`, verbatim (`facts.md` section 2, 1348 bytes).
const EN_V1_5: &str = r#"{
  "architectures": [
    "NewModel"
  ],
  "attention_probs_dropout_prob": 0.0,
  "auto_map": {
    "AutoConfig": "Alibaba-NLP/new-impl--configuration.NewConfig",
    "AutoModel": "Alibaba-NLP/new-impl--modeling.NewModel",
    "AutoModelForMaskedLM": "Alibaba-NLP/new-impl--modeling.NewForMaskedLM",
    "AutoModelForMultipleChoice": "Alibaba-NLP/new-impl--modeling.NewForMultipleChoice",
    "AutoModelForQuestionAnswering": "Alibaba-NLP/new-impl--modeling.NewForQuestionAnswering",
    "AutoModelForSequenceClassification": "Alibaba-NLP/new-impl--modeling.NewForSequenceClassification",
    "AutoModelForTokenClassification": "Alibaba-NLP/new-impl--modeling.NewForTokenClassification"
  },
  "hidden_act": "gelu",
  "hidden_dropout_prob": 0.1,
  "hidden_size": 768,
  "initializer_range": 0.02,
  "intermediate_size": 3072,
  "layer_norm_eps": 1e-12,
  "layer_norm_type": "layer_norm",
  "max_position_embeddings": 8192,
  "model_type": "new",
  "num_attention_heads": 12,
  "num_hidden_layers": 12,
  "pack_qkv": true,
  "pad_token_id": 0,
  "position_embedding_type": "rope",
  "rope_scaling": {
    "factor": 2.0,
    "type": "ntk"
  },
  "rope_theta": 500000,
  "torch_dtype": "float32",
  "transformers_version": "4.39.1",
  "type_vocab_size": 0,
  "unpad_inputs": false,
  "use_memory_efficient_attention": false,
  "vocab_size": 30528
}"#;

/// The exact block to strip for `an_absent_rope_scaling_leaves_the_table_unscaled`; kept as its own constant so
/// the `contains` sanity check below fails loudly if `EN_V1_5`'s formatting ever drifts from this string.
const EN_V1_5_ROPE_SCALING: &str = r#"  "rope_scaling": {
    "factor": 2.0,
    "type": "ntk"
  },
"#;

fn multilingual() -> GteNewConfig {
  serde_json::from_str(MULTILINGUAL).unwrap()
}

fn en_v1_5() -> GteNewConfig {
  serde_json::from_str(EN_V1_5).unwrap()
}

/// Every field this struct names, read from both published bodies; every value is shared except `rope_theta`,
/// `rope_scaling.factor`, `type_vocab_size` and `vocab_size` — the four keys facts.md section 2 marks as
/// differing between the two checkpoints.
#[test]
fn reads_both_published_configs() {
  let m = multilingual();
  let e = en_v1_5();
  for config in [&m, &e] {
    assert_eq!(config.hidden_size, 768);
    assert_eq!(config.num_hidden_layers, 12);
    assert_eq!(config.num_attention_heads, 12);
    assert_eq!(config.intermediate_size, 3072);
    assert_eq!(config.hidden_act, "gelu");
    assert_eq!(config.layer_norm_type, "layer_norm");
    assert_eq!(config.layer_norm_eps, 1e-12);
    assert_eq!(config.position_embedding_type, "rope");
    assert_eq!(config.max_position_embeddings, 8192);
    assert!(config.pack_qkv);
    assert!(!config.unpad_inputs);
    assert!(!config.use_memory_efficient_attention);
    assert_eq!(config.head_dim(), 64);
    assert_eq!(config.rope_scaling.as_ref().unwrap().r#type, "ntk");
    config.ensure_supported().unwrap();
  }
  assert_eq!(m.rope_theta, 20_000.0);
  assert_eq!(m.rope_scaling.as_ref().unwrap().factor, 8.0);
  assert_eq!(m.type_vocab_size, 1);
  assert_eq!(m.vocab_size, 250_048);
  assert_eq!(e.rope_theta, 500_000.0);
  assert_eq!(e.rope_scaling.as_ref().unwrap().factor, 2.0);
  assert_eq!(e.type_vocab_size, 0);
  assert_eq!(e.vocab_size, 30_528);
}

/// The reference rescales at construction, not past a trained length: `inv_freq[i] = (theta * factor)^(-2i/dim)`
/// times the uniform constant `factor^(-2/dim)`. These are the two checkpoints' own numbers.
#[test]
fn the_rope_arithmetic_matches_the_reference() {
  let m: GteNewConfig = serde_json::from_str(MULTILINGUAL).unwrap();
  assert_eq!(m.rope_theta_effective(), 160_000.0);
  assert!(
    (m.rope_frequency_scale() - 0.937_084).abs() < 1e-6,
    "{}",
    m.rope_frequency_scale()
  );
  let e: GteNewConfig = serde_json::from_str(EN_V1_5).unwrap();
  assert_eq!(e.rope_theta_effective(), 1_000_000.0);
  assert!(
    (e.rope_frequency_scale() - 0.978_572).abs() < 1e-6,
    "{}",
    e.rope_frequency_scale()
  );
}

/// A config with no `rope_scaling` is the unscaled case: the effective theta is the declared one and the scale is 1.
#[test]
fn an_absent_rope_scaling_leaves_the_table_unscaled() {
  assert!(
    EN_V1_5.contains(EN_V1_5_ROPE_SCALING),
    "{EN_V1_5_ROPE_SCALING}"
  );
  let without_scaling = EN_V1_5.replace(EN_V1_5_ROPE_SCALING, "");
  let config: GteNewConfig = serde_json::from_str(&without_scaling).unwrap();
  assert!(config.rope_scaling.is_none());
  assert_eq!(config.rope_theta_effective(), 500_000.0);
  assert_eq!(config.rope_frequency_scale(), 1.0);
}

/// `type_vocab_size` 0 means no table exists, not a table of size zero; 1 means a real one-row table.
#[test]
fn only_a_positive_type_vocab_size_declares_a_table() {
  assert!(
    serde_json::from_str::<GteNewConfig>(MULTILINGUAL)
      .unwrap()
      .has_token_types()
  );
  assert!(
    !serde_json::from_str::<GteNewConfig>(EN_V1_5)
      .unwrap()
      .has_token_types()
  );
}

/// Each refusal names the field and the value; the reasons are the port's own choices, cited in
/// `GteNewConfig::ensure_supported`'s doc comment.
#[test]
fn each_refusal_names_the_field_and_the_value() {
  let cases = [
    (
      "\"hidden_act\": \"gelu\"",
      "\"hidden_act\": \"silu\"",
      "hidden_act silu",
    ),
    (
      "\"layer_norm_type\": \"layer_norm\"",
      "\"layer_norm_type\": \"rms_norm\"",
      "layer_norm_type rms_norm",
    ),
    (
      "\"position_embedding_type\": \"rope\"",
      "\"position_embedding_type\": \"absolute\"",
      "position_embedding_type absolute",
    ),
    (
      "\"pack_qkv\": true",
      "\"pack_qkv\": false",
      "pack_qkv false",
    ),
    (
      "\"unpad_inputs\": false",
      "\"unpad_inputs\": true",
      "unpad_inputs true",
    ),
    (
      "\"use_memory_efficient_attention\": false",
      "\"use_memory_efficient_attention\": true",
      "use_memory_efficient_attention true",
    ),
    (
      "\"type\": \"ntk\"",
      "\"type\": \"dynamic\"",
      "rope_scaling.type dynamic",
    ),
    (
      "\"type_vocab_size\": 1",
      "\"type_vocab_size\": 2",
      "type_vocab_size 2",
    ),
  ];
  for (from, to, needle) in cases {
    assert!(MULTILINGUAL.contains(from), "{from}");
    let config: GteNewConfig = serde_json::from_str(&MULTILINGUAL.replace(from, to)).unwrap();
    let err = config.ensure_supported().unwrap_err().to_string();
    assert!(err.contains(needle), "{needle}: {err}");
  }
}
