use candle_core::Device;
use serde_json::Value;
use serde_json::json;

use super::*;

fn config() -> Value {
  json!({
    "vocab_size": 16, "hidden_size": 4, "num_hidden_layers": 1, "num_attention_heads": 1,
    "intermediate_size": 8, "type_vocab_size": 1, "max_position_embeddings": 32, "position_embedding_type": "rotary",
    "load_trained_adapters": true, "lora_rank": 1, "lora_alpha": 1, "matryoshka_dimensions": [2,4],
    "lora_adaptations": ["classification","separation","retrieval.passage","text-matching","retrieval.query"],
    "task_instructions": {"retrieval.query":"long query ", "retrieval.passage":"passage ", "separation":"",
      "classification":"", "text-matching":""}
  })
}

#[test]
fn task_indices_follow_checkpoint_order() {
  let model = JinaV3Model::load(
    &config().to_string(),
    VarBuilder::zeros(DType::F32, &Device::Cpu),
  )
  .unwrap();
  assert_eq!(model.tasks()[0].name, "classification");
  assert_eq!(model.tasks()[4].name, "retrieval.query");
  assert_eq!(model.tasks()[4].prefix, "long query ");
  assert_eq!(model.matryoshka_dimensions(), [2, 4]);
}

#[test]
fn malformed_adapter_configs_fail_before_loading_base_weights() {
  for (field, invalid) in [
    ("load_trained_adapters", json!(false)),
    ("lora_rank", json!(0)),
    (
      "lora_adaptations",
      json!([
        "separation",
        "separation",
        "retrieval.query",
        "retrieval.passage",
        "classification"
      ]),
    ),
    ("task_instructions", json!({})),
    ("matryoshka_dimensions", json!([0, 2, 4])),
    ("matryoshka_dimensions", json!([2, 4, 8])),
    ("matryoshka_dimensions", json!([2, 2, 4])),
    ("truncate_dim", json!(2)),
    ("emb_pooler", json!("cls")),
    ("num_attention_heads", json!(0)),
  ] {
    let mut config = config();
    config[field] = invalid;
    let err = JinaV3Model::load(
      &config.to_string(),
      VarBuilder::zeros(DType::F32, &Device::Cpu),
    )
    .err()
    .unwrap();
    assert!(
      matches!(err, CanddingError::UnsupportedArchitecture(_)),
      "{field}: {err}"
    );
  }
}
