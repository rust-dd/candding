use std::collections::HashMap;

use candle_core::Tensor;
use serde_json::json;

use super::*;
use crate::embed::synthetic;
use crate::models::flash_fixture;
use crate::models::xlm_roberta_flash::LORA_CLASS;

const TASKS: [&str; 5] = [
  "classification",
  "separation",
  "retrieval.passage",
  "text-matching",
  "retrieval.query",
];

/// Uses the published parametrization layout with varied task rows, over the existing tiny flash embeddings.
fn checkpoint() -> tempfile::TempDir {
  let config = json!({
    "auto_map": {"AutoModel": LORA_CLASS},
    "vocab_size": 16, "hidden_size": 4, "num_hidden_layers": 0, "num_attention_heads": 1,
    "intermediate_size": 8, "type_vocab_size": 1, "max_position_embeddings": 32, "position_embedding_type": "rotary",
    "pad_token_id": 0, "load_trained_adapters": true, "lora_rank": 1, "lora_alpha": 1,
    "matryoshka_dimensions": [2,4], "lora_adaptations": TASKS,
    "task_instructions": {"retrieval.query":"the cat ", "retrieval.passage":"a ", "separation":"",
      "classification":"", "text-matching":""}
  });
  let mut base = flash_fixture::tensors();
  let mut weights = HashMap::new();
  for suffix in ["weight", "bias"] {
    let name = format!("roberta.emb_ln.{suffix}");
    weights.insert(name.clone(), base.remove(&name).unwrap());
  }
  for (table, size) in [("word_embeddings", 16), ("token_type_embeddings", 1)] {
    let key = format!("roberta.embeddings.{table}");
    let weight = format!("{key}.parametrizations.weight");
    weights.insert(
      format!("{weight}.original"),
      base.remove(&format!("{key}.weight")).unwrap(),
    );
    let left = (0..5 * size)
      .map(|i| (1 + i % size) as f32 * 0.25)
      .collect();
    let right = vec![
      0.3, 0.1, -0.5, 0.7, -0.4, 0.2, 0.3, 0.1, 0.2, 0.8, 0.1, -0.5, 0.1, -0.4, 0.6, -0.2, 0.9,
      0.2, -0.1, -0.4f32,
    ];
    weights.insert(
      format!("{weight}.0.lora_A"),
      Tensor::from_vec(left, (5, size, 1), &Device::Cpu).unwrap(),
    );
    weights.insert(
      format!("{weight}.0.lora_B"),
      Tensor::from_vec(right, (5, 1, 4), &Device::Cpu).unwrap(),
    );
  }
  synthetic::checkpoint(&config.to_string(), "tiny_tokenizer.json", &weights)
}

#[test]
fn a_local_snapshot_routes_the_five_trained_tasks_and_the_retrieval_helpers() {
  let dir = checkpoint();
  let model = TextEmbedding::builder(dir.path().to_str().unwrap())
    .device(Device::Cpu)
    .build()
    .unwrap();
  assert!(model.descriptor().mrl);
  assert_eq!(
    model.descriptor().query_template.as_deref(),
    Some("the cat {text}")
  );
  let texts = ["hello world", "cat"];
  let base = model.embed(&texts, None).unwrap();
  let mut previous = vec![base.clone()];
  for task in TASKS {
    let rows = model.embed_with_task(&texts, task, None, Some(1)).unwrap();
    assert!(previous.iter().all(|other| other != &rows), "task {task}");
    previous.push(rows);
  }
  for (task, helper, helper_count, expected_count) in [
    (
      "retrieval.query",
      model.query_embed(&texts, Some(1)).unwrap(),
      model.query_token_count(&texts).unwrap(),
      [6, 5],
    ),
    (
      "retrieval.passage",
      model.passage_embed(&texts, Some(1)).unwrap(),
      model.passage_token_count(&texts).unwrap(),
      [5, 4],
    ),
  ] {
    assert_eq!(
      model.embed_with_task(&texts, task, None, Some(1)).unwrap(),
      helper
    );
    assert_eq!(
      model.token_count_with_task(&texts, task).unwrap(),
      helper_count
    );
    assert_eq!(helper_count, expected_count, "prefix applied once");
  }
  let full = model
    .embed_with_task(&texts, "classification", None, None)
    .unwrap();
  let reduced = model
    .embed_with_task(&texts, "classification", Some(2), None)
    .unwrap();
  for (row, short) in full.iter().zip(reduced) {
    let norm = (row[0].powi(2) + row[1].powi(2)).sqrt();
    for (got, original) in short.iter().zip(row) {
      assert!((got - original / norm).abs() < 1e-6);
    }
  }
  assert_eq!(
    base,
    model.embed(&texts, None).unwrap(),
    "the previous task cannot leak"
  );
  let empty: [&str; 0] = [];
  assert!(matches!(
    model.query_embed_dim(&empty, 3, None),
    Err(crate::CanddingError::UnsupportedMatryoshkaDimension { .. })
  ));
  assert!(matches!(
    model.embed_with_task(&empty, "invalid", None, None),
    Err(crate::CanddingError::UnsupportedTask { .. })
  ));

  let mut descriptor = model.descriptor().clone();
  descriptor.query_template = Some("b {text}".into());
  let custom = TextEmbedding::builder(dir.path().to_str().unwrap())
    .descriptor(descriptor)
    .device(Device::Cpu)
    .build()
    .unwrap();
  assert_eq!(custom.query_token_count(&texts).unwrap(), [5, 4]);
  assert_eq!(
    custom
      .token_count_with_task(&texts, "retrieval.query")
      .unwrap(),
    [6, 5]
  );
}
