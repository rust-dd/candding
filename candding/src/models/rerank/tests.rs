use std::collections::HashMap;

use candle_core::DType;
use candle_core::Device;
use candle_core::Tensor;
use candle_nn::VarBuilder;

use super::*;

/// `RerankHead::RobertaClassificationHead` now builds a real model through this same dispatch, not only through
/// `roberta_classification::RobertaClassificationRerank::load` directly — proof `load_rerank`'s own match arm
/// actually reaches the new head rather than still refusing it, the counterpart of
/// `bert_pooler_builds_a_real_model_through_the_shared_dispatch` below for the head this part adds.
#[test]
fn roberta_classification_head_builds_a_real_model_through_the_shared_dispatch() {
  let mut tensors = HashMap::new();
  for (name, shape) in [
    ("roberta.embeddings.word_embeddings.weight", vec![8, 4]),
    ("roberta.embeddings.position_embeddings.weight", vec![16, 4]),
    (
      "roberta.embeddings.token_type_embeddings.weight",
      vec![1, 4],
    ),
    ("roberta.embeddings.LayerNorm.weight", vec![4]),
    ("roberta.embeddings.LayerNorm.bias", vec![4]),
    ("classifier.dense.weight", vec![4, 4]),
    ("classifier.dense.bias", vec![4]),
    ("classifier.out_proj.weight", vec![1, 4]),
    ("classifier.out_proj.bias", vec![1]),
  ] {
    tensors.insert(
      name.to_string(),
      Tensor::zeros(shape.as_slice(), DType::F32, &Device::Cpu).unwrap(),
    );
  }
  let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
  let config_json = r#"{"vocab_size":8,"hidden_size":4,"num_hidden_layers":0,
    "num_attention_heads":1,"intermediate_size":1,"max_position_embeddings":16,
    "type_vocab_size":1,"layer_norm_eps":1e-12,"pad_token_id":1,
    "position_embedding_type":"absolute"}"#;
  let model = load_rerank(
    RerankHead::RobertaClassificationHead,
    "xlm-roberta",
    config_json,
    vb,
    ScoreActivation::Identity,
    None,
  );
  assert!(model.is_ok(), "{:?}", model.err());
}

/// `RerankHead::BertPooler` now builds a real model through this same dispatch, not only through
/// `bert_pooler::BertPoolerRerank::load` directly — proof the two extra parameters `load_rerank` gained this part
/// (`model_type`, `score_activation`) actually reach the head that reads them, over a tensor map too small to be
/// anything but a load-path smoke test (`bert_pooler::tests` owns the numeric proof).
#[test]
fn bert_pooler_builds_a_real_model_through_the_shared_dispatch() {
  let mut tensors = HashMap::new();
  for (name, shape) in [
    ("bert.embeddings.word_embeddings.weight", vec![8, 4]),
    ("bert.embeddings.position_embeddings.weight", vec![16, 4]),
    ("bert.embeddings.token_type_embeddings.weight", vec![2, 4]),
    ("bert.embeddings.LayerNorm.weight", vec![4]),
    ("bert.embeddings.LayerNorm.bias", vec![4]),
    ("bert.pooler.dense.weight", vec![4, 4]),
    ("bert.pooler.dense.bias", vec![4]),
    ("classifier.weight", vec![1, 4]),
    ("classifier.bias", vec![1]),
  ] {
    tensors.insert(
      name.to_string(),
      Tensor::zeros(shape.as_slice(), DType::F32, &Device::Cpu).unwrap(),
    );
  }
  let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
  let config_json = r#"{"vocab_size":8,"hidden_size":4,"num_hidden_layers":0,
    "num_attention_heads":1,"intermediate_size":1,"max_position_embeddings":16,
    "type_vocab_size":2,"layer_norm_eps":1e-12}"#;
  let model = load_rerank(
    RerankHead::BertPooler,
    "bert",
    config_json,
    vb,
    ScoreActivation::Identity,
    None,
  );
  assert!(model.is_ok(), "{:?}", model.err());
}

/// `RerankHead` derives the same `Serialize`/`Deserialize` shape `MultiVectorHead`/`SparseHead` both do, since a
/// future `RerankDescriptor` needs the identical round trip `MultiVectorDescriptor::head` already proves.
#[test]
fn head_serializes_snake_case() {
  assert_eq!(
    serde_json::to_string(&RerankHead::RobertaClassificationHead).unwrap(),
    "\"roberta_classification_head\""
  );
  assert_eq!(
    serde_json::from_str::<RerankHead>("\"bert_pooler\"").unwrap(),
    RerankHead::BertPooler
  );
}
