use std::collections::HashMap;

use candle_core::DType;
use candle_core::Device;
use candle_core::Tensor;
use candle_nn::VarBuilder;

use super::*;

/// `RerankHead::RobertaClassificationHead` is the one variant this part of Phase 5a still leaves unbuilt — the
/// forcing function `models::multi_vector::tests::every_head_variant_refuses_with_its_own_name` gave every
/// variant before `MultiVectorHead::M3Colbert`'s own first head landed, narrowed here to the one arm still
/// reachable: when a real head replaces it, this test's own match on `Err(..)` starts failing to compile against
/// the `Ok(_)` it returns instead.
#[test]
fn roberta_classification_head_is_still_unimplemented() {
  let vb = VarBuilder::from_tensors(HashMap::new(), DType::F32, &Device::Cpu);
  match load_rerank(
    RerankHead::RobertaClassificationHead,
    "xlm-roberta",
    "{}",
    vb,
    ScoreActivation::Identity,
    None,
  ) {
    Err(CanddingError::RerankHeadUnimplemented(got)) => {
      assert_eq!(got, "roberta_classification_head")
    }
    Ok(_) => panic!("RobertaClassificationHead must still be refused, not built"),
    Err(other) => panic!("unexpected error: {other}"),
  }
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
