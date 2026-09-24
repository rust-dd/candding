//! `load_rerank`'s own tests: each field of `RerankConventions` must reach the head that reads it through this
//! dispatch, not only through the head's own `load` (`.superpowers/sdd/phase-5a-review.md`, I1). The two
//! activation tests use a zero-layer encoder whose head weights are all zero, so the score is the final bias
//! exactly, or its sigmoid; the slope test needs a real attention layer, because ALiBi only acts inside one.

use std::collections::HashMap;

use candle_core::DType;
use candle_core::Device;
use candle_core::Tensor;
use candle_nn::VarBuilder;
use candle_nn::VarMap;

use super::*;
use crate::models::jina_bert::AlibiSlopeVariant;

/// The final bias both activation tests load: its sigmoid, `0.880797`, is far from the raw `2.0` a head handed
/// `Identity` would return.
const BIAS: f32 = 2.0;
const SIGMOID_OF_BIAS: f32 = 0.880_797_1;

fn zeros(shape: &[usize]) -> Tensor {
  Tensor::zeros(shape, DType::F32, &Device::Cpu).unwrap()
}

/// A zero-layer encoder's embeddings under `prefix`, every tensor zero except the LayerNorm weight.
fn embeddings(prefix: &str, type_vocab_size: usize) -> HashMap<String, Tensor> {
  let mut tensors = HashMap::new();
  for (name, shape) in [
    ("embeddings.word_embeddings.weight", vec![8, 4]),
    ("embeddings.position_embeddings.weight", vec![16, 4]),
    (
      "embeddings.token_type_embeddings.weight",
      vec![type_vocab_size, 4],
    ),
    ("embeddings.LayerNorm.bias", vec![4]),
  ] {
    tensors.insert(format!("{prefix}.{name}"), zeros(&shape));
  }
  tensors.insert(
    format!("{prefix}.embeddings.LayerNorm.weight"),
    Tensor::ones(4, DType::F32, &Device::Cpu).unwrap(),
  );
  tensors
}

fn bias() -> Tensor {
  Tensor::new(&[BIAS], &Device::Cpu).unwrap()
}

/// Two `[CLS] q [SEP] d [SEP]`-shaped rows, the second one padded.
fn score(model: &dyn RerankModel) -> Vec<f32> {
  let input_ids = Tensor::new(&[[1u32, 2, 3, 4], [1u32, 5, 3, 0]], &Device::Cpu).unwrap();
  let attention_mask = Tensor::new(&[[1u32, 1, 1, 1], [1u32, 1, 1, 0]], &Device::Cpu).unwrap();
  let token_type_ids = input_ids.zeros_like().unwrap();
  let lengths = vec![4, 3];
  let input = EncoderInput {
    input_ids: &input_ids,
    attention_mask: &attention_mask,
    token_type_ids: &token_type_ids,
    lengths: &lengths,
  };
  model
    .forward(&input)
    .unwrap()
    .iter()
    .map(RerankScore::value)
    .collect()
}

fn conventions(head: RerankHead, score_activation: ScoreActivation) -> RerankConventions {
  RerankConventions {
    head,
    score_activation,
    alibi_variant: None,
  }
}

/// `load_rerank` hands `score_activation` to the `BertPooler` head: with the pooler and the classifier weight at
/// zero, every row scores `sigmoid(classifier.bias)`, not the bias itself.
#[test]
fn the_bert_pooler_head_applies_the_activation_load_rerank_hands_it() {
  let mut tensors = embeddings("bert", 2);
  tensors.insert("bert.pooler.dense.weight".to_string(), zeros(&[4, 4]));
  tensors.insert("bert.pooler.dense.bias".to_string(), zeros(&[4]));
  tensors.insert("classifier.weight".to_string(), zeros(&[1, 4]));
  tensors.insert("classifier.bias".to_string(), bias());
  let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
  let config_json = r#"{"vocab_size":8,"hidden_size":4,"num_hidden_layers":0,
    "num_attention_heads":1,"intermediate_size":1,"max_position_embeddings":16,
    "type_vocab_size":2,"layer_norm_eps":1e-12}"#;
  let model = load_rerank(
    "bert",
    config_json,
    vb,
    conventions(RerankHead::BertPooler, ScoreActivation::Sigmoid),
  )
  .unwrap();
  for score in score(model.as_ref()) {
    assert!((score - SIGMOID_OF_BIAS).abs() < 1e-6, "{score}");
  }
}

/// The same for the `RobertaClassificationHead` arm: with `classifier.dense` and `classifier.out_proj`'s weight at
/// zero, every row scores `sigmoid(out_proj.bias)`.
#[test]
fn the_roberta_classification_head_applies_the_activation_load_rerank_hands_it() {
  let mut tensors = embeddings("roberta", 1);
  tensors.insert("classifier.dense.weight".to_string(), zeros(&[4, 4]));
  tensors.insert("classifier.dense.bias".to_string(), zeros(&[4]));
  tensors.insert("classifier.out_proj.weight".to_string(), zeros(&[1, 4]));
  tensors.insert("classifier.out_proj.bias".to_string(), bias());
  let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
  let config_json = r#"{"vocab_size":8,"hidden_size":4,"num_hidden_layers":0,
    "num_attention_heads":1,"intermediate_size":1,"max_position_embeddings":16,
    "type_vocab_size":1,"layer_norm_eps":1e-12,"pad_token_id":1,
    "position_embedding_type":"absolute"}"#;
  let model = load_rerank(
    "xlm-roberta",
    config_json,
    vb,
    conventions(
      RerankHead::RobertaClassificationHead,
      ScoreActivation::Sigmoid,
    ),
  )
  .unwrap();
  for score in score(model.as_ref()) {
    assert!((score - SIGMOID_OF_BIAS).abs() < 1e-6, "{score}");
  }
}

/// Twelve heads, like `jinaai/jina-reranker-v1-tiny-en`: not a power of two, so heads 8 to 11 take the
/// interpolated tail the two `AlibiSlopeVariant`s disagree on.
const TWELVE_HEADS: &str = r#"{"vocab_size":32,"hidden_size":24,"num_hidden_layers":1,
  "num_attention_heads":12,"intermediate_size":16,"max_position_embeddings":64,"type_vocab_size":2,
  "layer_norm_eps":1e-12,"position_embedding_type":"alibi","feed_forward_type":"geglu"}"#;

/// Rewrites every tensor the map holds from its own name, so the scores below depend on no random
/// initialisation: `VarMap` randomizes `linear` and `embedding` weights and zeroes what `VarBuilder::get` reads,
/// the pooler and the classifier among them, which would otherwise score every row as zero.
fn fill_from_names(varmap: &VarMap) {
  for (name, var) in varmap.data().lock().unwrap().iter() {
    let seed = name.bytes().fold(2_166_136_261u32, |h, b| {
      (h ^ u32::from(b)).wrapping_mul(16_777_619)
    });
    let values: Vec<f32> = (0..var.elem_count() as u32)
      .map(|i| {
        let x = seed ^ i.wrapping_mul(2_654_435_761);
        (x >> 8) as f32 / (1u32 << 24) as f32 - 0.5
      })
      .collect();
    var
      .set(&Tensor::from_vec(values, var.shape(), &Device::Cpu).unwrap())
      .unwrap();
  }
}

fn twelve_head_score(varmap: &VarMap, alibi_variant: Option<AlibiSlopeVariant>) -> f32 {
  let vb = VarBuilder::from_varmap(varmap, DType::F32, &Device::Cpu);
  let model = load_rerank(
    "jina_bert",
    TWELVE_HEADS,
    vb,
    RerankConventions {
      head: RerankHead::BertPooler,
      score_activation: ScoreActivation::Identity,
      alibi_variant,
    },
  )
  .unwrap();
  let input_ids = Tensor::new(
    &[[1u32, 5, 9, 2, 13, 17, 21, 25, 29, 3, 7, 11, 15, 19, 23, 2]],
    &Device::Cpu,
  )
  .unwrap();
  let attention_mask = input_ids.ones_like().unwrap();
  let token_type_ids = Tensor::new(
    &[[0u32, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]],
    &Device::Cpu,
  )
  .unwrap();
  let lengths = vec![16];
  let input = EncoderInput {
    input_ids: &input_ids,
    attention_mask: &attention_mask,
    token_type_ids: &token_type_ids,
    lengths: &lengths,
  };
  model.forward(&input).unwrap()[0].value()
}

/// `load_rerank` hands `alibi_variant` through `BertPoolerRerank::load` to `JinaBertModel::load`: at twelve heads
/// the checkpoint's own halved tail scores this 16-token pair `4.2e-3` away from the canonical slopes, and `None`
/// scores it exactly as `Canonical` does. Dropping the variant at any of those three steps makes the first two
/// bit-identical.
#[test]
fn the_alibi_variant_load_rerank_hands_a_twelve_head_encoder_changes_its_score() {
  let varmap = VarMap::new();
  twelve_head_score(&varmap, None);
  fill_from_names(&varmap);
  let canonical = twelve_head_score(&varmap, Some(AlibiSlopeVariant::Canonical));
  let halved = twelve_head_score(&varmap, Some(AlibiSlopeVariant::HalvedInterpolatedTail));
  let default = twelve_head_score(&varmap, None);
  assert!(
    (halved - canonical).abs() > 1e-4,
    "the halved tail must move the score: canonical {canonical}, halved {halved}"
  );
  assert_eq!(default, canonical, "None is the canonical slope formula");
}

/// `RerankHead` derives the same `Serialize`/`Deserialize` shape `MultiVectorHead`/`SparseHead` both do, which
/// `RerankDescriptor::head`'s own round trip needs.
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
