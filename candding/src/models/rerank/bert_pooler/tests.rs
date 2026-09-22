//! `BertPoolerRerank::load`/`forward`'s own tests. Both families use a zero-layer config plus a hand-built
//! embeddings-only tensor map (mirroring `multi_vector::stanford_colbert::tests::tiny_config`'s own shape): a
//! `BertPooler` head reads nothing from the transformer stack itself beyond whatever `Encoder::forward` returns,
//! so a real forward pass through zero real layers is enough to prove `load`'s own tensor resolution and
//! `forward`'s own pooling/activation arithmetic, without needing a full attention/MLP tensor map neither part
//! this test cares about. `config_json` is written as a literal string rather than built from `bert::BertConfig`/
//! `jina_bert::JinaBertConfig` values, since neither type derives `Serialize` (only the `Deserialize`
//! `BertPoolerRerank::load` itself needs) — the same reason every other config-carrying test file in this crate
//! (`models::bert::config`'s own tests, for one) writes its fixture configs as literal JSON too.
//!
//! The pooler and classifier weights are zeroed in every case below: `tanh(0 @ cls + 0) == 0` regardless of what
//! the zero-layer encoder produces for the CLS row, so `classifier(0) == classifier.bias` exactly — the one
//! lever these tests need to make the reported score an exact, known number rather than a value that also
//! depends on the embeddings table's own (arbitrary, hand-picked) content.

use std::collections::HashMap;

use candle_core::Device;

use super::*;

fn bert_config_json(hidden: usize) -> String {
  format!(
    r#"{{"vocab_size":64,"hidden_size":{hidden},"num_hidden_layers":0,"num_attention_heads":1,
    "intermediate_size":1,"max_position_embeddings":32,"type_vocab_size":2,"layer_norm_eps":1e-12}}"#
  )
}

fn jina_config_json(hidden: usize) -> String {
  format!(
    r#"{{"vocab_size":64,"hidden_size":{hidden},"num_hidden_layers":0,"num_attention_heads":1,
    "intermediate_size":1,"max_position_embeddings":32,"type_vocab_size":2,"layer_norm_eps":1e-12,
    "position_embedding_type":"alibi","feed_forward_type":"geglu"}}"#
  )
}

fn embeddings_tensors(hidden: usize, prefix: &str, position: bool) -> HashMap<String, Tensor> {
  let mut tensors = HashMap::new();
  let mut put = |name: &str, tensor: Tensor| {
    tensors.insert(format!("{prefix}{name}"), tensor);
  };
  put(
    "embeddings.word_embeddings.weight",
    Tensor::zeros((64, hidden), DType::F32, &Device::Cpu).unwrap(),
  );
  if position {
    put(
      "embeddings.position_embeddings.weight",
      Tensor::zeros((32, hidden), DType::F32, &Device::Cpu).unwrap(),
    );
  }
  put(
    "embeddings.token_type_embeddings.weight",
    Tensor::zeros((2, hidden), DType::F32, &Device::Cpu).unwrap(),
  );
  put(
    "embeddings.LayerNorm.weight",
    Tensor::ones(hidden, DType::F32, &Device::Cpu).unwrap(),
  );
  put(
    "embeddings.LayerNorm.bias",
    Tensor::zeros(hidden, DType::F32, &Device::Cpu).unwrap(),
  );
  tensors
}

/// A zeroed pooler and a classifier whose only non-zero tensor is its own bias — the lever described in this
/// module's own doc. Both families this head serves publish `bert.pooler.dense.*` and root `classifier.*`, so
/// this one map serves both.
fn head_tensors(hidden: usize, classifier_bias: f32) -> HashMap<String, Tensor> {
  let mut tensors = HashMap::new();
  tensors.insert(
    "bert.pooler.dense.weight".to_string(),
    Tensor::zeros((hidden, hidden), DType::F32, &Device::Cpu).unwrap(),
  );
  tensors.insert(
    "bert.pooler.dense.bias".to_string(),
    Tensor::zeros(hidden, DType::F32, &Device::Cpu).unwrap(),
  );
  tensors.insert(
    "classifier.weight".to_string(),
    Tensor::zeros((1, hidden), DType::F32, &Device::Cpu).unwrap(),
  );
  tensors.insert(
    "classifier.bias".to_string(),
    Tensor::new(&[classifier_bias], &Device::Cpu).unwrap(),
  );
  tensors
}

/// Two rows, each `[CLS] q [SEP] d [SEP]`-shaped: three real tokens then one padding position on the first row,
/// `token_type_ids` carrying a real `1` run past the first `[SEP]` on both — a genuine pair, not a
/// single-sequence stand-in.
fn pair_input() -> (Tensor, Tensor, Tensor, Vec<usize>) {
  let input_ids = Tensor::new(&[[1u32, 2, 3, 0], [1u32, 4, 5, 6]], &Device::Cpu).unwrap();
  let attention_mask = Tensor::new(&[[1u32, 1, 1, 0], [1u32, 1, 1, 1]], &Device::Cpu).unwrap();
  let token_type_ids = Tensor::new(&[[0u32, 0, 1, 0], [0u32, 1, 1, 1]], &Device::Cpu).unwrap();
  (input_ids, attention_mask, token_type_ids, vec![3, 4])
}

fn scores_for(model: &BertPoolerRerank) -> Vec<f32> {
  let (input_ids, attention_mask, token_type_ids, lengths) = pair_input();
  let input = EncoderInput {
    input_ids: &input_ids,
    attention_mask: &attention_mask,
    token_type_ids: &token_type_ids,
    lengths: &lengths,
  };
  model
    .forward(&input)
    .unwrap()
    .into_iter()
    .map(|s| s.value())
    .collect()
}

/// `load("bert", ..)` resolves the encoder, the pooler and the classifier all under the same `bert.`/root split a
/// real `BertForSequenceClassification` checkpoint publishes, and `forward` returns exactly `classifier.bias` per
/// row under `ScoreActivation::Identity` — the zeroed-pooler lever this file's own doc explains.
#[test]
fn bert_family_loads_and_scores_every_row_as_the_classifier_bias_under_identity() {
  let mut tensors = embeddings_tensors(4, "bert.", true);
  tensors.extend(head_tensors(4, 8.845_856));
  let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
  let model = BertPoolerRerank::load(
    "bert",
    &bert_config_json(4),
    vb,
    ScoreActivation::Identity,
    None,
  )
  .unwrap();
  let scores = scores_for(&model);
  assert_eq!(scores.len(), 2);
  for score in scores {
    assert!((score - 8.845_856).abs() < 1e-5, "{score}");
  }
}

/// The same checkpoint under `ScoreActivation::Sigmoid` returns the squashed value instead — proof that `forward`
/// actually reads `score_activation` rather than always returning the raw logit, the trap this milestone's own
/// brief names by name.
#[test]
fn sigmoid_activation_squashes_the_same_raw_logit() {
  let mut tensors = embeddings_tensors(4, "bert.", true);
  tensors.extend(head_tensors(4, 0.0));
  let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
  let model = BertPoolerRerank::load(
    "bert",
    &bert_config_json(4),
    vb,
    ScoreActivation::Sigmoid,
    None,
  )
  .unwrap();
  for score in scores_for(&model) {
    assert!((score - 0.5).abs() < 1e-5, "{score}");
  }
}

/// `hidden` comes from `encoder.hidden_size()`, not a width `BertPoolerRerank::load` could otherwise take on
/// faith from `config_json` alone: a config that disagrees with the real `bert.pooler.dense.weight`/
/// `classifier.weight` shapes fails loudly at `VarBuilder::get`, the same guard
/// `multi_vector::stanford_colbert::StanfordColbert::load` applies to its own root `linear.weight`.
#[test]
fn a_hidden_size_that_disagrees_with_the_real_tensor_shape_is_refused() {
  let mut tensors = embeddings_tensors(4, "bert.", true);
  tensors.extend(head_tensors(4, 1.0));
  let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
  // hidden_size 6 in the config disagrees with the real, 4-wide tensors above.
  match BertPoolerRerank::load(
    "bert",
    &bert_config_json(6),
    vb,
    ScoreActivation::Identity,
    None,
  ) {
    Ok(_) => panic!("a hidden size that disagrees with the real tensors must be refused"),
    Err(err) => assert!(matches!(err, CanddingError::Candle(_)), "{err}"),
  }
}

/// `jina_bert`'s own arm strips the `bert.` prefix itself before calling `JinaBertModel::load`, which carries no
/// prefix probe of its own (`models::jina_bert::model`'s own doc) — proof the dispatch reaches the right encoder
/// and the right pooler/classifier tensors for the family that needs its own explicit prefix handling, not only
/// for the family (`bert`) whose loader already does this internally.
#[test]
fn jina_bert_family_strips_its_own_prefix_and_scores_every_row() {
  let mut tensors = embeddings_tensors(4, "bert.", false);
  tensors.extend(head_tensors(4, -11.245_562));
  let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
  let model = BertPoolerRerank::load(
    "jina_bert",
    &jina_config_json(4),
    vb,
    ScoreActivation::Identity,
    None,
  )
  .unwrap();
  let scores = scores_for(&model);
  assert_eq!(scores.len(), 2);
  for score in scores {
    assert!((score - -11.245_562).abs() < 1e-4, "{score}");
  }
}

/// An architecture string neither arm recognizes is refused by name, the same refusal `models::load_encoder`
/// gives — `BertPoolerRerank::load` is reached with `loader::read_architecture`'s own resolved key, and a value
/// outside `{"bert", "jina_bert"}` means a future family reached this head before it was taught to build one.
#[test]
fn an_unrecognized_model_type_is_refused_by_name() {
  let vb = VarBuilder::from_tensors(HashMap::new(), DType::F32, &Device::Cpu);
  match BertPoolerRerank::load("xlm-roberta", "{}", vb, ScoreActivation::Identity, None) {
    Ok(_) => panic!("an unrecognized model_type must be refused"),
    Err(CanddingError::UnsupportedArchitecture(got)) => assert_eq!(got, "xlm-roberta"),
    Err(other) => panic!("unexpected error: {other}"),
  }
}
