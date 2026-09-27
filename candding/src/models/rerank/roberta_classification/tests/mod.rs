//! `RobertaClassificationRerank::load`/`forward`'s own tests, the classification-head counterpart of
//! `bert_pooler::tests`. A zero-layer config plus a hand-built embeddings-only tensor map is enough to prove
//! `load`'s own tensor resolution and `forward`'s own pooling/activation arithmetic, the identical reasoning
//! `bert_pooler::tests`' own doc explains — this head reads nothing from the transformer stack beyond whatever
//! `Encoder::forward` returns.
//!
//! The dense and out_proj weights are zeroed in every case below: `tanh(0 @ cls + 0) == 0` regardless of what the
//! zero-layer encoder produces for the CLS row, so `out_proj(0) == out_proj.bias` exactly — the one lever these
//! tests need to make the reported score an exact, known number rather than a value that also depends on the
//! embeddings table's own (arbitrary, hand-picked) content.

use std::collections::HashMap;

use candle_core::Device;

use super::*;

fn config_json(hidden: usize) -> String {
  format!(
    r#"{{"vocab_size":64,"hidden_size":{hidden},"num_hidden_layers":0,"num_attention_heads":1,
    "intermediate_size":1,"max_position_embeddings":32,"type_vocab_size":1,"layer_norm_eps":1e-12,
    "pad_token_id":1,"position_embedding_type":"absolute"}}"#
  )
}

fn embeddings_tensors(hidden: usize) -> HashMap<String, Tensor> {
  let mut tensors = HashMap::new();
  let mut put = |name: &str, tensor: Tensor| {
    tensors.insert(format!("roberta.embeddings.{name}"), tensor);
  };
  put(
    "word_embeddings.weight",
    Tensor::zeros((64, hidden), DType::F32, &Device::Cpu).unwrap(),
  );
  put(
    "position_embeddings.weight",
    Tensor::zeros((32, hidden), DType::F32, &Device::Cpu).unwrap(),
  );
  put(
    "token_type_embeddings.weight",
    Tensor::zeros((1, hidden), DType::F32, &Device::Cpu).unwrap(),
  );
  put(
    "LayerNorm.weight",
    Tensor::ones(hidden, DType::F32, &Device::Cpu).unwrap(),
  );
  put(
    "LayerNorm.bias",
    Tensor::zeros(hidden, DType::F32, &Device::Cpu).unwrap(),
  );
  tensors
}

/// A zeroed `dense` and an `out_proj` whose only non-zero tensor is its own bias — the lever described in this
/// module's own doc.
fn head_tensors(hidden: usize, out_proj_bias: f32) -> HashMap<String, Tensor> {
  let mut tensors = HashMap::new();
  tensors.insert(
    "classifier.dense.weight".to_string(),
    Tensor::zeros((hidden, hidden), DType::F32, &Device::Cpu).unwrap(),
  );
  tensors.insert(
    "classifier.dense.bias".to_string(),
    Tensor::zeros(hidden, DType::F32, &Device::Cpu).unwrap(),
  );
  tensors.insert(
    "classifier.out_proj.weight".to_string(),
    Tensor::zeros((1, hidden), DType::F32, &Device::Cpu).unwrap(),
  );
  tensors.insert(
    "classifier.out_proj.bias".to_string(),
    Tensor::new(&[out_proj_bias], &Device::Cpu).unwrap(),
  );
  tensors
}

/// Two rows, each `[CLS] q [SEP] d [SEP]`-shaped: three real tokens then one padding position on the first row.
/// `token_type_ids` is all zero on both rows, not a 0/1 split — measured directly against the real, published
/// tokenizer in Phase 5a Part 3 (`.superpowers/sdd/phase-5a-part-3-report.md`, from
/// `.superpowers/sdd/evidence/phase-5-scratchpad/p5c/29-truncation-breakdown-bge-reranker-base.txt`):
/// XLM-RoBERTa's own pair post-processor never emits a second segment id at all, the RoBERTa convention (no segment
/// embeddings, `type_vocab_size: 1`) rather than BERT's. A pair is marked only by the double separator inside
/// `input_ids` (`<s> query </s></s> document </s>`), never by `token_type_ids`, so this head's own `EncoderInput`
/// carries an all-zero row here on purpose, matching what a real batch actually looks like rather than borrowing
/// BERT's own 0/1 convention `bert_pooler::tests::pair_input` uses for its own, genuinely different families.
fn pair_input() -> (Tensor, Tensor, Tensor, Vec<usize>) {
  let input_ids = Tensor::new(&[[1u32, 2, 3, 0], [1u32, 4, 5, 6]], &Device::Cpu).unwrap();
  let attention_mask = Tensor::new(&[[1u32, 1, 1, 0], [1u32, 1, 1, 1]], &Device::Cpu).unwrap();
  let token_type_ids = Tensor::new(&[[0u32, 0, 0, 0], [0u32, 0, 0, 0]], &Device::Cpu).unwrap();
  (input_ids, attention_mask, token_type_ids, vec![3, 4])
}

fn scores_for(model: &RobertaClassificationRerank) -> Vec<f32> {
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

/// `load("xlm-roberta", ..)` resolves the encoder under `roberta.` and the head under root `classifier.{dense,
/// out_proj}`, and `forward` returns exactly `out_proj.bias` per row under `ScoreActivation::Identity` — the
/// zeroed-dense lever this file's own doc explains.
#[test]
fn loads_and_scores_every_row_as_the_out_proj_bias_under_identity() {
  let mut tensors = embeddings_tensors(4);
  tensors.extend(head_tensors(4, -5.652_344));
  let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
  let model = RobertaClassificationRerank::load(
    "xlm-roberta",
    &config_json(4),
    vb,
    ScoreActivation::Identity,
    None,
  )
  .unwrap();
  let scores = scores_for(&model);
  assert_eq!(scores.len(), 2);
  for score in scores {
    assert!((score - -5.652_344).abs() < 1e-5, "{score}");
  }
}

/// The same checkpoint under `ScoreActivation::Sigmoid` returns the squashed value instead — proof that `forward`
/// actually reads `score_activation` rather than always returning the raw logit, the trap this milestone's own
/// brief names by name.
#[test]
fn sigmoid_activation_squashes_the_same_raw_logit() {
  let mut tensors = embeddings_tensors(4);
  tensors.extend(head_tensors(4, 0.0));
  let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
  let model = RobertaClassificationRerank::load(
    "xlm-roberta",
    &config_json(4),
    vb,
    ScoreActivation::Sigmoid,
    None,
  )
  .unwrap();
  for score in scores_for(&model) {
    assert!((score - 0.5).abs() < 1e-5, "{score}");
  }
}

/// `hidden` comes from `encoder.hidden_size()`, not a width `RobertaClassificationRerank::load` could otherwise
/// take on faith from `config_json` alone: a config that disagrees with the real `classifier.dense.weight`/
/// `classifier.out_proj.weight` shapes fails loudly at `VarBuilder::get`, the same guard
/// `bert_pooler::BertPoolerRerank::load` applies to its own `pooler`/`classifier`.
#[test]
fn a_hidden_size_that_disagrees_with_the_real_tensor_shape_is_refused() {
  let mut tensors = embeddings_tensors(4);
  tensors.extend(head_tensors(4, 1.0));
  let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
  // hidden_size 6 in the config disagrees with the real, 4-wide tensors above.
  match RobertaClassificationRerank::load(
    "xlm-roberta",
    &config_json(6),
    vb,
    ScoreActivation::Identity,
    None,
  ) {
    Ok(_) => panic!("a hidden size that disagrees with the real tensors must be refused"),
    Err(err) => assert!(matches!(err, CanddingError::Candle(_)), "{err}"),
  }
}

/// An architecture string this head does not recognize is refused by name — `RobertaClassificationRerank::load`
/// is reached with `loader::read_architecture`'s own resolved key or the flash family's, and any other value means a
/// future family reached this head before it was ported to build one, or a dispatch bug sent the wrong family
/// here.
#[test]
fn an_unrecognized_model_type_is_refused_by_name() {
  let vb = VarBuilder::from_tensors(HashMap::new(), DType::F32, &Device::Cpu);
  match RobertaClassificationRerank::load("bert", "{}", vb, ScoreActivation::Identity, None) {
    Ok(_) => panic!("an unrecognized model_type must be refused"),
    Err(CanddingError::UnsupportedArchitecture(got)) => assert_eq!(got, "bert"),
    Err(other) => panic!("unexpected error: {other}"),
  }
}

mod flash;
