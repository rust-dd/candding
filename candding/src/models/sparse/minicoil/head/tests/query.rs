//! The one test in this suite that drives `MiniCoilSparse`'s own public API (`forward`/`forward_query`) rather
//! than `pooling::pool_row` directly, because it is the one property that lives at that level: the query path
//! must still run the real encoder rather than skip it, unlike `Qdrant/bm25` and `Qdrant/all_miniLM_L6_v2_with_attentions`,
//! whose own query paths never touch a tensor at all (`phase-3c-facts.md` §1.3 point 5 and §2.3).

use std::collections::HashMap;

use candle_nn::VarBuilder;

use super::*;
use crate::models::jina_bert::AlibiSlopeVariant;
use crate::models::jina_bert::JinaBertConfig;
use crate::models::jina_bert::JinaBertModel;

/// The encoder is real but minimal — zero transformer layers, so `JinaBertModel::forward` reduces to exactly
/// `JinaBertEmbeddings::forward` (`models/jina_bert/model.rs`'s own `forward`, whose `for layer in &self.layers`
/// loop never runs over an empty `Vec`) — with all four of its own tensors
/// (`embeddings.word_embeddings.weight`, `embeddings.token_type_embeddings.weight`,
/// `embeddings.LayerNorm.{weight,bias}`) supplied by hand through `VarBuilder::from_tensors` rather than
/// randomly initialized, so the hidden state this test's arithmetic depends on is exact rather than incidental.
///
/// `input_ids = [0, 1, 2]` is `["[CLS]", "cat", "[SEP]"]`. Both specials' own `word_embeddings` row is `[0, 0]`,
/// which `LayerNorm` of a zero vector leaves at `[0, 0]`, so `pooling::pool_row` drops both by name before
/// either reaches an index path. "cat"'s `word_embeddings` row is `[1.0, 0.0]`; every position's
/// `token_type_embeddings` row is `[0, 0]` (`token_type_ids` is all zero); summed and passed through
/// `LayerNorm(weight=[1,1], bias=[0,0])`, a population mean/variance normalization of `[1.0, 0.0]`
/// (`layers::layer_norm`'s own test `load_without_bias_reads_the_weight_alone` confirms population variance,
/// divided by `N` rather than `N-1`) gives `[(1.0-0.5)/0.5, (0.0-0.5)/0.5] = [1.0, -1.0]`.
#[test]
fn the_query_path_weighs_uniformly_where_the_passage_path_does_not() {
  let config = JinaBertConfig {
    vocab_size: 3,
    hidden_size: 2,
    num_hidden_layers: 0,
    num_attention_heads: 1,
    intermediate_size: 2,
    type_vocab_size: 2,
    layer_norm_eps: 1e-12,
    max_position_embeddings: 16,
    position_embedding_type: "alibi".to_string(),
    feed_forward_type: "geglu".to_string(),
  };
  let tensors = HashMap::from([
    (
      "embeddings.word_embeddings.weight".to_string(),
      Tensor::from_vec(vec![0f32, 0., 1.0, 0., 0., 0.], (3, 2), &Device::Cpu).unwrap(),
    ),
    (
      "embeddings.token_type_embeddings.weight".to_string(),
      Tensor::from_vec(vec![0f32, 0., 0., 0.], (2, 2), &Device::Cpu).unwrap(),
    ),
    (
      "embeddings.LayerNorm.weight".to_string(),
      Tensor::from_vec(vec![1f32, 1.], 2, &Device::Cpu).unwrap(),
    ),
    (
      "embeddings.LayerNorm.bias".to_string(),
      Tensor::from_vec(vec![0f32, 0.], 2, &Device::Cpu).unwrap(),
    ),
  ]);
  let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
  let encoder = JinaBertModel::load(config, vb, AlibiSlopeVariant::Canonical).unwrap();

  // "cat"'s hidden state is [1.0, -1.0] (this test's own doc comment). The matrix is picked so both hidden
  // dimensions contribute +2.0 to every one of the four output components regardless of the split between
  // them, keeping all four dense components positive and exactly equal after normalization (0.5 each) — unlike
  // `a_single_recognized_word_end_to_end`, nothing here is dropped, which keeps the query/passage comparison
  // over all four components rather than a subset.
  let matrix = Tensor::from_vec(
    vec![
      0f32, 0., 0., 0., 0., 0., 0., 0., 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0,
    ],
    (2, 2, 4),
    &Device::Cpu,
  )
  .unwrap();
  let model = MiniCoilSparse::new(
    Box::new(encoder),
    matrix,
    vocab(&["cat"]),
    stopwords(&[]),
    token_text(&["[CLS]", "cat", "[SEP]"]),
  )
  .unwrap();

  let input_ids = Tensor::from_vec(vec![0u32, 1, 2], (1, 3), &Device::Cpu).unwrap();
  let attention_mask = Tensor::from_vec(vec![1u32, 1, 1], (1, 3), &Device::Cpu).unwrap();
  let token_type_ids = input_ids.zeros_like().unwrap();
  let input = EncoderInput {
    input_ids: &input_ids,
    attention_mask: &attention_mask,
    token_type_ids: &token_type_ids,
    lengths: &[3],
  };

  let passage = model.forward(&input).unwrap();
  let query = model.forward_query(&input).unwrap();

  let tf: f32 = 1.0 * (1.2 + 1.0) / (1.0 + 1.2 * (1.0 - 0.75 + 0.75 * 1.0 / 150.0));
  assert!(
    (tf - 1.0).abs() > 1e-3,
    "tf must not coincidentally be 1.0: {tf}"
  );

  let expected_indices: Vec<u32> = (0..4).map(|c| index::dense_index(1, c)).collect();
  assert_eq!(passage[0].indices, expected_indices);
  assert_eq!(query[0].indices, expected_indices);
  for (&p, &q) in passage[0].values.iter().zip(&query[0].values) {
    assert!(
      (q - 0.5).abs() < 1e-5,
      "the query path's own weight must be the bare normalized value: {q}"
    );
    assert!((p - q * tf).abs() < 1e-5, "{p} vs {q} * {tf}");
  }
}
