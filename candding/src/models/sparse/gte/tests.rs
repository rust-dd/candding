use candle_core::Device;
use candle_core::Tensor;
use candle_nn::VarMap;
use tempfile::tempdir;
use tokenizers::AddedToken;
use tokenizers::Tokenizer;
use tokenizers::models::wordlevel::WordLevel;
use tokenizers::pre_tokenizers::metaspace::Metaspace;

use super::*;

fn tokenizer() -> Tokenizer {
  let vocab = [
    "<s>", "<pad>", "</s>", "<unk>", "▁a", "a", "<mask>", "▁", "z",
  ];
  let model = WordLevel::builder()
    .vocab(
      vocab
        .iter()
        .enumerate()
        .map(|(i, s)| (s.to_string(), i as u32))
        .collect(),
    )
    .unk_token("<unk>".into())
    .build()
    .unwrap();
  let mut tokenizer = Tokenizer::new(model);
  tokenizer.with_decoder(Some(Metaspace::default()));
  tokenizer
    .add_special_tokens(
      ["<s>", "<pad>", "</s>", "<unk>", "<mask>"].map(|s| AddedToken::from(s, true)),
    )
    .unwrap();
  tokenizer
}

#[test]
fn decoded_aliases_share_an_index_and_keep_the_largest_positive_logit() {
  let indices = decoded_indices(&tokenizer(), 9).unwrap();
  assert_eq!(
    indices,
    [
      None,
      None,
      None,
      None,
      Some(4),
      Some(4),
      Some(6),
      Some(7),
      Some(8)
    ]
  );

  // The mask token and the empty decoded string are both legitimate sparse keys.
  let ids = [0, 1, 2, 3, 5, 4, 5, 6, 7, 8, 8];
  let logits = [9., 9., 9., 9., 1., 3., 2., 4., 0.5, -1., 8.];
  let row = pool_row(&ids, &logits, 10, &indices);
  assert_eq!(row.indices, [4, 6, 7]);
  assert_eq!(row.values, [3., 4., 0.5]);
  let query = pool_row(&[5, 8], &[2., 0.], 2, &indices);
  assert_eq!(row.dot(&query), 6.);
  assert!(pool_row(&[0, 1, 2, 3], &[4.; 4], 4, &indices).is_empty());
}

#[test]
fn tokenizer_indices_must_fit_in_the_model_vocabulary() {
  let error = decoded_indices(&tokenizer(), 8).unwrap_err();
  assert!(matches!(error, CanddingError::Tokenizer(message) if message.contains("id 8")));
}

#[test]
fn the_native_and_original_rotary_configs_score_the_same_weights() {
  let mut config = serde_json::json!({
    "model_type": "new", "hidden_size": 8, "num_attention_heads": 2, "num_hidden_layers": 1,
    "intermediate_size": 16, "vocab_size": 9, "type_vocab_size": 1, "max_position_embeddings": 32,
    "rope_theta": 20000, "rope_scaling": {"type": "ntk", "factor": 8.0}
  });
  let dir = tempdir().unwrap();
  let path = dir.path().join("tokenizer.json");
  tokenizer().save(&path, false).unwrap();
  let mut weights = VarMap::new();
  let vb = VarBuilder::from_varmap(&weights, DType::F32, &Device::Cpu);
  let original = GteSparse::load(&config.to_string(), vb.clone(), &path).unwrap();
  weights
    .set_one(
      "classifier.bias",
      Tensor::new(&[100f32], &Device::Cpu).unwrap(),
    )
    .unwrap();
  let fields = config.as_object_mut().unwrap();
  fields.remove("rope_scaling");
  fields.remove("rope_theta");
  fields.insert("model_type".into(), "gte".into());
  fields.insert(
    "rope_parameters".into(),
    serde_json::json!({
      "rope_type": "linear", "rope_theta": 160000, "factor": 8f64.sqrt()
    }),
  );
  let native = GteSparse::load(&config.to_string(), vb, &path).unwrap();

  let ids = Tensor::new(&[[0u32, 4, 5, 6, 8, 2]], &Device::Cpu).unwrap();
  let mask = ids.ones_like().unwrap();
  let types = ids.zeros_like().unwrap();
  let input = EncoderInput {
    input_ids: &ids,
    attention_mask: &mask,
    token_type_ids: &types,
    lengths: &[6],
  };
  let rows = original.forward(&input).unwrap();
  assert_eq!(rows[0].indices, [4, 6, 8]);
  assert_eq!(native.forward(&input).unwrap(), rows);
}
