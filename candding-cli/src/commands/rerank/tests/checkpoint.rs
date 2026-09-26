//! The two checkpoints the `--instruction` tests build a real `TextCrossEncoder` from, each written into a temporary
//! directory beside one of the library's tiny tokenizer fixtures and loaded with the registry's own descriptor for an
//! entry of the same input kind, the way `run` loads a registered id: a zero-layer BERT under
//! `cross-encoder/ms-marco-MiniLM-L6-v2`'s pair descriptor and a one-layer Qwen3 under `Qwen/Qwen3-Reranker-0.6B`'s
//! prompt descriptor. The library's own builder tests write the same two shapes.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

use candding::DType;
use candding::Device;
use candding::TextCrossEncoder;
use candding::registry::rerank;
use candle_core::Tensor;
use tempfile::TempDir;
use tempfile::tempdir;

pub(super) const PAIR_ID: &str = "cross-encoder/ms-marco-MiniLM-L6-v2";
pub(super) const PROMPT_ID: &str = "Qwen/Qwen3-Reranker-0.6B";

/// `tiny_tokenizer.json` has 16 ids; the classifier returns its bias for every pair.
const BERT_CONFIG: &str = r#"{"model_type":"bert","vocab_size":16,"hidden_size":4,"num_hidden_layers":0,
  "num_attention_heads":1,"intermediate_size":1,"max_position_embeddings":32,"type_vocab_size":2,
  "layer_norm_eps":1e-12,"pad_token_id":0}"#;

/// Wide enough for `tiny_tokenizer_qwen3_reranker.json`'s ids, which keep the published vocabulary's numbering.
const VOCAB: usize = 151_669;
const HIDDEN: usize = 8;
const MODULES: &str = r#"[{"idx":0,"name":"0","path":"","type":"sentence_transformers.base.modules.transformer.Transformer"},{"idx":1,"name":"1","path":"1_LogitScore","type":"sentence_transformers.cross_encoder.modules.logit_score.LogitScore"}]"#;

fn fixture(name: &str) -> PathBuf {
  PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    .join("../candding/tests/fixtures")
    .join(name)
}

fn build(dir: &TempDir, id: &str) -> TextCrossEncoder {
  TextCrossEncoder::builder(dir.path().to_str().unwrap())
    .descriptor(rerank::lookup(id).expect("registered"))
    .device(Device::Cpu)
    .build()
    .expect("the synthetic checkpoint builds")
}

/// Every tensor zero but `classifier.bias`: the zero LayerNorm weight makes every hidden state zero, so every pair
/// scores the bias.
pub(super) fn pair() -> TextCrossEncoder {
  let dir = tempdir().unwrap();
  fs::write(dir.path().join("config.json"), BERT_CONFIG).unwrap();
  fs::copy(
    fixture("tiny_tokenizer.json"),
    dir.path().join("tokenizer.json"),
  )
  .unwrap();
  let mut tensors: HashMap<String, Tensor> = [
    ("bert.embeddings.word_embeddings.weight", vec![16, 4]),
    ("bert.embeddings.position_embeddings.weight", vec![32, 4]),
    ("bert.embeddings.token_type_embeddings.weight", vec![2, 4]),
    ("bert.embeddings.LayerNorm.weight", vec![4]),
    ("bert.embeddings.LayerNorm.bias", vec![4]),
    ("bert.pooler.dense.weight", vec![4, 4]),
    ("bert.pooler.dense.bias", vec![4]),
    ("classifier.weight", vec![1, 4]),
  ]
  .into_iter()
  .map(|(name, shape)| {
    let zeros = Tensor::zeros(shape, DType::F32, &Device::Cpu).unwrap();
    (name.to_string(), zeros)
  })
  .collect();
  let bias = Tensor::new(&[2.0f32], &Device::Cpu).unwrap();
  tensors.insert("classifier.bias".to_string(), bias);
  candle_core::safetensors::save(&tensors, dir.path().join("model.safetensors")).unwrap();
  build(&dir, PAIR_ID)
}

fn varied((rows, columns): (usize, usize), seed: usize) -> Tensor {
  let values = (0..rows * columns)
    .map(|i| ((i * 31 + seed * 17) as f32 * 0.013).sin() * 0.4)
    .collect();
  Tensor::from_vec(values, (rows, columns), &Device::Cpu).unwrap()
}

/// One real layer with tied embeddings, as the 0.6B's `config.json` says, so the last position attends to every
/// earlier token and a different instruction moves the score.
pub(super) fn prompt() -> TextCrossEncoder {
  let dir = tempdir().unwrap();
  let config = format!(
    r#"{{"model_type":"qwen3","vocab_size":{VOCAB},"hidden_size":{HIDDEN},"num_hidden_layers":1,
    "num_attention_heads":2,"num_key_value_heads":1,"head_dim":4,"intermediate_size":16,
    "max_position_embeddings":512,"rms_norm_eps":1e-6,"tie_word_embeddings":true}}"#
  );
  fs::write(dir.path().join("config.json"), config).unwrap();
  fs::write(dir.path().join("modules.json"), MODULES).unwrap();
  fs::copy(
    fixture("tiny_tokenizer_qwen3_reranker.json"),
    dir.path().join("tokenizer.json"),
  )
  .unwrap();
  let layer = "model.layers.0";
  let mut tensors: HashMap<String, Tensor> = [
    ("model.embed_tokens.weight".to_string(), (VOCAB, HIDDEN)),
    (format!("{layer}.self_attn.q_proj.weight"), (8, HIDDEN)),
    (format!("{layer}.self_attn.k_proj.weight"), (4, HIDDEN)),
    (format!("{layer}.self_attn.v_proj.weight"), (4, HIDDEN)),
    (format!("{layer}.self_attn.o_proj.weight"), (HIDDEN, 8)),
    (format!("{layer}.mlp.gate_proj.weight"), (16, HIDDEN)),
    (format!("{layer}.mlp.up_proj.weight"), (16, HIDDEN)),
    (format!("{layer}.mlp.down_proj.weight"), (HIDDEN, 16)),
  ]
  .into_iter()
  .enumerate()
  .map(|(seed, (name, shape))| (name, varied(shape, seed)))
  .collect();
  for (name, width) in [
    ("model.norm.weight".to_string(), HIDDEN),
    (format!("{layer}.input_layernorm.weight"), HIDDEN),
    (format!("{layer}.post_attention_layernorm.weight"), HIDDEN),
    (format!("{layer}.self_attn.q_norm.weight"), 4),
    (format!("{layer}.self_attn.k_norm.weight"), 4),
  ] {
    let ones = Tensor::ones(width, DType::F32, &Device::Cpu).unwrap();
    tensors.insert(name, ones);
  }
  candle_core::safetensors::save(&tensors, dir.path().join("model.safetensors")).unwrap();
  build(&dir, PROMPT_ID)
}
