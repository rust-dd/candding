use std::fs::File;
use std::path::Path;

use candle_core::DType;
use candle_core::Device;
use candle_core::Tensor;
use candle_core::quantized::GgmlDType;
use candle_core::quantized::QTensor;
use candle_core::quantized::gguf_file;
use candle_core::quantized::gguf_file::Value;
use tempfile::tempdir;

use crate::TextEmbedding;
use crate::hub::QWEN3_Q8_FILE;
use crate::tokenizer::TextTokenizer;
use crate::weights::gguf::Gguf;

const WORDS: &[&str] = &[
  "a", "b", "ab", "Ġ", "1", "2", "12", "Ã", "©", "Ã©", "<end>", "<tag>",
];
const EOS: usize = 10;
const WIDTH: usize = 32;

fn strings(words: &[&str]) -> Value {
  Value::Array(
    words
      .iter()
      .map(|&word| Value::String(word.into()))
      .collect(),
  )
}

/// Q and K are zero, making each real token attend uniformly to its causal prefix. The V and output
/// matrices copy the token coordinates through one KV head shared by two query heads.
fn fixture(path: &Path) {
  let metadata = [
    ("general.architecture", Value::String("qwen3".into())),
    ("general.file_type", Value::U32(7)),
    ("qwen3.pooling_type", Value::U32(3)),
    ("qwen3.block_count", Value::U32(1)),
    ("qwen3.context_length", Value::U32(16)),
    ("qwen3.embedding_length", Value::U32(32)),
    ("qwen3.feed_forward_length", Value::U32(32)),
    ("qwen3.attention.head_count", Value::U32(2)),
    ("qwen3.attention.head_count_kv", Value::U32(1)),
    ("qwen3.attention.key_length", Value::U32(32)),
    ("qwen3.attention.value_length", Value::U32(32)),
    ("qwen3.rope.freq_base", Value::F32(1e6)),
    ("qwen3.attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
    ("tokenizer.ggml.model", Value::String("gpt2".into())),
    ("tokenizer.ggml.pre", Value::String("qwen2".into())),
    ("tokenizer.ggml.tokens", strings(WORDS)),
    (
      "tokenizer.ggml.token_type",
      Value::Array([vec![Value::I32(1); EOS], vec![Value::I32(3), Value::I32(4)]].concat()),
    ),
    ("tokenizer.ggml.merges", strings(&["a b", "1 2", "Ã ©"])),
    ("tokenizer.ggml.eos_token_id", Value::U32(EOS as u32)),
    ("tokenizer.ggml.padding_token_id", Value::U32(EOS as u32)),
    ("tokenizer.ggml.add_eos_token", Value::Bool(true)),
    ("tokenizer.ggml.add_bos_token", Value::Bool(false)),
  ];
  let mut tensors = Vec::new();
  for (name, rows, columns, diagonal) in [
    ("token_embd.weight", WORDS.len(), WIDTH, true),
    ("blk.0.attn_q.weight", 2 * WIDTH, WIDTH, false),
    ("blk.0.attn_k.weight", WIDTH, WIDTH, false),
    ("blk.0.attn_v.weight", WIDTH, WIDTH, true),
    ("blk.0.attn_output.weight", WIDTH, 2 * WIDTH, true),
    ("blk.0.ffn_gate.weight", WIDTH, WIDTH, false),
    ("blk.0.ffn_up.weight", WIDTH, WIDTH, false),
    ("blk.0.ffn_down.weight", WIDTH, WIDTH, false),
  ] {
    let mut values = vec![0f32; rows * columns];
    if diagonal {
      for row in 0..rows.min(columns) {
        values[row * columns + row] = 1.;
      }
    }
    let matrix = Tensor::from_vec(values, (rows, columns), &Device::Cpu).unwrap();
    tensors.push((name, QTensor::quantize(&matrix, GgmlDType::Q8_0).unwrap()));
  }
  let ones = Tensor::ones(WIDTH, DType::F32, &Device::Cpu).unwrap();
  for name in [
    "output_norm.weight",
    "blk.0.attn_norm.weight",
    "blk.0.ffn_norm.weight",
    "blk.0.attn_q_norm.weight",
    "blk.0.attn_k_norm.weight",
  ] {
    tensors.push((name, QTensor::quantize(&ones, GgmlDType::F32).unwrap()));
  }
  let metadata: Vec<_> = metadata.iter().map(|(key, value)| (*key, value)).collect();
  let tensors: Vec<_> = tensors.iter().map(|(key, tensor)| (*key, tensor)).collect();
  gguf_file::write(&mut File::create(path).unwrap(), &metadata, &tensors).unwrap();
}

#[test]
fn embedded_bpe_handles_unicode_digits_added_tokens_truncation_and_right_padding() {
  let dir = tempdir().unwrap();
  let path = dir.path().join(QWEN3_Q8_FILE);
  fixture(&path);
  let tokenizer = TextTokenizer::from_qwen3_gguf(&Gguf::open(&path).unwrap(), 4).unwrap();
  let texts = ["", "ab12", "e\u{301}", "<tag>ab", "<end>", "a a a"];
  let batch = tokenizer.encode(&texts, &Device::Cpu).unwrap();
  let eos = EOS as u32;
  assert_eq!(batch.lengths, [1, 4, 2, 3, 2, 4]);
  assert_eq!(
    batch.input_ids.to_vec2::<u32>().unwrap(),
    [
      [eos, eos, eos, eos],
      [2, 4, 5, eos],
      [9, eos, eos, eos],
      [11, 2, eos, eos],
      [eos, eos, eos, eos],
      [0, 3, 0, eos],
    ]
  );
}

#[test]
fn a_file_or_snapshot_uses_the_quantized_causal_model_without_sidecars() {
  let dir = tempdir().unwrap();
  let path = dir.path().join(QWEN3_Q8_FILE);
  fixture(&path);
  for source in [dir.path(), path.as_path()] {
    let model = TextEmbedding::builder(source.to_str().unwrap())
      .device(Device::Cpu)
      .build()
      .unwrap();
    assert_eq!((model.dim(), model.max_length()), (WIDTH, 16));
    let vectors = model.embed(&["a", "", "b"], Some(3)).unwrap();
    let avg = 0.5 / (1.0 / WIDTH as f32 + 1e-6).sqrt();
    let length = avg.hypot(1.0 + avg);
    for (vector, id) in [(&vectors[0], 0), (&vectors[2], 1)] {
      assert!((vector[id] - avg / length).abs() < 0.002);
      assert!((vector[EOS] - (1.0 + avg) / length).abs() < 0.002);
    }
    assert!((vectors[1][EOS] - 1.0).abs() < 1e-5);
  }
}
