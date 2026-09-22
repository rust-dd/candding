//! `scatter_rows` is exercised directly through the `head()` bypass, mirroring `sparse::splade`'s own tests: a
//! `dummy_encoder()` satisfies the struct's `encoder` field without ever running it, so each case controls
//! `weight`, `bias` and the input tensors directly. `from_raw_head` and `load` get their own tests at the bottom,
//! since they are the two places `scatter_rows` cannot reach on its own: the dtype cast, the missing-file error,
//! and — `load_reads_weight_and_bias_from_a_real_archive` alone — reading a real torch archive off disk rather
//! than hand-built tensors.

use candle_core::Device;
use candle_nn::VarMap;
use tempfile::tempdir;

use super::*;
use crate::layers::activation::Activation;
use crate::models::bert::BertConfig;

fn tiny_config() -> BertConfig {
  BertConfig {
    vocab_size: 64,
    hidden_size: 1,
    num_hidden_layers: 0,
    num_attention_heads: 1,
    intermediate_size: 1,
    hidden_act: Activation::Gelu,
    max_position_embeddings: 32,
    type_vocab_size: 1,
    layer_norm_eps: 1e-12,
  }
}

/// `BAAI/bge-m3`'s own `pad_token_id` (1) and `position_embedding_type` ("absolute") — the two fields
/// `XlmRobertaConfig` adds over `BertConfig` — wrapped around whatever `bert` a test builds, so `load` and
/// `from_raw_head` can be driven with the same type `XlmRobertaModel::load` itself takes.
fn xlm_config(bert: BertConfig) -> XlmRobertaConfig {
  XlmRobertaConfig {
    bert,
    pad_token_id: 1,
    position_embedding_type: "absolute".to_string(),
  }
}

/// Never run: every `scatter_rows` test builds `hidden` by hand and skips `M3Sparse::forward`, so this only has
/// to satisfy the struct's `encoder` field.
fn dummy_encoder() -> XlmRobertaModel {
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
  XlmRobertaModel::load(xlm_config(tiny_config()), vb).unwrap()
}

fn head(weight: Tensor, bias: Tensor, vocab_size: usize) -> M3Sparse {
  M3Sparse {
    encoder: dummy_encoder(),
    weight,
    bias,
    vocab_size,
    dropped: DROPPED,
  }
}

/// Duplicates reduce by maximum, not by sum: one token appearing twice is one term. With ids `[5, 5]` and
/// weights `[0.25, 0.75]` the result is one entry `(5, 0.75)`; a sum would give 1.0.
#[test]
fn a_repeated_token_keeps_its_largest_weight() {
  let weight = Tensor::new(&[[1f32]], &Device::Cpu).unwrap();
  let bias = Tensor::new(&[0f32], &Device::Cpu).unwrap();
  let model = head(weight, bias, 64);

  let hidden = Tensor::new(&[[[0.25f32], [0.75]]], &Device::Cpu).unwrap();
  let input_ids = Tensor::from_vec(vec![5u32, 5], (1, 2), &Device::Cpu).unwrap();
  let rows = model.scatter_rows(&hidden, &input_ids, &[2]).unwrap();

  assert_eq!(rows[0].indices, vec![5]);
  assert!(
    (rows[0].values[0] - 0.75).abs() < 1e-6,
    "{:?}",
    rows[0].values
  );
}

/// The reference zeroes `<s>`, `</s>`, `<pad>` and `<unk>` — ids 0, 2, 1, 3 — after the scatter, so a row that
/// contains all four returns only its real tokens.
#[test]
fn the_four_special_ids_are_dropped() {
  let weight = Tensor::new(&[[1f32]], &Device::Cpu).unwrap();
  let bias = Tensor::new(&[0.1f32], &Device::Cpu).unwrap();
  let model = head(weight, bias, 64);

  let hidden = Tensor::new(
    &[[[0.1f32], [0.2], [0.3], [0.4], [0.5], [0.6]]],
    &Device::Cpu,
  )
  .unwrap();
  let input_ids = Tensor::from_vec(vec![0u32, 2, 1, 3, 9, 42], (1, 6), &Device::Cpu).unwrap();
  let rows = model.scatter_rows(&hidden, &input_ids, &[6]).unwrap();

  assert_eq!(rows[0].indices, vec![9, 42]);
  for (got, want) in rows[0].values.iter().zip([0.6f32, 0.7]) {
    assert!((got - want).abs() < 1e-6, "{got} vs {want}");
  }
}

/// A row whose weights are all exactly 0 after `relu` — `bge-m3`'s own `empty` fixture behaves this way,
/// tokenizing to just `<s> </s>` — returns an empty `SparseEmbedding` rather than an error. (`whitespace` does
/// not: through the published `tokenizer.json` it tokenizes to `<s>, 6, </s>`, and id 6 survives with a
/// non-zero weight — see `ExpectedDivergence`.)
#[test]
fn an_all_zero_row_is_an_empty_embedding_not_an_error() {
  let weight = Tensor::new(&[[0f32]], &Device::Cpu).unwrap();
  let bias = Tensor::new(&[0f32], &Device::Cpu).unwrap();
  let model = head(weight, bias, 64);

  let hidden = Tensor::new(&[[[1f32], [2.0]]], &Device::Cpu).unwrap();
  let input_ids = Tensor::from_vec(vec![9u32, 10], (1, 2), &Device::Cpu).unwrap();
  let rows = model.scatter_rows(&hidden, &input_ids, &[2]).unwrap();

  assert!(rows[0].is_empty(), "{:?}", rows[0]);
}

/// `lengths` truncates each row before the fold, so a padded position's id never reaches `from_pairs` — even
/// when that id is not one of the four the reference always drops. Real tokens are `[<s>, 55, </s>]`; the
/// tensor is padded to width 5 with two more positions carrying id 999 and a deliberately large weight, which
/// must not appear in the output.
#[test]
fn padded_positions_never_reach_the_fold() {
  let weight = Tensor::new(&[[1f32]], &Device::Cpu).unwrap();
  let bias = Tensor::new(&[0f32], &Device::Cpu).unwrap();
  let model = head(weight, bias, 64);

  let hidden = Tensor::new(&[[[0.1f32], [0.5], [0.05], [9.0], [9.0]]], &Device::Cpu).unwrap();
  let input_ids = Tensor::from_vec(vec![0u32, 55, 2, 999, 999], (1, 5), &Device::Cpu).unwrap();
  let rows = model.scatter_rows(&hidden, &input_ids, &[3]).unwrap();

  assert_eq!(rows[0].indices, vec![55]);
  assert!(
    (rows[0].values[0] - 0.5).abs() < 1e-6,
    "{:?}",
    rows[0].values
  );
}

/// `vocab_size` never sizes a tensor in `scatter_rows`: the head's own output is `(batch, seq, 1)` and the
/// scatter runs over host pairs, so a vocabulary as large as `BAAI/bge-m3`'s real 250 002 changes nothing about
/// what gets allocated. This does not measure peak memory — a `(batch, seq, vocab)` tensor at this width and 256
/// positions is `1 × 256 × 250 002 × 4 = 256 002 048` bytes (244.14 MiB) and would also fit on this machine, so
/// completing quickly is necessary but not sufficient. The actual proof is `scatter_rows`'s own source: no
/// `Tensor::zeros`, reshape or matmul in it ever takes `vocab_size` as a dimension. Ids 0..256 cover all four
/// dropped ids once each; the rest are distinct and positive.
#[test]
fn vocab_size_never_sizes_a_tensor() {
  let weight = Tensor::new(&[[1f32]], &Device::Cpu).unwrap();
  let bias = Tensor::new(&[0f32], &Device::Cpu).unwrap();
  let model = head(weight, bias, 250_002);

  let seq = 256;
  let hidden = Tensor::from_vec(vec![0.5f32; seq], (1, seq, 1), &Device::Cpu).unwrap();
  let ids: Vec<u32> = (0..seq as u32).collect();
  let input_ids = Tensor::from_vec(ids, (1, seq), &Device::Cpu).unwrap();
  let rows = model.scatter_rows(&hidden, &input_ids, &[seq]).unwrap();

  assert_eq!(rows[0].len(), seq - 4);
}

/// `load` errors by name when `sparse_linear.pt` is absent, rather than silently building an unusable head — the
/// failure FlagEmbedding's own loader hides behind an info-level log and a randomly initialized head
/// (`runner.py:90-97`).
#[test]
fn a_missing_sparse_linear_file_is_a_named_load_error() {
  let dir = tempdir().unwrap();
  let missing = dir.path().join("sparse_linear.pt");
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);

  let err = M3Sparse::load(xlm_config(tiny_config()), vb, &missing).unwrap_err();
  assert!(
    matches!(err, CanddingError::MissingFile(ref p) if p == &missing),
    "{err}"
  );
  assert!(err.to_string().contains("sparse_linear.pt"), "{err}");
}

/// `load`'s success path — opening `sparse_linear.pt` through `PthTensors::new` and reading `weight`/`bias` out
/// of it by name — had the identical gap `M3Colbert::load`'s own pickle-reading path had before
/// `linear_head.bin` (`tests/fixtures/pickle/`, generated by `scripts/pickle_fixture.py`) existed:
/// `a_missing_sparse_linear_file_is_a_named_load_error` above only reaches the guard ahead of the read, and
/// `the_head_is_cast_from_f16_to_the_runs_dtype` below drives `from_raw_head` with hand-built tensors, never a
/// real file. This head has no conditional analogue to `M3Colbert`'s `projection_bias` guard — `bias` here is
/// always read, never `Option` — so proving `load` decodes a real archive's exact values and hands back a
/// working model is the whole gap, not half of one; `linear_head.bin`'s own `(1, 4)`/`(1,)` shape matches
/// `sparse_linear.pt`'s real `Linear(1024, 1)` family (one output column) rather than `colbert_linear.pt`'s own
/// square one, and both loaders read it by the same two names, so one archive serves both modules' tests.
#[test]
fn load_reads_weight_and_bias_from_a_real_archive() {
  let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
    .join("tests")
    .join("fixtures")
    .join("pickle")
    .join("linear_head.bin");
  let config = xlm_config(BertConfig {
    hidden_size: 4,
    ..tiny_config()
  });
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
  let model = M3Sparse::load(config, vb, &fixture).unwrap();

  assert_eq!(
    model
      .weight
      .to_dtype(DType::F32)
      .unwrap()
      .to_vec2::<f32>()
      .unwrap(),
    vec![vec![1.5f32, -2.0, 0.5, 0.25]]
  );
  assert_eq!(
    model
      .bias
      .to_dtype(DType::F32)
      .unwrap()
      .to_vec1::<f32>()
      .unwrap(),
    vec![0.75f32]
  );

  let input_ids = Tensor::from_vec(vec![4u32, 5, 6, 7], (1, 4), &Device::Cpu).unwrap();
  let attention_mask = Tensor::from_vec(vec![1u32; 4], (1, 4), &Device::Cpu).unwrap();
  let token_type_ids = input_ids.zeros_like().unwrap();
  let input = EncoderInput {
    input_ids: &input_ids,
    attention_mask: &attention_mask,
    token_type_ids: &token_type_ids,
    lengths: &[4],
  };
  model.forward(&input).unwrap();
}

/// `from_raw_head` (which `load` calls right after reading `sparse_linear.pt`) casts `weight` and `bias` to the
/// run's own dtype before either ever reaches `forward`. Both start at f16 here, matching what the pickle reader
/// hands `load` off disk; if that cast were skipped, `forward`'s `Linear::forward` would matmul an f32 hidden
/// state against an f16 weight and fail with candle's own dtype-mismatch error instead of returning a vector.
#[test]
fn the_head_is_cast_from_f16_to_the_runs_dtype() {
  let weight = Tensor::new(&[[0.5f32, -0.25, 0.1, 0.2]], &Device::Cpu)
    .unwrap()
    .to_dtype(DType::F16)
    .unwrap();
  let bias = Tensor::new(&[0.1f32], &Device::Cpu)
    .unwrap()
    .to_dtype(DType::F16)
    .unwrap();
  assert_eq!(weight.dtype(), DType::F16);

  let config = xlm_config(BertConfig {
    hidden_size: 4,
    ..tiny_config()
  });
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
  let model = M3Sparse::from_raw_head(config, vb, weight, bias).unwrap();
  assert_eq!(model.weight.dtype(), DType::F32);
  assert_eq!(model.bias.dtype(), DType::F32);

  let input_ids = Tensor::from_vec(vec![4u32, 5, 6, 7], (1, 4), &Device::Cpu).unwrap();
  let attention_mask = Tensor::from_vec(vec![1u32; 4], (1, 4), &Device::Cpu).unwrap();
  let token_type_ids = input_ids.zeros_like().unwrap();
  let input = EncoderInput {
    input_ids: &input_ids,
    attention_mask: &attention_mask,
    token_type_ids: &token_type_ids,
    lengths: &[4],
  };
  model.forward(&input).unwrap();
}
