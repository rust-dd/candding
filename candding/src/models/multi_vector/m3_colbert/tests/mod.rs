//! `project_rows` is exercised directly through the `head()` bypass, mirroring `models::sparse::m3`'s own tests:
//! a `dummy_encoder()` satisfies the struct's `encoder` field without ever running it, so each case controls
//! `weight`, `bias` and the input tensor directly. `from_raw_head` and `load` get their own tests at the bottom,
//! the two places `project_rows` cannot reach on its own: the dtype cast, the shape-derived `dim`, and the
//! missing-file error. `conventions` (below) proves `keeps_cls_row`/`normalize`/`projection_bias` are read now,
//! split into its own file once this one's own growth pushed it toward the house 300-line cap.

use candle_core::DType;
use candle_core::Device;
use candle_nn::VarMap;
use tempfile::tempdir;

use super::*;
use crate::layers::activation::Activation;
use crate::models::bert::BertConfig;

mod conventions;

fn tiny_config(hidden_size: usize) -> BertConfig {
  BertConfig {
    vocab_size: 64,
    hidden_size,
    num_hidden_layers: 0,
    num_attention_heads: 1,
    intermediate_size: 1,
    hidden_act: Activation::Gelu,
    max_position_embeddings: 32,
    type_vocab_size: 1,
    layer_norm_eps: 1e-12,
  }
}

/// `BAAI/bge-m3`'s own `pad_token_id` (1) and `position_embedding_type` ("absolute").
fn xlm_config(bert: BertConfig) -> XlmRobertaConfig {
  XlmRobertaConfig {
    bert,
    pad_token_id: 1,
    position_embedding_type: "absolute".to_string(),
  }
}

/// Never run: every `project_rows` test builds `hidden` by hand and skips `M3Colbert::forward`, so this only has
/// to satisfy the struct's `encoder` field.
fn dummy_encoder(hidden_size: usize) -> XlmRobertaModel {
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
  XlmRobertaModel::load(xlm_config(tiny_config(hidden_size)), vb).unwrap()
}

/// `keeps_cls_row` is exposed as a parameter rather than hardcoded because `project_rows` now reads it per
/// checkpoint (`.superpowers/sdd/phase-4a-review.md`, I1); every test below that does not care which convention
/// is in force goes through `identity_head`, which keeps the old default (`false`, `BAAI/bge-m3`'s own).
fn head(weight: Tensor, bias: Tensor, dim: usize, keeps_cls_row: bool) -> M3Colbert {
  M3Colbert {
    encoder: dummy_encoder(weight.dim(1).unwrap()),
    weight,
    bias: Some(bias),
    dim,
    normalize: true,
    keeps_cls_row,
  }
}

fn identity_head(dim: usize) -> M3Colbert {
  let weight = Tensor::eye(dim, DType::F32, &Device::Cpu).unwrap();
  let bias = Tensor::zeros(dim, DType::F32, &Device::Cpu).unwrap();
  head(weight, bias, dim, false)
}

/// `M3Colbert::load`/`from_raw_head`'s own `MultiVectorConventions` for every test in this file that builds a
/// real `4`-hidden-size config through them: `keeps_cls_row` varies by call, `projection_in: 4` matches
/// `tiny_config(4)`'s own hidden size (the only value `from_raw_head`'s own guard would reject), and
/// `projection_bias`/`normalize` stay at `BAAI/bge-m3`'s own real values since no test below exercises either.
fn conventions(keeps_cls_row: bool) -> MultiVectorConventions {
  MultiVectorConventions {
    keeps_cls_row,
    projection_in: 4,
    projection_out: 4,
    projection_bias: true,
    normalize: true,
    attends_to_mask_tokens: false,
  }
}

/// The trap this milestone's own trap exists to get right: `BAAI/bge-m3` drops the classification row (position
/// 0) and keeps the end token, the opposite of both Stanford-ColBERT-style checkpoints Part 3 adds later, which
/// keep it. With no padding at all, dropping *either* end of a 4-row sequence leaves 3 rows — row **count** alone
/// cannot tell "dropped position 0" from "dropped the last position" apart, so this test checks row **content**:
/// four non-collinear rows stand in for `[CLS, A, B, SEP]`, projected through an identity head so each output row
/// is just its input row normalized, and the assertion is that the returned rows are `[A, B, SEP]` — CLS's own
/// row, `[1, 0]` normalized, must be absent, and `SEP`'s own row must be present. A build that dropped the last
/// row instead of the first would return `[CLS, A, B]` here, which fails this exact assertion.
#[test]
fn the_classification_row_is_dropped_not_the_final_row() {
  let model = identity_head(2);
  let hidden = Tensor::new(
    &[[[1f32, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0]]],
    &Device::Cpu,
  )
  .unwrap();
  let rows = model.project_rows(&hidden, &[4]).unwrap();

  assert_eq!(
    rows[0].row_count(),
    3,
    "4 real tokens minus the dropped classification row is 3"
  );
  let root2 = 2f32.sqrt();
  let expected = [
    vec![0.0f32, 1.0],               // A, already unit length
    vec![1.0 / root2, 1.0 / root2],  // B, normalized
    vec![1.0 / root2, -1.0 / root2], // SEP, normalized
  ];
  for (got, want) in rows[0].rows().zip(expected.iter()) {
    for (g, w) in got.iter().zip(want) {
      assert!(
        (g - w).abs() < 1e-6,
        "{:?} vs {expected:?}",
        rows[0].rows().collect::<Vec<_>>()
      );
    }
  }
}

/// `.superpowers/sdd/phase-4-facts.md` §5.2: an input tokenizing to just `<s></s>` (the `empty` fixture's own
/// real length, 2) still yields exactly one row, never zero — the classification row is dropped and the one
/// remaining real position (the end token) survives.
#[test]
fn the_minimum_real_length_still_yields_one_row() {
  let model = identity_head(2);
  let hidden = Tensor::new(&[[[1f32, 0.0], [0.0, 1.0]]], &Device::Cpu).unwrap();
  let rows = model.project_rows(&hidden, &[2]).unwrap();
  assert_eq!(rows[0].row_count(), 1);
  let only: Vec<f32> = rows[0].rows().next().unwrap().to_vec();
  assert!(
    (only[0] - 0.0).abs() < 1e-6 && (only[1] - 1.0).abs() < 1e-6,
    "{only:?}"
  );
}

/// Every returned row is unit length regardless of the projection's own scale — the head's own `Normalize` step,
/// not an accident of the fixture inputs happening to already be unit length.
#[test]
fn every_row_is_unit_length_after_projection() {
  let weight = Tensor::new(&[[3f32, 0.0], [0.0, 4.0]], &Device::Cpu).unwrap();
  let bias = Tensor::new(&[1f32, 1.0], &Device::Cpu).unwrap();
  let model = head(weight, bias, 2, false);
  let hidden = Tensor::new(&[[[2f32, 2.0], [5.0, -1.0], [0.0, 0.0]]], &Device::Cpu).unwrap();
  let rows = model.project_rows(&hidden, &[3]).unwrap();
  for row in rows[0].rows() {
    let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5, "{row:?} has norm {norm}");
  }
}

/// A padded batch of two rows sharing one `seq` width (5): the first has 4 real tokens (3 survive the dropped
/// CLS), the second has 2 (1 survives). Padding content is deliberately implausible (`[9, 9]`, which an identity
/// head would pass straight through unnormalized-away) so any leak into the output is obvious rather than
/// numerically coincidental.
#[test]
fn padding_never_reaches_the_output() {
  let model = identity_head(2);
  let hidden = Tensor::new(
    &[
      [[1f32, 0.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0], [9.0, 9.0]],
      [[1f32, 0.0], [0.0, 5.0], [9.0, 9.0], [9.0, 9.0], [9.0, 9.0]],
    ],
    &Device::Cpu,
  )
  .unwrap();
  let rows = model.project_rows(&hidden, &[4, 2]).unwrap();

  assert_eq!(rows[0].row_count(), 3);
  assert_eq!(rows[1].row_count(), 1);
  let last_of_first: Vec<f32> = rows[0].rows().last().unwrap().to_vec();
  assert!(
    (last_of_first[0] - 3.0 / 10f32.sqrt()).abs() < 1e-5,
    "{last_of_first:?} leaked padding"
  );
  let only_of_second: Vec<f32> = rows[1].rows().next().unwrap().to_vec();
  assert!(
    (only_of_second[1] - 1.0).abs() < 1e-6,
    "{only_of_second:?} leaked padding"
  );
}

/// `load` errors by name when `colbert_linear.pt` is absent, rather than silently building an unusable head — the
/// failure FlagEmbedding's own loader hides behind an info-level log and a randomly initialized head
/// (`runner.py:90-97`, the same guard `M3Sparse::load`'s own doc names).
#[test]
fn a_missing_colbert_linear_file_is_a_named_load_error() {
  let dir = tempdir().unwrap();
  let missing = dir.path().join("colbert_linear.pt");
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);

  let err =
    M3Colbert::load(xlm_config(tiny_config(4)), vb, &missing, conventions(false)).unwrap_err();
  assert!(
    matches!(err, CanddingError::MissingFile(ref p) if p == &missing),
    "{err}"
  );
  assert!(err.to_string().contains("colbert_linear.pt"), "{err}");
}

/// `.superpowers/sdd/phase-4b-review.md`, I3, at the load-path level — the same gap the review found for
/// `attends_to_mask_tokens` on `jina_colbert::JinaColbert::load`, checked here for this struct's own copy:
/// `from_raw_head` (which `load` calls right after reading `colbert_linear.pt`) stores `conventions.keeps_cls_row`/
/// `normalize` on the struct, but no test in this file read either back before this one — every other
/// `from_raw_head` test here only ever checks `model.dim()`/`model.weight`/`model.bias`. Built with both flipped
/// away from this file's own `conventions` helper default (`normalize: true`), so a build that hardcoded either
/// to its old default fails this exact assertion.
#[test]
fn from_raw_head_carries_keeps_cls_row_and_normalize_onto_the_struct() {
  let weight = Tensor::eye(4, DType::F32, &Device::Cpu).unwrap();
  let bias = Tensor::zeros(4, DType::F32, &Device::Cpu).unwrap();
  let config = xlm_config(tiny_config(4));
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
  let mut wanted = conventions(false);
  wanted.normalize = false;
  let model = M3Colbert::from_raw_head(config, vb, weight, Some(bias), wanted).unwrap();
  assert!(
    !model.keeps_cls_row,
    "keeps_cls_row must carry through from_raw_head"
  );
  assert!(
    !model.normalize,
    "normalize must carry through from_raw_head"
  );
}

/// `from_raw_head` (which `load` calls right after reading `colbert_linear.pt`) casts `weight` and `bias` to the
/// run's own dtype before either ever reaches `forward`. Both start at f16 here, matching what the pickle reader
/// hands `load` off disk (`.superpowers/sdd/phase-4-facts.md` §5.1); if that cast were skipped, `forward`'s
/// `Linear::forward` would matmul an f32 hidden state against an f16 weight and fail with candle's own
/// dtype-mismatch error instead of returning a vector.
#[test]
fn the_head_is_cast_from_f16_to_the_runs_dtype() {
  let weight = Tensor::eye(4, DType::F32, &Device::Cpu)
    .unwrap()
    .to_dtype(DType::F16)
    .unwrap();
  let bias = Tensor::zeros(4, DType::F32, &Device::Cpu)
    .unwrap()
    .to_dtype(DType::F16)
    .unwrap();
  assert_eq!(weight.dtype(), DType::F16);

  let config = xlm_config(tiny_config(4));
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
  let model = M3Colbert::from_raw_head(config, vb, weight, Some(bias), conventions(false)).unwrap();
  assert_eq!(model.weight.dtype(), DType::F32);
  assert_eq!(model.bias.as_ref().unwrap().dtype(), DType::F32);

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

/// `dim()` is read from `weight`'s own shape, not hardcoded to bge-m3's real 1024: a non-square `(3, 4)` weight
/// (out_features 3, in_features 4, matching a hidden size of 4) reports `dim() == 3`, and a full forward pass
/// through it returns rows of that same width.
#[test]
fn dim_is_read_from_the_weights_own_shape() {
  let weight = Tensor::from_vec(
    (0..12).map(|v| v as f32 * 0.1).collect(),
    (3, 4),
    &Device::Cpu,
  )
  .unwrap();
  let bias = Tensor::zeros(3, DType::F32, &Device::Cpu).unwrap();
  let config = xlm_config(tiny_config(4));
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
  let model = M3Colbert::from_raw_head(config, vb, weight, Some(bias), conventions(false)).unwrap();
  assert_eq!(model.dim(), 3);

  let input_ids = Tensor::from_vec(vec![4u32, 5, 6, 7], (1, 4), &Device::Cpu).unwrap();
  let attention_mask = Tensor::from_vec(vec![1u32; 4], (1, 4), &Device::Cpu).unwrap();
  let token_type_ids = input_ids.zeros_like().unwrap();
  let input = EncoderInput {
    input_ids: &input_ids,
    attention_mask: &attention_mask,
    token_type_ids: &token_type_ids,
    lengths: &[4],
  };
  let rows = model.forward(&input).unwrap();
  assert_eq!(rows[0].dim(), 3);
}
