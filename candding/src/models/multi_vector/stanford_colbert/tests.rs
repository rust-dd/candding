//! `select_document_rows`/`select_query_rows` are exercised directly, mirroring `models::multi_vector::
//! m3_colbert`'s own tests: a `dummy_encoder()` satisfies the struct's `encoder` field without ever running it, so
//! each case controls `weight`, `punctuation_ids` and the input tensor directly. `load` gets its own tests at the
//! bottom, for the one thing the row-selection tests cannot reach: reading `linear.weight` through a real
//! `VarBuilder`, including what happens when it disagrees with the registry's own numbers.

use std::collections::HashMap;
use std::collections::HashSet;

use candle_core::DType;
use candle_core::Device;
use candle_nn::VarMap;

use super::*;
use crate::layers::activation::Activation;

fn tiny_config(hidden_size: usize) -> BertConfig {
  BertConfig {
    vocab_size: 64,
    hidden_size,
    num_hidden_layers: 0,
    num_attention_heads: 1,
    intermediate_size: 1,
    hidden_act: Activation::Gelu,
    max_position_embeddings: 32,
    type_vocab_size: 2,
    layer_norm_eps: 1e-12,
  }
}

/// Never run: every row-selection test builds `hidden` by hand and calls `select_document_rows`/
/// `select_query_rows` directly, so this only has to satisfy the struct's `encoder` field.
fn dummy_encoder(hidden_size: usize) -> BertModel {
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
  BertModel::load(tiny_config(hidden_size), vb).unwrap()
}

fn head(weight: Tensor, punctuation_ids: HashSet<u32>, dim: usize) -> StanfordColbert {
  StanfordColbert {
    encoder: dummy_encoder(weight.dim(1).unwrap()),
    weight,
    punctuation_ids,
    dim,
  }
}

fn identity_head(dim: usize, punctuation_ids: HashSet<u32>) -> StanfordColbert {
  let weight = Tensor::eye(dim, DType::F32, &Device::Cpu).unwrap();
  head(weight, punctuation_ids, dim)
}

/// The trap this milestone's own brief names directly: `colbert-ir/colbertv2.0` and `answerdotai/
/// answerai-colbert-small-v1` **keep** the classification row, the opposite of `m3_colbert::M3Colbert`. With no
/// padding at all, keeping or dropping either end of a 4-row sequence still leaves *some* count of rows — row
/// **count** alone cannot prove which end survived, so this checks row **content**: four non-collinear rows
/// stand in for `[CLS, marker, real, SEP]`, projected through an identity head so each output row is just its
/// input row, and the assertion is that all four rows come back in order, CLS included. A build that dropped
/// position 0 (`m3_colbert::M3Colbert`'s own convention) would return only the last three here.
#[test]
fn the_classification_row_is_kept_not_dropped() {
  let model = identity_head(2, HashSet::new());
  let hidden = Tensor::new(
    &[[[1f32, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0]]],
    &Device::Cpu,
  )
  .unwrap();
  let ids = vec![vec![2u32, 16, 4, 3]];
  let rows = model.select_document_rows(&hidden, &ids, &[4]).unwrap();
  assert_eq!(rows[0].row_count(), 4, "all four positions survive");
  let root2 = 2f32.sqrt();
  let expected = [
    vec![1.0f32, 0.0],               // CLS, kept
    vec![0.0, 1.0],                  // marker
    vec![1.0 / root2, 1.0 / root2],  // real content
    vec![1.0 / root2, -1.0 / root2], // SEP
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

/// Padding positions (beyond each row's own real length) never reach the output, the same guarantee
/// `m3_colbert::M3Colbert`'s own `padding_never_reaches_the_output` proves for its head. A padded batch of two:
/// the first row has 4 real tokens, the second 2; padding content is deliberately implausible (`[9, 9]`) so any
/// leak is obvious rather than numerically coincidental.
#[test]
fn padding_never_reaches_the_output() {
  let model = identity_head(2, HashSet::new());
  let hidden = Tensor::new(
    &[
      [[1f32, 0.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0], [9.0, 9.0]],
      [[1f32, 0.0], [0.0, 5.0], [9.0, 9.0], [9.0, 9.0], [9.0, 9.0]],
    ],
    &Device::Cpu,
  )
  .unwrap();
  let ids = vec![vec![2u32, 5, 5, 5, 0], vec![2u32, 5, 0, 0, 0]];
  let rows = model.select_document_rows(&hidden, &ids, &[4, 2]).unwrap();

  assert_eq!(rows[0].row_count(), 4);
  assert_eq!(rows[1].row_count(), 2);
  let last_of_first: Vec<f32> = rows[0].rows().last().unwrap().to_vec();
  assert!(
    (last_of_first[0] - 3.0 / 10f32.sqrt()).abs() < 1e-5,
    "{last_of_first:?} leaked padding"
  );
  let last_of_second: Vec<f32> = rows[1].rows().last().unwrap().to_vec();
  assert!(
    (last_of_second[1] - 1.0).abs() < 1e-6,
    "{last_of_second:?} leaked padding"
  );
}

/// The second, independent trap this milestone's own brief names: the punctuation skiplist removes rows by a
/// **masked gather**, not a truncation — a dropped position is not necessarily a prefix or a suffix, and a port
/// that only trims contiguous ends would agree with the reference on this exact case only by accident. Five
/// positions stand in for `[CLS, marker, word, PUNCT, SEP]` — the punctuation token sits in the *middle*, with a
/// real row on either side of it — and `punctuation_ids` names position 3's own id. A prefix- or suffix-truncate
/// could not produce the expected result: it would have to drop either `[CLS, marker, word]` (a prefix) or
/// `[PUNCT, SEP]` (a suffix) to reach four rows some other way, neither of which is what is asserted here.
#[test]
fn punctuation_is_dropped_by_a_gather_not_a_truncation() {
  let punctuation_token_id = 99u32;
  let mut punctuation_ids = HashSet::new();
  punctuation_ids.insert(punctuation_token_id);
  let model = identity_head(2, punctuation_ids);
  let hidden = Tensor::new(
    &[[[1f32, 0.0], [0.0, 1.0], [1.0, 1.0], [5.0, 5.0], [1.0, -1.0]]],
    &Device::Cpu,
  )
  .unwrap();
  let ids = vec![vec![2u32, 16, 4, punctuation_token_id, 3]];
  let rows = model.select_document_rows(&hidden, &ids, &[5]).unwrap();

  assert_eq!(
    rows[0].row_count(),
    4,
    "one of five positions is punctuation and must be dropped"
  );
  let root2 = 2f32.sqrt();
  let expected_without_the_middle_row = [
    vec![1.0f32, 0.0],
    vec![0.0, 1.0],
    vec![1.0 / root2, 1.0 / root2],
    vec![1.0 / root2, -1.0 / root2],
  ];
  for (got, want) in rows[0].rows().zip(expected_without_the_middle_row.iter()) {
    for (g, w) in got.iter().zip(want) {
      assert!(
        (g - w).abs() < 1e-6,
        "the surviving rows must skip exactly the punctuation position, not a contiguous end: {:?}",
        rows[0].rows().collect::<Vec<_>>()
      );
    }
  }
}

/// `select_query_rows` takes no `lengths` and no `ids` at all — by construction it cannot trim anything, which is
/// the point: `colbert-ir/colbertv2.0` and `answerdotai/answerai-colbert-small-v1` both keep every position of a
/// query, `[MASK]`-expansion rows included (`.superpowers/sdd/phase-4-facts.md` §1.2). A row here that would look
/// like "padding" to `select_document_rows` (implausible, repeated content) survives unchanged.
#[test]
fn forward_query_keeps_every_row_unconditionally() {
  let model = identity_head(2, {
    let mut set = HashSet::new();
    set.insert(99u32);
    set
  });
  let hidden = Tensor::new(
    &[[[1f32, 0.0], [0.0, 1.0], [9.0, 9.0], [9.0, 9.0]]],
    &Device::Cpu,
  )
  .unwrap();
  let rows = model.select_query_rows(&hidden).unwrap();
  assert_eq!(
    rows[0].row_count(),
    4,
    "every position survives, including the ones that would read as padding elsewhere"
  );
}

/// Every returned row is unit length regardless of the projection's own scale — the head's own normalization
/// step, not an accident of the fixture inputs happening to already be unit length.
#[test]
fn every_row_is_unit_length_after_projection() {
  let weight = Tensor::new(&[[3f32, 0.0], [0.0, 4.0]], &Device::Cpu).unwrap();
  let model = head(weight, HashSet::new(), 2);
  // No row here is all-zero: unlike `m3_colbert::M3Colbert`'s own version of this test, this head has no bias
  // to shift a zero row away from zero, and a genuinely zero row cannot become unit length by normalizing.
  let hidden = Tensor::new(&[[[2f32, 2.0], [5.0, -1.0], [1.0, -3.0]]], &Device::Cpu).unwrap();
  let ids = vec![vec![2u32, 5, 3]];
  let rows = model.select_document_rows(&hidden, &ids, &[3]).unwrap();
  for row in rows[0].rows() {
    let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5, "{row:?} has norm {norm}");
  }
}

/// `dim()` is read from `weight`'s own shape, not hardcoded to either checkpoint's real 128 or 96: a non-square
/// `(3, 4)` weight (out_features 3, in_features 4) reports `dim() == 3` and a real forward pass through it
/// returns rows of that same width.
#[test]
fn dim_is_read_from_the_weights_own_shape() {
  let weight = Tensor::from_vec(
    (0..12).map(|v| v as f32 * 0.1).collect(),
    (3, 4),
    &Device::Cpu,
  )
  .unwrap();
  let model = head(weight, HashSet::new(), 3);
  assert_eq!(model.dim(), 3);
  let hidden = Tensor::new(&[[[1f32, 0.0, 0.0, 0.0]]], &Device::Cpu).unwrap();
  let rows = model.select_query_rows(&hidden).unwrap();
  assert_eq!(rows[0].dim(), 3);
}

fn tensor_map(hidden_size: usize, out_features: usize) -> HashMap<String, Tensor> {
  let mut tensors = HashMap::new();
  tensors.insert(
    "linear.weight".to_string(),
    Tensor::zeros((out_features, hidden_size), DType::F32, &Device::Cpu).unwrap(),
  );
  tensors.insert(
    "embeddings.word_embeddings.weight".to_string(),
    Tensor::zeros((64, hidden_size), DType::F32, &Device::Cpu).unwrap(),
  );
  tensors.insert(
    "embeddings.position_embeddings.weight".to_string(),
    Tensor::zeros((32, hidden_size), DType::F32, &Device::Cpu).unwrap(),
  );
  tensors.insert(
    "embeddings.token_type_embeddings.weight".to_string(),
    Tensor::zeros((2, hidden_size), DType::F32, &Device::Cpu).unwrap(),
  );
  tensors.insert(
    "embeddings.LayerNorm.weight".to_string(),
    Tensor::ones(hidden_size, DType::F32, &Device::Cpu).unwrap(),
  );
  tensors.insert(
    "embeddings.LayerNorm.bias".to_string(),
    Tensor::zeros(hidden_size, DType::F32, &Device::Cpu).unwrap(),
  );
  tensors
}

/// `load` reads `linear.weight` through the same `VarBuilder` the encoder loads from — a real `VarBuilder::
/// from_tensors` here, unlike the row-selection tests' `VarMap`-backed dummy, since a `VarMap` auto-creates a
/// missing tensor rather than erroring and so cannot prove this shape check fires at all.
#[test]
fn load_reads_the_real_root_linear_weight_and_its_shape() {
  let tensors = tensor_map(4, 3);
  let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
  let model = StanfordColbert::load(tiny_config(4), vb, HashSet::new(), 3).unwrap();
  assert_eq!(model.dim(), 3);
}

/// A registry entry whose `projection_out` disagrees with the checkpoint's own published `linear.weight` shape
/// must fail loudly at load, not silently build a `Linear` of the wrong width — `VarBuilder::get`'s own shape
/// check, exercised here rather than merely trusted.
#[test]
fn a_projection_out_that_disagrees_with_the_real_tensor_shape_is_refused() {
  let tensors = tensor_map(4, 3);
  let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
  // `StanfordColbert` carries a `BertModel` it does not derive `Debug` for, so `.unwrap_err()` (which needs
  // `Debug` on the `Ok` type too) is not available here; matching the `Result` by hand avoids that bound.
  match StanfordColbert::load(tiny_config(4), vb, HashSet::new(), 5) {
    Ok(_) => panic!("a projection_out that disagrees with the real tensor shape must be refused"),
    Err(err) => assert!(
      matches!(err, crate::error::CanddingError::Candle(_)),
      "{err}"
    ),
  }
}

/// A checkpoint that publishes no root `linear.weight` at all (an incomplete or wrong snapshot) is refused the
/// same way, not silently built from a zero-initialized `VarMap` fallback.
#[test]
fn a_missing_root_linear_weight_is_refused() {
  let mut tensors = tensor_map(4, 3);
  tensors.remove("linear.weight");
  let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
  match StanfordColbert::load(tiny_config(4), vb, HashSet::new(), 3) {
    Ok(_) => panic!("a missing root linear.weight must be refused"),
    Err(err) => assert!(
      matches!(err, crate::error::CanddingError::Candle(_)),
      "{err}"
    ),
  }
}
