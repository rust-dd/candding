//! `StanfordColbert::load`'s own tests: reading `linear.weight`/`linear.bias` through a real `VarBuilder`,
//! including what happens when the registry's own numbers disagree with the checkpoint's own tensors. Split out
//! of `mod.rs` once its own growth (row-selection tests plus these) pushed that file toward the house 300-line
//! cap; `tensor_map`/`conventions` live here rather than there since nothing outside this file needs either.

use std::collections::HashMap;

use super::*;

/// `StanfordColbert::load`'s own `MultiVectorConventions` for every test in this file, which all build a real
/// `hidden_size`-`4` config through it: `keeps_cls_row` varies by call, `projection_in: 4` matches
/// `tiny_config(4)`'s own hidden size (the only value `load`'s own guard would reject), and `projection_out`
/// mirrors whatever `out_features` the call site's own tensor map carries.
fn conventions(keeps_cls_row: bool, projection_out: usize) -> MultiVectorConventions {
  MultiVectorConventions {
    keeps_cls_row,
    projection_in: 4,
    projection_out,
    projection_bias: false,
    normalize: true,
    attends_to_mask_tokens: false,
    position_scheme: None,
  }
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
  let model =
    StanfordColbert::load(tiny_config(4), vb, HashSet::new(), conventions(true, 3)).unwrap();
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
  match StanfordColbert::load(tiny_config(4), vb, HashSet::new(), conventions(true, 5)) {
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
  match StanfordColbert::load(tiny_config(4), vb, HashSet::new(), conventions(true, 3)) {
    Ok(_) => panic!("a missing root linear.weight must be refused"),
    Err(err) => assert!(
      matches!(err, crate::error::CanddingError::Candle(_)),
      "{err}"
    ),
  }
}

/// `.superpowers/sdd/phase-4b-review.md`, I3, at the load-path level — the same gap the review found for
/// `attends_to_mask_tokens` on `jina_colbert::JinaColbert::load`, checked here for this struct's own copy: `load`
/// stores `conventions.keeps_cls_row`/`normalize` on the struct, but no test in this file read either back —
/// every other test here only ever checks `model.dim()`. Built with both flipped away from this file's own
/// `conventions` helper default (`normalize: true`), so a `load` that hardcoded either to its old default fails
/// this exact assertion.
#[test]
fn load_carries_keeps_cls_row_and_normalize_onto_the_struct() {
  let tensors = tensor_map(4, 3);
  let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
  let mut wanted = conventions(false, 3);
  wanted.normalize = false;
  let model = StanfordColbert::load(tiny_config(4), vb, HashSet::new(), wanted).unwrap();
  assert!(
    !model.keeps_cls_row,
    "keeps_cls_row must carry through load"
  );
  assert!(!model.normalize, "normalize must carry through load");
}

/// `conventions.projection_bias` decides whether `load` even attempts to read `linear.bias`, not just whether
/// the struct ends up with one (`.superpowers/sdd/phase-4a-review.md`, I1): `false` against a tensor map with no
/// `linear.bias` at all (the shape both checkpoints registered today actually publish) succeeds, and `true`
/// against the identical map fails loudly instead of silently building a bias-free `Linear` anyway.
#[test]
fn projection_bias_gates_whether_linear_bias_is_read() {
  let tensors = tensor_map(4, 3);
  let vb = VarBuilder::from_tensors(tensors.clone(), DType::F32, &Device::Cpu);
  assert!(
    StanfordColbert::load(tiny_config(4), vb, HashSet::new(), conventions(true, 3)).is_ok(),
    "projection_bias:false must not try to read a linear.bias that is not there"
  );
  let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
  let mut wants_bias = conventions(true, 3);
  wants_bias.projection_bias = true;
  match StanfordColbert::load(tiny_config(4), vb, HashSet::new(), wants_bias) {
    Ok(_) => panic!("projection_bias:true must fail when linear.bias is not published"),
    Err(err) => assert!(
      matches!(err, crate::error::CanddingError::Candle(_)),
      "{err}"
    ),
  }
}
