//! The three block shapes: that each loads from its header alone, and that every tensor the variants add is
//! actually reached. The two mistakes that had no unit guard at all were the split shape's gated half, now pinned
//! by `mlp.rs`'s `the_split_block_gates_the_other_half`, and the tensor its feed-forward consumes, pinned here;
//! neither is left to the golden run any more.

use super::*;

/// All three published block shapes load from the header alone and produce the same output shape. The probe is
/// the only thing that tells them apart: their configs differ only in which implementation repository `auto_map`
/// names, and candding never reads `auto_map`.
#[test]
fn every_block_shape_loads_from_the_header() {
  for (qk, split) in [(false, false), (true, false), (true, true)] {
    let varmap = VarMap::new();
    let model = tiny_model_with(&varmap, qk, split);
    let out = run(&model, &[vec![3, 5, 7, 9]]);
    assert_eq!(
      (out.len(), out[0].len(), out[0][0].len()),
      (1, 4, 16),
      "qk_norm={qk} split_norms={split}"
    );
  }
}

/// Both of `base-code`'s extra norms are load-bearing, and both mistakes are silent: the layer computes, the
/// shapes agree and the tensors are read either way, so only the output moves. What each one costs against the
/// reference is not stated, because no such run has been made. Zeroing a norm's weight collapses its output onto
/// its bias, so a norm that is reached moves the result and one that is skipped does not.
#[test]
fn both_split_norms_reach_the_output() {
  for name in ["layer_norm_1", "layer_norm_2"] {
    let mut varmap = VarMap::new();
    let model = tiny_model_with(&varmap, true, true);
    let rows = [vec![3u32, 5, 7, 9]];
    let before = run(&model, &rows);
    varmap
      .set_one(
        format!("encoder.layer.0.{name}.weight"),
        Tensor::zeros(16, DType::F32, &Device::Cpu).unwrap(),
      )
      .unwrap();
    assert!(
      max_shift(&run(&model, &rows), &before) > 1e-3,
      "{name} is loaded and never applied"
    );
  }
}

/// The QK norms are reached too, and only where the header says so: zeroing `layer_norm_q` moves a QK-norm
/// model's output and a base-shape model has no such tensor to zero.
#[test]
fn the_qk_norm_reaches_the_scores_only_where_the_header_has_it() {
  let mut varmap = VarMap::new();
  let model = tiny_model_with(&varmap, true, false);
  let rows = [vec![3u32, 5, 7, 9]];
  let before = run(&model, &rows);
  varmap
    .set_one(
      "encoder.layer.0.attention.self.layer_norm_q.weight",
      Tensor::zeros(16, DType::F32, &Device::Cpu).unwrap(),
    )
    .unwrap();
  assert!(
    max_shift(&run(&model, &rows), &before) > 1e-3,
    "layer_norm_q is not applied"
  );

  let base = VarMap::new();
  tiny_model_with(&base, false, false);
  assert!(
    !base
      .data()
      .lock()
      .unwrap()
      .contains_key("encoder.layer.0.attention.self.layer_norm_q.weight"),
    "the base shape must never request a QK norm"
  );
}

#[test]
fn an_unsupported_config_is_refused_at_load() {
  for (field, value) in [
    ("position_embedding_type", "absolute"),
    ("feed_forward_type", "reglu"),
  ] {
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
    let mut config = tiny_config();
    match field {
      "position_embedding_type" => config.position_embedding_type = value.to_string(),
      _ => config.feed_forward_type = value.to_string(),
    }
    assert!(
      matches!(
        JinaBertModel::load(config, vb, AlibiSlopeVariant::Canonical).unwrap_err(),
        crate::error::CanddingError::UnsupportedArchitecture(_)
      ),
      "{field} = {value}"
    );
  }
}

/// The split shape's feed-forward consumes the `layer_norm_1` output, not the attention output. The reference's
/// `JinaBertLayer.forward` reassigns `residual = layer_norm_1(residual + attention_output)` and then calls
/// `self.mlp(residual)`, so the layer input is added twice and the normalized sum is what the feed-forward sees.
/// Feeding it the attention output instead leaves every shape and every tensor read unchanged, which is why this
/// needs a fixture built to separate the two rather than an invariant.
///
/// Zeroing `layer_norm_1`'s weight and setting its bias to ones makes `residual` the same vector at every
/// position, so the correct layer produces a row-uniform output while the attention output, which still differs
/// per position, does not. The second assertion is what keeps the first honest: a layer that collapsed to zero
/// would also be row-uniform.
#[test]
fn the_split_feed_forward_consumes_the_normalized_residual() {
  let mut varmap = VarMap::new();
  let model = tiny_model_with(&varmap, true, true);
  let config = tiny_config();
  for layer in 0..config.num_hidden_layers {
    for (suffix, value) in [("weight", 0.0f32), ("bias", 1.0)] {
      varmap
        .set_one(
          format!("encoder.layer.{layer}.layer_norm_1.{suffix}"),
          Tensor::full(value, config.hidden_size, &Device::Cpu).unwrap(),
        )
        .unwrap();
    }
  }
  let out = run(&model, &[vec![3u32, 5, 7, 9]]);
  let first = &out[0][0];
  let spread = out[0]
    .iter()
    .flat_map(|row| row.iter().zip(first).map(|(a, b)| (a - b).abs()))
    .fold(0f32, f32::max);
  assert!(
    spread < 1e-5,
    "every position feeds the same normalized residual, so the rows must agree: spread {spread}"
  );
  let magnitude = first.iter().fold(0f32, |m, v| m.max(v.abs()));
  assert!(
    magnitude > 1e-3,
    "a layer collapsed to zero would be row-uniform too: magnitude {magnitude}"
  );
}

/// Each shape reads its feed-forward under its own tensor names and never the other's. `VarMap` creates whatever
/// the load asks for, so the names a shape requests are exactly the keys it leaves behind, and asking for the
/// wrong pair is a mistake this fixture can see where an output comparison cannot: on a real checkpoint it fails
/// at the load, but nothing in this suite would otherwise notice.
#[test]
fn each_shape_reads_its_own_feed_forward_names() {
  for (split, wanted, unwanted) in [
    (
      false,
      ["mlp.gated_layers.weight", "mlp.wo.weight"],
      ["mlp.up_gated_layer.weight", "mlp.down_layer.weight"],
    ),
    (
      true,
      ["mlp.up_gated_layer.weight", "mlp.down_layer.weight"],
      ["mlp.gated_layers.weight", "mlp.wo.weight"],
    ),
  ] {
    let varmap = VarMap::new();
    tiny_model_with(&varmap, split, split);
    let data = varmap.data().lock().unwrap();
    for name in wanted {
      let key = format!("encoder.layer.0.{name}");
      assert!(data.contains_key(&key), "split_norms={split} wants {key}");
    }
    for name in unwanted {
      let key = format!("encoder.layer.0.{name}");
      assert!(!data.contains_key(&key), "split_norms={split} read {key}");
    }
  }
}
