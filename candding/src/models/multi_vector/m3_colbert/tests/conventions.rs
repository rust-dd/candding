//! The mutation this milestone's own review named directly (`.superpowers/sdd/phase-4a-review.md`, I1):
//! `keeps_cls_row`, `normalize` and `projection_bias` were deserialized onto the registry entry and never read
//! by anything that computes. These two tests prove `project_rows` now reads all three — split out of `mod.rs`
//! once its own growth (row-selection tests plus `load`/`from_raw_head` tests) pushed that file toward the
//! house 300-line cap.

use super::*;

/// `keeps_cls_row` is per-entry data `project_rows` now reads rather than a head-wide constant
/// (`.superpowers/sdd/phase-4a-review.md`, I1): the identical fixture `the_classification_row_is_dropped_not_
/// the_final_row` uses, run through a head built with `keeps_cls_row: true` instead of that test's own `false`,
/// must come back with all four rows, CLS included, rather than three. A build that read `head` alone and
/// ignored this field (the mistake I1 named) would still drop CLS here and fail this exact assertion.
#[test]
fn keeps_cls_row_true_keeps_the_classification_row() {
  let weight = Tensor::eye(2, DType::F32, &Device::Cpu).unwrap();
  let bias = Tensor::zeros(2, DType::F32, &Device::Cpu).unwrap();
  let model = head(weight, bias, 2, true);
  let hidden = Tensor::new(
    &[[[1f32, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0]]],
    &Device::Cpu,
  )
  .unwrap();
  let rows = model.project_rows(&hidden, &[4]).unwrap();

  assert_eq!(
    rows[0].row_count(),
    4,
    "keeps_cls_row true must keep all 4 positions, CLS included"
  );
  let root2 = 2f32.sqrt();
  let expected = [
    vec![1.0f32, 0.0],               // CLS, kept
    vec![0.0, 1.0],                  // A
    vec![1.0 / root2, 1.0 / root2],  // B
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

/// `normalize` and `projection_bias` are the other two fields this milestone's review named beside
/// `keeps_cls_row` as read by nothing (`.superpowers/sdd/phase-4a-review.md`, I1): with `normalize: false` and
/// `bias: None` a raw `Linear([[3,0],[0,4]], None)` projection of `[1, 1]` must survive as `[3, 4]`, neither
/// renormalized to unit length nor shifted by a bias term that is not there.
#[test]
fn normalize_false_and_no_bias_leave_the_raw_projection_unchanged() {
  let weight = Tensor::new(&[[3f32, 0.0], [0.0, 4.0]], &Device::Cpu).unwrap();
  let model = M3Colbert {
    encoder: dummy_encoder(2),
    weight,
    bias: None,
    dim: 2,
    normalize: false,
    keeps_cls_row: true,
  };
  let hidden = Tensor::new(&[[[1f32, 1.0]]], &Device::Cpu).unwrap();
  let rows = model.project_rows(&hidden, &[1]).unwrap();
  let row: Vec<f32> = rows[0].rows().next().unwrap().to_vec();
  assert!(
    (row[0] - 3.0).abs() < 1e-6 && (row[1] - 4.0).abs() < 1e-6,
    "with normalize:false and no bias, [1,1] through diag(3,4) must stay [3,4]: {row:?}"
  );
}
