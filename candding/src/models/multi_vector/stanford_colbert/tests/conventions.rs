//! The mutation this milestone's own review named directly (`.superpowers/sdd/phase-4a-review.md`, I1):
//! `keeps_cls_row`, `normalize` and `projection_bias` were deserialized onto the registry entry and never read
//! by anything that computes. These two tests prove `select_document_rows`/`project` now read all three — split
//! out of `mod.rs` once its own growth pushed that file toward the house 300-line cap.

use super::*;

/// `keeps_cls_row` is per-entry data `select_document_rows` now reads rather than a head-wide constant
/// (`.superpowers/sdd/phase-4a-review.md`, I1): the identical fixture `the_classification_row_is_kept_not_
/// dropped` uses, run through a head built with `keeps_cls_row: false` instead of that test's own `true`, must
/// come back with only the last three rows, CLS dropped. A build that read `head` alone and ignored this field
/// (the mistake I1 named) would still keep CLS here and fail this exact assertion.
#[test]
fn keeps_cls_row_false_drops_the_classification_row() {
  let model = head(
    Tensor::eye(2, DType::F32, &Device::Cpu).unwrap(),
    HashSet::new(),
    2,
    false,
  );
  let hidden = Tensor::new(
    &[[[1f32, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0]]],
    &Device::Cpu,
  )
  .unwrap();
  let ids = vec![vec![2u32, 16, 4, 3]];
  let rows = model.select_document_rows(&hidden, &ids, &[4]).unwrap();
  assert_eq!(
    rows[0].row_count(),
    3,
    "keeps_cls_row false must drop position 0, leaving 3 rows"
  );
  let root2 = 2f32.sqrt();
  let expected = [
    vec![0.0f32, 1.0],               // marker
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

/// `normalize` and `projection_bias` are the other two fields this milestone's review named beside
/// `keeps_cls_row` as read by nothing (`.superpowers/sdd/phase-4a-review.md`, I1): with `normalize: false` and
/// `bias: None` a raw `Linear([[3,0],[0,4]], None)` projection of `[1, 1]` must survive as `[3, 4]`, neither
/// renormalized to unit length nor shifted by a bias term that is not there.
#[test]
fn normalize_false_and_no_bias_leave_the_raw_projection_unchanged() {
  let weight = Tensor::new(&[[3f32, 0.0], [0.0, 4.0]], &Device::Cpu).unwrap();
  let model = StanfordColbert {
    encoder: dummy_encoder(2),
    weight,
    bias: None,
    punctuation_ids: HashSet::new(),
    dim: 2,
    normalize: false,
    keeps_cls_row: true,
  };
  let hidden = Tensor::new(&[[[1f32, 1.0]]], &Device::Cpu).unwrap();
  let projected = model.project(&hidden).unwrap();
  assert!(
    (projected[0][0][0] - 3.0).abs() < 1e-6 && (projected[0][0][1] - 4.0).abs() < 1e-6,
    "with normalize:false and no bias, [1,1] through diag(3,4) must stay [3,4]: {:?}",
    projected[0][0]
  );
}
