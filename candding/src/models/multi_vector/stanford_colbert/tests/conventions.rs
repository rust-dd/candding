//! `select_document_rows` and `project` must read `keeps_cls_row`, `normalize` and `projection_bias` from the entry.

use super::*;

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
