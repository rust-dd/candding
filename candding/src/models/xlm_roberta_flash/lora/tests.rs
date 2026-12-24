use std::collections::HashMap;

use candle_core::Device;

use super::*;

fn weights(dtype: DType, linear: bool) -> VarBuilder<'static> {
  let tensor =
    |data: &[f32], shape: &[usize]| Tensor::from_slice(data, shape, &Device::Cpu).unwrap();
  let (left, right) = if linear {
    ("lora_B", "lora_A")
  } else {
    ("lora_A", "lora_B")
  };
  let weights = HashMap::from([
    (
      "parametrizations.weight.original".to_string(),
      tensor(&[1., 2., 3., 4., 5., 6.], &[3, 2]),
    ),
    (
      format!("parametrizations.weight.0.{left}"),
      tensor(&[1., 2., 3., 2., 0., -1.], &[2, 3, 1]),
    ),
    (
      format!("parametrizations.weight.0.{right}"),
      tensor(&[2., 1., -2., 4.], &[2, 1, 2]),
    ),
    ("bias".to_string(), tensor(&[0.5, -1., 2.], &[3])),
  ]);
  VarBuilder::from_tensors(weights, dtype, &Device::Cpu)
}

fn spec() -> Option<LoraSpec> {
  Some(LoraSpec {
    count: 2,
    rank: 1,
    scale: 0.5,
  })
}

#[test]
fn linear_adds_scaled_b_times_a_and_splits_the_matching_output_rows() {
  for dtype in [DType::F32, DType::F16] {
    let full = Projection::load(2, 3, weights(dtype, true), spec()).unwrap();
    let slice = full.rows(1, 2).unwrap();
    let x = Tensor::new(&[[2f32, -1.]], &Device::Cpu)
      .unwrap()
      .to_dtype(dtype)
      .unwrap();
    for (task, expected) in [
      (None, [0.5, 1., 6.]),
      (Some(0), [2., 4., 10.5]),
      (Some(1), [-7.5, 1., 10.]),
    ] {
      let row = |p: &Projection| {
        p.forward(&x, task)
          .unwrap()
          .to_dtype(DType::F32)
          .unwrap()
          .to_vec2::<f32>()
          .unwrap()
          .remove(0)
      };
      assert_eq!(row(&full), expected);
      assert_eq!(row(&slice), expected[1..]);
    }
  }
}

#[test]
fn embedding_gathers_the_requested_rows_of_a_times_b() {
  let table = TokenEmbedding::load(3, 2, weights(DType::F32, false), spec()).unwrap();
  let ids = Tensor::new(&[[2u32, 0, 2]], &Device::Cpu).unwrap();
  for (task, rows) in [
    (None, [[5., 6.], [1., 2.], [5., 6.]]),
    (Some(0), [[8., 7.5], [2., 2.5], [8., 7.5]]),
    (Some(1), [[6., 4.], [-1., 6.], [6., 4.]]),
  ] {
    assert_eq!(
      table.forward(&ids, task).unwrap().to_vec3::<f32>().unwrap()[0],
      rows
    );
  }
}
