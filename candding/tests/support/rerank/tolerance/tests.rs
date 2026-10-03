//! Every figure is a power of two, so each expected ceiling is exact in `f32`.

use super::*;

fn meta(float16: DeviceMaxAbs, bfloat16: DeviceMaxAbs) -> RerankMeta {
  RerankMeta {
    model_id: "org/derivation".to_string(),
    head: serde_json::json!({"kind": "bert_pooler"}),
    score_activation: "identity".to_string(),
    input: serde_json::json!({"kind": "pair", "truncation": "longest_first"}),
    max_length: 512,
    n_inputs: 9,
    dtype: "float32".to_string(),
    empty_tokens: 3,
    long_tokens: 512,
    pair_tokens: Vec::new(),
    sample_pair: super::super::SamplePair {
      query: 0,
      document: 0,
      ids: Vec::new(),
    },
    prompt: None,
    window_tokens: None,
    windowed_pair: None,
    truncated_pairs: Vec::new(),
    half_precision_max_abs: HalfPrecisionMaxAbs { float16, bfloat16 },
    reference_route: serde_json::json!({"kind": "plain"}),
  }
}

fn devices(cpu: Option<f32>, mps: Option<f32>) -> DeviceMaxAbs {
  let absent = [("cpu", cpu), ("mps", mps)]
    .into_iter()
    .filter(|(_, figure)| figure.is_none())
    .map(|(device, _)| (device.to_string(), "not run".to_string()))
    .collect();
  DeviceMaxAbs { cpu, mps, absent }
}

fn figures(cpu: f32, mps: Option<f32>) -> DeviceMaxAbs {
  devices(Some(cpu), mps)
}

fn ceiling(dtype: DType, meta: &RerankMeta) -> f32 {
  rerank_tolerance_for_dtype(&Device::Cpu, dtype, meta).max_abs
}

#[test]
fn a_half_ceiling_is_twice_the_reference_deviation() {
  let meta = meta(figures(0.25, Some(0.25)), figures(0.0625, Some(0.0625)));
  assert_eq!(ceiling(DType::F16, &meta), 0.5);
  assert_eq!(ceiling(DType::BF16, &meta), 0.125);
}

#[test]
fn a_half_ceiling_takes_the_larger_device_figure() {
  let cpu_larger = meta(figures(0.25, Some(0.125)), figures(0.25, Some(0.125)));
  let mps_larger = meta(figures(0.125, Some(0.25)), figures(0.125, Some(0.25)));
  for meta in [&cpu_larger, &mps_larger] {
    assert_eq!(ceiling(DType::F16, meta), 0.5);
    assert_eq!(ceiling(DType::BF16, meta), 0.5);
  }
}

#[test]
fn each_half_dtype_reads_its_own_figure() {
  let meta = meta(figures(0.25, Some(0.125)), figures(0.0625, Some(0.03125)));
  assert_eq!(ceiling(DType::F16, &meta), 0.5);
  assert_eq!(ceiling(DType::BF16, &meta), 0.125);
}

#[test]
fn without_an_mps_figure_the_cpu_figure_sets_the_ceiling() {
  let meta = meta(figures(0.25, None), figures(0.0625, None));
  assert_eq!(ceiling(DType::F16, &meta), 0.5);
  assert_eq!(ceiling(DType::BF16, &meta), 0.125);
}

#[test]
fn without_a_cpu_figure_the_mps_figure_sets_the_ceiling() {
  let meta = meta(devices(None, Some(0.25)), devices(None, Some(0.0625)));
  assert_eq!(ceiling(DType::F16, &meta), 0.5);
  assert_eq!(ceiling(DType::BF16, &meta), 0.125);
}

#[test]
fn f32_keeps_the_global_column_whatever_the_half_figures() {
  let meta = meta(figures(0.25, Some(0.5)), figures(1.0, Some(2.0)));
  assert_eq!(ceiling(DType::F32, &meta), 1e-4);
  assert_eq!(RerankTolerance::F32_CPU.max_abs, 1e-4);
  assert_eq!(RerankTolerance::F32_ACCEL.max_abs, 1e-4);
}
