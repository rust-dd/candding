use std::collections::HashMap;
use std::fs;

use candding::Device;
use candding::TextEmbedding;
use candding::TextEmbeddingBuilder;
use candle_core::DType;
use candle_core::Tensor;
use serde::Deserialize;

use super::fixture_dir;

#[derive(Deserialize)]
pub struct Meta {
  pub model_id: String,
  pub revision: String,
  pub dim: usize,
  pub normalize: bool,
  #[serde(default)]
  pub layer_norm_after_pooling: Option<bool>,
  pub max_length: usize,
  pub n_inputs: usize,
  pub sts_spearman: f64,
  /// `float32` or `bfloat16`: the dtype the reference model ran in.
  #[serde(default = "float32")]
  pub dtype: String,
  /// Token counts of the empty and the `long` fixture through the reference tokenizer.
  #[serde(default)]
  pub empty_tokens: Option<usize>,
  #[serde(default)]
  pub long_tokens: Option<usize>,
  /// Whether sentence-transformers' rebuilt tokenizer differed from the published one, stage by stage.
  #[serde(default)]
  pub tokenizer_normalizer_differed: Option<bool>,
  #[serde(default)]
  pub tokenizer_pre_tokenizer_differed: Option<bool>,
}

fn float32() -> String {
  "float32".to_string()
}

pub struct Reference {
  pub raw: Vec<Vec<f32>>,
  pub query: Vec<Vec<f32>>,
  pub passage: Vec<Vec<f32>>,
  pub projection: Option<Vec<Vec<f32>>>,
  pub meta: Meta,
}

pub struct Tolerance {
  pub cosine: f32,
  pub max_abs: f32,
  pub single_vs_batch: f32,
  pub norm: f32,
  pub sts_slack: f64,
}

impl Tolerance {
  pub const F32_CPU: Tolerance = Tolerance {
    cosine: 0.9999,
    max_abs: 1e-4,
    single_vs_batch: 1e-5,
    norm: 1e-5,
    sts_slack: 0.02,
  };
  pub const F32_ACCEL: Tolerance = Tolerance {
    cosine: 0.999,
    max_abs: 1e-2,
    single_vs_batch: 1e-3,
    norm: 1e-3,
    sts_slack: 0.05,
  };
  /// 5e-2 sits over sentence-transformers' own bf16 drift on Qwen3-Embedding-0.6B (1.81e-2, cosine 0.999703).
  pub const HALF_CPU: Tolerance = Tolerance {
    cosine: 0.998,
    max_abs: 5e-2,
    single_vs_batch: 5e-3,
    norm: 1e-3,
    sts_slack: 0.05,
  };
  pub const HALF_ACCEL: Tolerance = Tolerance {
    cosine: 0.998,
    max_abs: 5e-2,
    single_vs_batch: 5e-3,
    norm: 1e-3,
    sts_slack: 0.05,
  };
  /// 0.995 sits under upstream's own bf16 cost on Metal (0.996767, bge-large-en-v1.5 on the empty string);
  /// candding's worst is 0.9955, mxbai-embed-large-v1 on the empty string.
  pub const BF16_CPU: Tolerance = Tolerance {
    cosine: 0.995,
    max_abs: 5e-2,
    single_vs_batch: 5e-3,
    norm: 1e-3,
    sts_slack: 0.05,
  };
  pub const BF16_ACCEL: Tolerance = Tolerance {
    cosine: 0.995,
    max_abs: 5e-2,
    single_vs_batch: 5e-3,
    norm: 1e-3,
    sts_slack: 0.05,
  };
}

fn load_meta(model_id: &str) -> Meta {
  let path = fixture_dir(model_id).join("meta.json");
  serde_json::from_slice(&fs::read(path).expect("meta.json")).expect("meta.json parses")
}

pub fn reference_builder(model_id: &str) -> TextEmbeddingBuilder {
  TextEmbedding::builder(model_id).revision(load_meta(model_id).revision)
}

pub fn load_reference(model_id: &str) -> Reference {
  let dir = fixture_dir(model_id);
  let tensors: HashMap<String, Tensor> =
    candle_core::safetensors::load(dir.join("reference.safetensors"), &Device::Cpu)
      .expect("reference.safetensors");
  let rows = |name: &str| tensors[name].to_vec2::<f32>().expect(name);
  Reference {
    raw: rows("raw"),
    query: rows("query"),
    passage: rows("passage"),
    projection: tensors
      .contains_key("projection")
      .then(|| rows("projection")),
    meta: load_meta(model_id),
  }
}

pub fn tolerance_for(device: &Device) -> Tolerance {
  tolerance_for_dtype(device, DType::F32, "float32")
}

/// BF16 gets its own column: eight mantissa bits cost more than F16's eleven.
pub fn tolerance_for_dtype(
  device: &Device,
  model_dtype: DType,
  reference_dtype: &str,
) -> Tolerance {
  match (model_dtype, device.is_cpu()) {
    (DType::BF16, true) => Tolerance::BF16_CPU,
    (DType::BF16, false) => Tolerance::BF16_ACCEL,
    (_, true) if model_dtype != DType::F32 || reference_dtype != "float32" => Tolerance::HALF_CPU,
    (_, false) if model_dtype != DType::F32 || reference_dtype != "float32" => {
      Tolerance::HALF_ACCEL
    }
    (_, true) => Tolerance::F32_CPU,
    (_, false) => Tolerance::F32_ACCEL,
  }
}

/// False where the builder refuses the dtype, which the dtype suites assert instead of skipping.
pub fn dtype_runs_on(model: &str, device: &Device, dtype: DType) -> bool {
  if device.is_cpu() && dtype == DType::BF16 {
    return false;
  }
  candding::registry::dense::lookup(model)
    .map(|d| d.dtype_backends.status(dtype, device) != candding::registry::Support::Unsupported)
    .unwrap_or(true)
}
