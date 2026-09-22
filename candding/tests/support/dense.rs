//! Dense reference fixtures and tolerances: `Meta`, `Reference`, `Tolerance`, `load_reference`,
//! `tolerance_for`/`tolerance_for_dtype`, `dtype_runs_on`. Split out of `mod.rs` once adding multi-vector support
//! alongside sparse's own would have pushed that file to or over the house 300-line cap; nothing here changed
//! semantically, only moved, the same move `sparse.rs` made earlier for the identical reason.

use std::collections::HashMap;
use std::fs;

use candding::Device;
use candle_core::DType;
use candle_core::Tensor;
use serde::Deserialize;

use super::fixture_dir;

#[derive(Deserialize)]
pub struct Meta {
  pub model_id: String,
  pub dim: usize,
  pub normalize: bool,
  /// Whether the reference applied the LayerNorm after pooling; `None` for a fixture written before the generator
  /// recorded it.
  #[serde(default)]
  pub layer_norm_after_pooling: Option<bool>,
  pub max_length: usize,
  pub n_inputs: usize,
  pub sts_spearman: f64,
  /// `float32` or `bfloat16`: the dtype the reference model ran in.
  #[serde(default = "float32")]
  pub dtype: String,
  /// Token counts of the empty and the `long` fixture through the reference tokenizer, written by newer generators.
  #[serde(default)]
  pub empty_tokens: Option<usize>,
  #[serde(default)]
  pub long_tokens: Option<usize>,
  /// Whether sentence-transformers' rebuilt tokenizer differed from the published `tokenizer.json` at each stage,
  /// which is what decides whether these vectors depended on the generator pinning it back. `None` for a fixture
  /// written before the generator recorded the measurement, whose `tokenizer_pinned` said only that a pin ran.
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
  /// F32 model against the fp32 reference on CPU.
  pub const F32_CPU: Tolerance = Tolerance {
    cosine: 0.9999,
    max_abs: 1e-4,
    single_vs_batch: 1e-5,
    norm: 1e-5,
    sts_slack: 0.02,
  };
  /// F32 model against the fp32 reference on Metal or CUDA.
  pub const F32_ACCEL: Tolerance = Tolerance {
    cosine: 0.999,
    max_abs: 1e-2,
    single_vs_batch: 1e-3,
    norm: 1e-3,
    sts_slack: 0.05,
  };
  /// F16 or BF16 model against an fp32 or bf16 reference, on the processor. Same figures as `HALF_ACCEL`: this
  /// split gives the column a device axis (mirroring `SparseTolerance`'s own `F16_CPU`/`F16_ACCEL` split, Phase 3b
  /// Part 2) without moving either ceiling, since no processor run of a dense F16 module exists to calibrate a
  /// tighter or looser figure against — every dense F16 module that reaches this column today runs on the
  /// accelerator, `dtype_backends`'s own refusal keeping the two jina-embeddings-v2 checkpoints with a known CPU
  /// failure off the CPU column entirely. The max-abs ceiling is calibrated against the reference implementation:
  /// sentence-transformers' own bf16 run of Qwen3-Embedding-0.6B sits 1.81e-2 from its fp32 run (cosine 0.999703)
  /// on the one-token empty-string fixture, so the ceiling is 5e-2 and the cosine floor stays 0.998. candding's own
  /// worst cases on that fixture were BF16 on Metal at cosine 0.999264 and max-abs 3.01e-2, and F16 on CPU at
  /// cosine 0.997143 and max-abs 2.55e-2 (candle's CPU f16 matmul accumulates in f16), which is why the F16 modules
  /// run on the accelerator only.
  pub const HALF_CPU: Tolerance = Tolerance {
    cosine: 0.998,
    max_abs: 5e-2,
    single_vs_batch: 5e-3,
    norm: 1e-3,
    sts_slack: 0.05,
  };
  /// F16 or BF16 model against an fp32 or bf16 reference, on the accelerator — the column every dense F16 module
  /// that actually computes today is checked against. Same figures as `HALF_CPU`; see that constant's own doc for
  /// why the split leaves both ceilings unmoved.
  pub const HALF_ACCEL: Tolerance = Tolerance {
    cosine: 0.998,
    max_abs: 5e-2,
    single_vs_batch: 5e-3,
    norm: 1e-3,
    sts_slack: 0.05,
  };
  /// A BF16 model, which keeps eight mantissa bits against F16's eleven, on the processor. Same figures as
  /// `BF16_ACCEL`; see `HALF_CPU`'s own doc for why this split moves neither ceiling — candle has no CPU BF16
  /// matmul at all, so this column stays on the table for symmetry with `SparseTolerance::BF16_CPU` rather than for
  /// a run that will ever reach it. The reference implementation cannot hold the `HALF` floor either: on Metal,
  /// sentence-transformers' own bf16 run of BAAI/bge-large-en-v1.5 sits at cosine 0.996767 from its fp32 vectors
  /// for the empty-string fixture, and mixedbread-ai/mxbai-embed-large-v1 at 0.997061 for the whitespace one. The
  /// floor is 0.995, under what the format costs upstream; the max-abs ceiling stays 5e-2. Twelve of the thirteen
  /// BERT models clear 0.998 once the layer norms keep their statistics in F32; the exception is
  /// mxbai-embed-large-v1 on the empty string, two tokens through twenty-four layers, where candding measures
  /// 0.9955 against upstream's own 0.9971 worst case.
  pub const BF16_CPU: Tolerance = Tolerance {
    cosine: 0.995,
    max_abs: 5e-2,
    single_vs_batch: 5e-3,
    norm: 1e-3,
    sts_slack: 0.05,
  };
  /// A BF16 model on the accelerator — the only device this column ever actually runs on. Same figures as
  /// `BF16_CPU`; see that constant's own doc for the measurements behind them and why the split leaves both
  /// unmoved.
  pub const BF16_ACCEL: Tolerance = Tolerance {
    cosine: 0.995,
    max_abs: 5e-2,
    single_vs_batch: 5e-3,
    norm: 1e-3,
    sts_slack: 0.05,
  };
}

pub fn load_reference(model_id: &str) -> Reference {
  let dir = fixture_dir(model_id);
  let tensors: HashMap<String, Tensor> =
    candle_core::safetensors::load(dir.join("reference.safetensors"), &Device::Cpu)
      .expect("reference.safetensors");
  let rows = |name: &str| tensors[name].to_vec2::<f32>().expect(name);
  let meta: Meta =
    serde_json::from_str(&fs::read_to_string(dir.join("meta.json")).expect("meta.json"))
      .expect("meta.json parses");
  Reference {
    raw: rows("raw"),
    query: rows("query"),
    passage: rows("passage"),
    meta,
  }
}

pub fn tolerance_for(device: &Device) -> Tolerance {
  tolerance_for_dtype(device, DType::F32, "float32")
}

/// A BF16 model gets its own column, because eight mantissa bits cost more than eleven; every other half-precision
/// run, including an F32 model measured against a bf16 reference, gets `HALF`; F32 against fp32 gets the CPU or
/// the accelerator column — and since Phase 3b Part 2 gave `SparseTolerance` a device axis for every dtype, so
/// does this table, mirrored here rather than left the one dense-side column with none.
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

/// candle has no CPU BF16 matmul, and a catalog entry's per-device `dtype_backends` row already marks the one
/// cell `Unsupported` when the model's own numbers do not survive a dtype at all or, for a checkpoint like
/// `jinaai/jina-embeddings-v2-base-de`, on the processor alone; the dtype suites assert the builder's refusal in
/// both cases instead of skipping.
pub fn dtype_runs_on(model: &str, device: &Device, dtype: DType) -> bool {
  if device.is_cpu() && dtype == DType::BF16 {
    return false;
  }
  candding::registry::lookup(model)
    .map(|d| d.dtype_backends.status(dtype, device) != candding::registry::Support::Unsupported)
    .unwrap_or(true)
}
