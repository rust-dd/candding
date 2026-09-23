//! `RerankTolerance` and the column it selects — the rerank counterpart of `multi_vector::MultiVectorTolerance`,
//! narrowed to one field: a reranker's whole output is one number per pair, so there is no separate per-row
//! vector to compare the way a multi-vector row needs cosine plus max-abs. `max_abs` starts at the design
//! document's own stated ceiling (`docs/superpowers/specs/2026-09-08-candding-design.md`: "Rerankers: score max
//! abs diff ≤ 5e-3 and identical ranking") and is narrowed or widened per column once this part's own golden
//! suite actually measures a real deviation to calibrate against — the same discipline every other tolerance
//! column in this crate follows, and, for `F32_CPU`, a genuine measured surprise rather than a formality.

use candding::Device;
use candle_core::DType;

pub struct RerankTolerance {
  pub max_abs: f32,
}

impl RerankTolerance {
  /// F32 model against the fp32 reference, on the processor. `cross-encoder/ms-marco-MiniLM-L6-v2`
  /// (`Family::Bert`) agrees with its reference to a worst-pair diff of `5.7e-6` — effectively exact.
  /// `jinaai/jina-reranker-v1-tiny-en` (`Family::JinaBert`) used to agree only to `7.09e-2` at its worst pair
  /// (query `batch_c`, documents `empty`/`whitespace`) — traced to `Family::JinaBert`'s shared `AlibiBias`
  /// computing the wrong slope formula for this one checkpoint: `jinaai/jina-bert-implementation` (the shared
  /// repository every one of the six shipped embeddings checkpoints' `auto_map` names) computes the canonical,
  /// undivided interpolated-tail slopes for a non-power-of-two head count, but `jinaai/jina-reranker-v1-tiny-en`
  /// bundles its own, diverged `modeling_bert.py` that halves that tail (`# quick fix on large jump at
  /// header=12`, commit `aca45de6945b5dc6399abcd2a9c55ded5dc9111f`) — a fact about which repository this one
  /// checkpoint's own code lives in, invisible in both its weights and its `config.json`. Fixed by
  /// `AlibiSlopeVariant`/`RerankEntry::alibi_variant` (`models::jina_bert::alibi`), which the six shipped
  /// embeddings checkpoints never opt into (their own dense dispatch always passes `Canonical`, provably
  /// unchanged by this fix). Post-fix, measured the same way: `jina-reranker-v1-tiny-en`'s own worst pair is
  /// `1.67e-6` on CPU and `1.9e-6` on Metal (`.superpowers/sdd/jina-bert-narrow-head-report.md` has the full
  /// forward-pass trace), both now the same "effectively exact" regime as `ms-marco`'s. This column matches the
  /// crate's own general dense full-precision bar (`1e-4`) rather than either checkpoint's own bare worst figure,
  /// real headroom over both without hiding anything a future regression would need to clear.
  /// `BAAI/bge-reranker-base` (`Family::XlmRoberta`, `RerankHead::RobertaClassificationHead` — a third head/
  /// family combination, Phase 5a Part 3) agrees to `2.9325485e-5` at its own worst pair, the same "effectively
  /// exact" regime as both entries above; this column's own `1e-4` ceiling was not touched to reach it.
  pub const F32_CPU: RerankTolerance = RerankTolerance { max_abs: 1e-4 };
  /// F32 model against the fp32 reference, on the accelerator. Same reasoning and the same measured figures as
  /// `F32_CPU`, on Metal instead of the processor. `BAAI/bge-reranker-base`'s own Metal worst pair:
  /// `2.2888184e-5`.
  pub const F32_ACCEL: RerankTolerance = RerankTolerance { max_abs: 1e-4 };
  /// F16 or BF16 model against the fp32 reference, on any device. `BAAI/bge-reranker-base`'s own CPU F16 run
  /// misses this ceiling (worst pair `0.853`, `registry::rerank::BGE_RERANKER_BASE`'s own doc has the trace) —
  /// resolved by marking that one checkpoint's F16 accelerator-only (`accel_only_dtypes`), not by widening this
  /// shared column: its own Metal F16 run passes clean under the same `5e-1` ceiling used here.
  pub const HALF: RerankTolerance = RerankTolerance { max_abs: 5e-1 };
  /// BF16 model against the fp32 reference, on the accelerator — the only device this column ever runs on.
  /// `BAAI/bge-reranker-base`'s own Metal BF16 run misses this ceiling too (worst pair `0.650`) — resolved by
  /// marking that checkpoint's own `dtypes.bf16: Unsupported`, the same reason this column's `5e-1` is not
  /// widened to cover a number that would still leave the reported score meaningfully wrong.
  pub const BF16: RerankTolerance = RerankTolerance { max_abs: 5e-1 };
}

/// Mirrors `multi_vector::multi_vector_tolerance_for_dtype`/`dense::tolerance_for_dtype`: a BF16 model always
/// uses the BF16 column; every other half-precision run uses HALF; F32 against fp32 gets the CPU or accelerator
/// column.
pub fn rerank_tolerance_for_dtype(
  device: &Device,
  model_dtype: DType,
  reference_dtype: &str,
) -> RerankTolerance {
  if model_dtype == DType::BF16 {
    RerankTolerance::BF16
  } else if model_dtype != DType::F32 || reference_dtype != "float32" {
    RerankTolerance::HALF
  } else if device.is_cpu() {
    RerankTolerance::F32_CPU
  } else {
    RerankTolerance::F32_ACCEL
  }
}
