//! The rerank catalog: parallel to `registry::multi_vector`/`registry::sparse`, with its own descriptor, `all`,
//! `lookup` and `by_phase` rather than shared ones — a rerank row's shape has no `dim`, `pooling`, `normalize`
//! (as the dense catalog means it), `vocab_size` (as the sparse catalog means it) or `projection_out` (as the
//! multi-vector catalog means it) to share with any existing registry, so it earns its own rather than
//! approximating one of theirs.
//!
//! `cross-encoder/ms-marco-MiniLM-L6-v2` and `jinaai/jina-reranker-v1-tiny-en` are Phase 5a Part 2's own two
//! entries, both sharing `RerankHead::BertPooler`. `BAAI/bge-reranker-base` and `BAAI/bge-reranker-v2-m3` are
//! Phase 5a Part 3's own two, sharing `RerankHead::RobertaClassificationHead`, per
//! `docs/superpowers/specs/2026-09-22-candding-phase-5a-design.md`'s own ordering. `Qwen/Qwen3-Reranker-0.6B` is
//! Phase 5b Part 2's, the first on `RerankHead::LogitScore` and the first whose input is a prompt.

mod bge_reranker_base;
mod bge_reranker_v2_m3;
mod entry;
mod input;
mod jina_reranker_v1_tiny;
mod jina_reranker_v2;
mod ms_marco;
mod qwen3_reranker;

use bge_reranker_base::BGE_RERANKER_BASE;
use bge_reranker_v2_m3::BGE_RERANKER_V2_M3;
use candle_core::DType;
pub use entry::RerankDescriptor;
use entry::RerankEntry;
pub use input::RerankInput;
use jina_reranker_v1_tiny::JINA_RERANKER_V1_TINY_EN;
use jina_reranker_v2::JINA_RERANKER_V2_BASE_MULTILINGUAL;
use ms_marco::MS_MARCO_MINILM_L6_V2;
use qwen3_reranker::QWEN3_RERANKER_0_6B;
use qwen3_reranker::QWEN3_RERANKER_4B;
use qwen3_reranker::QWEN3_RERANKER_8B;

/// Entries land already proven, the same rule the dense, sparse and multi-vector registries all follow: each
/// one's golden run is what earns it a place here, and `registry::tests::verified` fails the default suite for an
/// entry that carries no `Verified` cell.
const ENTRIES: &[RerankEntry] = &[
  MS_MARCO_MINILM_L6_V2,
  JINA_RERANKER_V1_TINY_EN,
  BGE_RERANKER_BASE,
  BGE_RERANKER_V2_M3,
  QWEN3_RERANKER_0_6B,
  QWEN3_RERANKER_4B,
  QWEN3_RERANKER_8B,
  JINA_RERANKER_V2_BASE_MULTILINGUAL,
];

/// Every registered rerank entry, in registration order.
pub fn all() -> Vec<RerankDescriptor> {
  ENTRIES.iter().map(RerankEntry::descriptor).collect()
}

fn entry_for(id: &str) -> Option<&'static RerankEntry> {
  ENTRIES
    .iter()
    .find(|entry| entry.id.eq_ignore_ascii_case(id))
}

/// This registry's own spelling of an id it carries, for `registry::canonical_id`.
pub(crate) fn canonical_id(id: &str) -> Option<&'static str> {
  entry_for(id).map(|entry| entry.id)
}

/// Case-insensitive lookup by repository id, mirroring `registry::lookup`/`registry::sparse::lookup`/
/// `registry::multi_vector::lookup`.
pub fn lookup(id: &str) -> Option<RerankDescriptor> {
  entry_for(id).map(RerankEntry::descriptor)
}

/// Every registered rerank entry for a phase, in registration order — the same signature
/// `registry::by_phase`/`registry::sparse::by_phase`/`registry::multi_vector::by_phase` already share.
pub fn by_phase(phase: u8) -> Vec<RerankDescriptor> {
  ENTRIES
    .iter()
    .filter(|entry| entry.phase == phase)
    .map(RerankEntry::descriptor)
    .collect()
}

/// Whether a registered rerank id computes `dtype` correctly only on an accelerator, mirroring
/// `registry::dtype_needs_accelerator`/`registry::sparse::dtype_needs_accelerator`/
/// `registry::multi_vector::dtype_needs_accelerator`: `RerankEntry::needs_accelerator`, read from the descriptor's
/// final `dtype_backends` row, cell exceptions included, which is the row the builder refuses from. An id outside
/// this registry is assumed fine, exactly as every one of those three assumes.
pub fn dtype_needs_accelerator(id: &str, dtype: DType) -> bool {
  entry_for(id).is_some_and(|entry| entry.needs_accelerator(dtype))
}

#[cfg(test)]
mod tests;
