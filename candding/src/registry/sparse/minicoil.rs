use candle_core::DType;

use crate::models::SparseHead;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::sparse::entry::SparseEntry;

/// `Qdrant/minicoil-v1`'s own encoder is `jinaai/jina-embeddings-v2-small-en`, already registered, fetched and
/// golden-verified as a dense `Family::JinaBert` entry (`registry::jina_bert::SMALL_EN`) — so this entry's own
/// `id` names that repository, not `Qdrant/minicoil-v1`, the same way `BAAI/bge-m3`'s sparse entry keeps the
/// dense repository's own id. What minicoil actually adds lives at `head_source`: its own per-word matrix
/// (`minicoil.triplet.model.npy`, a raw NumPy array — `WeightsFormat::Npy`, the third format this registry
/// distinguishes), its own private word vocabulary and stem-alias table (`minicoil.triplet.model.vocab`, JSON),
/// and its own stopword list (`stopwords.txt`, 743 bytes — a different file from `Qdrant/bm25` and
/// `Qdrant/all_miniLM_L6_v2_with_attentions`'s shared 936-byte one). Those three files total 157 390 355 bytes
/// (150.08 MiB) of `Qdrant/minicoil-v1`'s published 607.75 MiB; the rest is an ONNX export tree this port never
/// reads. `size_gb` below is the encoder's own 0.07 GB plus that 0.16 GB, the total a caller needs to run this
/// entry standalone.
///
/// **The matrix's shape is `(19125, 512, 4)`, one row wider than the vocabulary's own word count.** The
/// vocabulary file holds 19124 words; the matrix's first dimension, and this entry's own `vocab_size` below, is
/// 19125 because identifier zero is reserved for an unrecognized word (`models::sparse::minicoil::index`'s own
/// `VOCAB_SIZE_INCLUDING_UNRECOGNIZED`). An earlier draft of this milestone's design spec conflated the two
/// counts and was corrected; both numbers are real, and they describe different things.
///
/// **The repository's own `README.md` names the wrong fallback.** It says an unrecognized word falls back to
/// `Qdrant/bm25`'s own score. It does not: both start from the same `abs(murmur3_x86_32(stem(word), seed=0))`,
/// but this model then reduces that value modulo a constant and adds a shift (`index::hashed_index`), where
/// `Qdrant/bm25`'s own `compute_token_id` (`index::bm25_hash`, kept in this crate only to prove the two disagree)
/// does neither. The two are written and tested as two separate functions for exactly this reason.
///
/// Apache-2.0, not gated — nothing here excludes it from a default or CI path the way `naver/splade-code-06B`'s
/// licence or `BAAI/bge-m3`'s size does.
///
/// Verified on 2026-09-17, against this exact commit, one module per process on each device — `golden_sparse`
/// no longer runs as a single process; `justfile`'s own `SPARSE_MODULES` names why. On the processor: `cargo
/// test -p candding --features model-tests --test golden_sparse minicoil:: -- --test-threads=1` (5 passed; 0
/// failed, 20.11s), `minicoil_f16::` (3 passed; 0 failed, 0.00s — the refusal path, F16 is accelerator-only
/// below) and `minicoil_bf16::` (3 passed; 0 failed, 0.00s — refused too, candle has no CPU BF16 matmul at
/// all). On the accelerator, the same three modules through `CANDDING_TEST_DEVICE=auto cargo test -p candding
/// --features metal,model-tests --test golden_sparse <module> -- --test-threads=1`: `minicoil::` (5 passed; 0
/// failed, 4.78s), `minicoil_f16::` (3 passed; 0 failed, 4.36s, computing for real this time rather than
/// refusing) and `minicoil_bf16::` (3 passed; 0 failed, 5.52s). All six commands were run for this entry, not
/// carried over from a whole-file run: a whole-file processor run was killed twice by the memory guard at
/// `splade_code`'s own module boundary before this entry landed, and there is no whole-file accelerator
/// transcript for this catalog either, so per-module is this entry's own only evidence on both devices.
///
/// F32 clears every one of the nine fixtures on both devices: Jaccard 1.0 throughout, meaning candding's own
/// indices exactly match the reconstructed reference's on every fixture, no known divergence the way bge-m3's
/// whitespace fixture has.
///
/// F16 is accelerator-only. It clears on Metal — all three `minicoil_f16` tests genuinely compute and pass,
/// not a refusal — and misses on the processor: jaccard 1.0000, cosine 0.999982, max-abs 1.33e-2 against a
/// 5e-3 ceiling, on `short`, the first fixture the assertion checks before it panics. That is a lower bound on
/// the processor's own miss, not necessarily its worst fixture — the loop stops at the first failing row, and no
/// fixture after it was reached — but the shape (perfect support agreement, cosine still comfortably over its own
/// floor, only the tightest column missing) is candle's already-documented CPU F16 matmul accumulation, the same
/// pattern `BAAI/bge-m3`'s and `naver/splade-code-06B`'s own entries in this file already carry, not a defect
/// this port introduces.
///
/// BF16 clears on Metal too. Its own processor status is not a per-checkpoint measurement at all, unlike F16's:
/// `embed::builder::resolve_dtype` refuses BF16 on the CPU unconditionally, before this entry's own
/// `DtypeSupport` is ever consulted, because candle 0.11 has no CPU BF16 matmul for any model — the same reason
/// `BAAI/bge-m3`'s own `bf16` carries no `accel_only_dtypes` entry either.
pub(super) const MINICOIL_V1: SparseEntry = SparseEntry {
  id: "jinaai/jina-embeddings-v2-small-en",
  family: Family::JinaBert,
  head: SparseHead::MiniCoil,
  vocab_size: 19125,
  default_max_length: 8192,
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
  dtypes: DtypeSupport {
    f32: Support::Verified,
    f16: Support::Verified,
    bf16: Support::Verified,
  },
  license: "Apache-2.0",
  size_gb: 0.23,
  phase: 3,
  weights: WeightsFormat::Safetensors,
  gated: false,
  accel_only_dtypes: &[DType::F16],
  head_source: Some("Qdrant/minicoil-v1"),
};
