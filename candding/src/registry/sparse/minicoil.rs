use candle_core::DType;

use crate::models::SparseHead;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::sparse::entry::SparseComputation;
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
/// F16 is accelerator-only. `assert_sparse_close` panics at a suite's first miss and prints nothing on a pass,
/// so the golden suite's own green run above carries no number; a separate sweep of all nine fixtures against
/// `reference.raw` (2026-09-18, `query` and `passage` not included — `passage` is generated identically to `raw`
/// for this head and is expected to reproduce the same figures but that was not separately checked, and `query`'s
/// own uniform weighting was not swept at all) fills that in without changing the status either dtype already
/// carries. On Metal, F16's worst of the nine is max-abs 1.401626e-3 on `short` against the 5e-3 ceiling — about
/// 3.6× headroom — with jaccard 1.0 and cosine >= 0.999986 throughout, confirming all three `minicoil_f16` tests
/// above genuinely compute rather than refuse. On the processor, that sweep ran F16 only by deliberately bypassing
/// `reject_unsupported_sparse_dtype`'s accel-only refusal, never a supported way to run this model on the CPU —
/// then by pointing the builder at the already-cached snapshot directory, which kept the spec out of the registry
/// lookup the refusal keyed on; the refusal now reads the descriptor's own per-device row instead — and that sweep
/// puts the real worst case at max-abs 3.353092e-2 on `long`, not the 1.33e-2 on `short` this entry used to
/// record as a lower bound: five of the nine fixtures miss the 5e-3 ceiling (`short`, `long`, `multilingual`,
/// `batch_a`, `batch_b`) and four clear it (`empty`, `whitespace`, `code`, `batch_c`), while jaccard stays 1.0 and
/// cosine stays >= 0.999980 on every one of the nine — the same shape (perfect support agreement, cosine still
/// comfortably over its own floor, only the tightest column missing) this entry already attributed to candle's
/// documented CPU F16 matmul accumulation, the same pattern `BAAI/bge-m3`'s and `naver/splade-code-06B`'s own
/// entries in this file already carry, now confirmed across the whole sweep rather than at one fixture. Neither
/// sweep moves F16 off accelerator-only; the processor sweep only replaces a lower bound with the real worst case.
///
/// BF16 clears on Metal too: the same nine-fixture sweep puts its worst case at max-abs 1.231855e-2 on `short`
/// against the 5e-2 ceiling — about 4.1× headroom — with jaccard 1.0 throughout and cosine's own worst point
/// 0.999986 against a 0.999 floor. Its own processor status is not a per-checkpoint measurement at all, unlike
/// F16's: `embed::builder::resolve_dtype` refuses BF16 on the CPU unconditionally, before this entry's own
/// `DtypeSupport` is ever consulted, because candle has no CPU BF16 matmul for any model — the same reason
/// `BAAI/bge-m3`'s own `bf16` carries no `accel_only_dtypes` entry either.
pub(super) const MINICOIL_V1: SparseEntry = SparseEntry {
  id: "jinaai/jina-embeddings-v2-small-en",
  family: Some(Family::JinaBert),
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
  head_revision: Some("4a7b05822a7a246d25778508593fff58fe574dfe"),
  computation: SparseComputation::Encoded,
};
