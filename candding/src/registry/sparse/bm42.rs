use crate::models::SparseHead;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::sparse::entry::SparseComputation;
use crate::registry::sparse::entry::SparseEntry;

/// `Qdrant/all_miniLM_L6_v2_with_attentions` (fastembed calls it BM42) publishes only an ONNX export of weights
/// that also exist as safetensors, so this crate never reads it, plus a `stopwords.txt` and a copy of its base
/// model's own tokenizer files.
/// Nothing this head needs comes from that repository: the weights are the plain ones from
/// `sentence-transformers/all-MiniLM-L6-v2`, already a verified dense `Family::Bert` entry in this same catalog,
/// and the attention this head scores is computed by `BertModel::forward_with_attention` from that checkpoint's
/// own last layer, never fetched from anywhere. The stopword list is a second matter: `fastembed`'s own
/// `Bm42.__init__` loads it from the `Qdrant/...` repository's own `stopwords.txt` (936 bytes, byte-identical to
/// `Qdrant/bm25`'s own file, confirmed by `git hash-object` against both live downloads,
/// `1280aa3b08d64b846272b2d23314377200db36e9`) — a real file this port's own behaviour depends on, not a name
/// this repository merely publishes unread. Fetching a whole second repository, with its own commit pin and its
/// own `head_source`/`head_revision` machinery, to reach one 936-byte, publicly fixed word list would be the
/// mechanism `Qdrant/minicoil-v1` needed for a 150 MiB matrix, spent on three orders of magnitude less content;
/// this port instead compiles that exact, verified byte sequence into the crate itself
/// (`models/sparse/english_stopwords.txt`, loaded through `include_str!` — shared with `Qdrant/bm25`'s own entry
/// once that model landed, since the two names are the same 936 bytes, not two copies of it), so this entry's
/// own `head_source` and
/// `head_revision` are both `None`, the same shape `BAAI/bge-m3`'s sparse entry already has for a different
/// reason (its own head file sits beside its encoder's, needing no second repository at all): two rows in two
/// lists, `registry::bert::ENTRIES` and this one, for one repository, `sentence-transformers/all-MiniLM-L6-v2`.
///
/// `vocab_size` is 30522, fastembed's own catalog record for this exact id
/// (`supported_bm42_models`'s own `vocab_size=30522` in `bm42.py`) and the encoder's own WordPiece vocabulary
/// size — not a bound on this head's own output range, which is a 31-bit hash space with no fixed width, the
/// same caveat `Qdrant/bm25`'s own `vocab_size=0` records more bluntly for having no dense range at all.
/// `default_max_length` is 256, matching the dense entry's own `sentence_bert_config.json`-derived limit rather
/// than a separate number invented for this head: both read the same tokenizer over the same checkpoint.
///
/// Its own published reference is an ONNX export, which this project does not run; the golden reference is
/// reconstructed instead, `scripts/gen_reference.py --sparse --head bm42 --architecture BertModel` running the
/// real encoder through plain `transformers.AutoModel.from_pretrained(..., attn_implementation="eager")` —
/// `eager` because this architecture's own default, `sdpa`, computes no materialized attention-weight tensor at
/// all and refuses `output_attentions=True` outright, where `eager` is transformers' own plain, unfused
/// `softmax(QK^T/sqrt(d))V`, the reference formula rather than an approximation of it — and applying `bm42.py`'s
/// own `_post_process_onnx_output`/`_rescore_vector` by hand from its source, the way `minicoil`'s own reference
/// was reconstructed. Environment: `scripts/.venv` (transformers 5.16.1, torch 2.14.0, sentence-transformers
/// 6.0.1, none of them the remote-code project `minicoil`'s own dense fixture needs, since this encoder ships no
/// `auto_map`).
///
/// Verified on 2026-09-18, against this exact commit, one module per process on each device, the shape every
/// sparse entry since Phase 3c Part 4 uses: `cargo test -p candding --features model-tests --test golden_sparse
/// bm42:: -- --test-threads=1` (5 passed; 0 failed, F32, real compute — CPU has no accumulation issue for this
/// checkpoint's own short sequences), `bm42_f16::` (3 passed; 0 failed, F32 and F16 both compute for real on the
/// processor for the same reason the BERT family's own dense entries do: no accelerator is needed at this
/// sequence length) and `bm42_bf16::` (3 passed; 0 failed, 0.00s — the refusal path, candle has no CPU BF16
/// matmul at all). On the accelerator, `CANDDING_TEST_DEVICE=auto cargo test -p candding --features
/// metal,model-tests --test golden_sparse <module> -- --test-threads=1`: `bm42::` (5 passed; 0 failed),
/// `bm42_f16::` (3 passed; 0 failed, computing for real) and `bm42_bf16::` (3 passed; 0 failed, computing for
/// real this time rather than refusing). Wall-clock figures are deliberately not quoted here: three separate
/// timed runs of this same six-command sweep, across a saved log and a report, gave three different sets of
/// numbers for the same pass/fail counts, and a reader cannot re-verify any of them later — the counts above are
/// the part of the transcript that stayed stable and is worth pinning.
///
/// F32 clears every one of the nine fixtures on both devices identically: jaccard 1.0, cosine 1.0, worst max-abs
/// 8.717179e-7 on `long` (a separate sweep against `reference.raw`, since a passing `assert_sparse_row` prints
/// nothing; `empty` and `whitespace` are two empty rows on both sides — the model correctly finds nothing to
/// score once `[CLS]`/`[SEP]` are dropped by name, not a comparison this sweep's own jaccard/cosine formula can
/// measure without dividing by a zero norm, so both are reported as `0/0/0` there and are not a miss). F16 needs
/// no `accel_only_dtypes` split at all, unlike `BAAI/bge-m3`'s and `Qdrant/minicoil-v1`'s own F16: the same
/// sweep puts its processor-side worst case at jaccard 1.0, cosine 0.999998, max-abs 9.385347e-4 on `batch_b`,
/// against the `F16_CPU` ceiling of 5e-3 — comfortable headroom, not a coincidence of this checkpoint's own six
/// shallow layers and short sequences, the same reason the porting skill's own tolerance table already records
/// BERT's F16 as CPU-verified where Qwen3-Embedding's longer dot products are not. Its accelerator-side run
/// clears tighter still: jaccard 1.0, cosine 1.0, max-abs 1.921952e-4 on `multilingual`. BF16 is Metal-only,
/// candle's own CPU limitation rather than a per-checkpoint measurement: jaccard 1.0, cosine 0.999988 (`long`),
/// max-abs 1.505256e-3 on `multilingual`, against the `BF16_ACCEL` ceiling of 5e-2 — over 30× headroom.
pub(super) const BM42: SparseEntry = SparseEntry {
  id: "sentence-transformers/all-MiniLM-L6-v2",
  family: Some(Family::Bert),
  head: SparseHead::Bm42,
  vocab_size: 30522,
  default_max_length: 256,
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
  dtypes: DtypeSupport::verified(),
  license: "Apache-2.0",
  size_gb: 0.09,
  phase: 3,
  weights: WeightsFormat::Safetensors,
  gated: false,
  accel_only_dtypes: &[],
  head_source: None,
  head_revision: None,
  computation: SparseComputation::Encoded,
};
