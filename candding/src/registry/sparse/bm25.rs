use crate::models::SparseHead;
use crate::registry::DtypeSupport;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::sparse::entry::SparseComputation;
use crate::registry::sparse::entry::SparseEntry;

/// `Qdrant/bm25`, the last entry on the sparse row and the only one of the six with no neural network in it at
/// all. `curl -s https://huggingface.co/api/models/Qdrant/bm25?blobs=true`: `"gated": false`, licence tag
/// `license:apache-2.0`. Its own `config.json` is two bytes, `{}`; there is no `tokenizer.json`, no `vocab.txt`
/// and no weight file of any format, safetensors or otherwise. `fastembed`'s own catalog record for this exact
/// id (`fastembed/sparse/bm25.py:46-58`, read directly this session) names `model_file="mock.file"` — a
/// placeholder that is never fetched or opened — and declares `vocab_size=0` explicitly in the same record,
/// which is why `vocab_size` below is `0` rather than a real vocabulary size read from a config: there is no
/// vocabulary, dense or otherwise, only an unbounded 31-bit hash space, and `0` is the reference's own way of
/// saying so.
///
/// **Every field below that would otherwise describe a checkpoint says instead that there is none.** `family` is
/// `None`, not a placeholder architecture: this head runs no `Encoder`, so there is no architecture to name.
/// `cpu`/`metal`/`cuda` are `Support::NotApplicable` and every one of `dtypes`' three fields is too
/// (`DtypeSupport::not_applicable()`): there is no `Device` and no `DType` anywhere in this head's own
/// computation, so marking any of the six `Verified` or even `Untested` would claim a check — of a device, of a
/// numeric format — that was never applicable in the first place, not one this port merely has not run yet.
/// `weights` is `WeightsFormat::NoWeights`, the fourth variant added for exactly this entry: not a fourth file
/// format, an answer to a different question ("are there bytes this port loads" rather than "what shape are
/// they"). `computation` is `SparseComputation::Computed`, the one field every consumer — `describe`,
/// `list-models`, `fetch` — branches on directly rather than re-deriving this shape from noticing `weights ==
/// NoWeights` three separate times.
///
/// **It does not implement `SparseModel`.** That trait's one method takes an already-tokenized `&EncoderInput` —
/// four `candle_core::Tensor`s built by running a real tokenizer against a real model vocabulary — and this head
/// has nothing to put in one: no vocabulary, no tokenizer in that sense, no device, no dtype. `SparseHead::Bm25`
/// exists in the enum for `describe`/`list-models` to name and for `load_sparse` to refuse by name (see that
/// function's own doc), but no code path ever builds an `EncoderInput` for it. The real entry point is
/// `embed::bm25::Bm25TextEmbedding`, on the sparse surface beside `SparseTextEmbedding` rather than behind it: its
/// own builder has no `.device()` and no `.dtype()` method at all, and `.build()` returns the type directly, not
/// a `Result`, because nothing it does — reading a string constant compiled into this crate — can fail.
///
/// **What it actually computes**: split the text (`models::sparse::bm25::tokenizer`, a tokenizer that is not a
/// model tokenizer — the other five split text with an encoder's own vocabulary, this one splits it itself, read
/// from `fastembed.common.utils.remove_non_alphanumeric` and `fastembed.sparse.utils.tokenizer.SimpleTokenizer`
/// rather than approximated), drop a token that is bare Unicode punctuation or an English stopword or longer than
/// 40 characters, stem what survives with the same Snowball English stemmer `bm42` and `minicoil` already use,
/// count occurrences, weight each stem by `models::sparse::bm25::term_frequency::saturation` at this model's own
/// average length of 256 (`bm25.py`'s own `avg_len: float = 256.0` default — not minicoil's 150.0, a different,
/// independently declared number for the identical formula shape), and hash with the plain, unshifted
/// `models::sparse::hash::bm25_hash` this catalog already carries. A query never runs any of the term-frequency
/// arithmetic: every unique surviving stem is hashed at a flat weight of `1.0` instead
/// (`Bm25.query_embed`).
///
/// **Language.** This port implements English only — the same hardcoded-single-language shape `bm42` and
/// `minicoil` already carry, not a new limitation this entry introduces. The reference itself takes a `language`
/// constructor argument naming eighteen supported Snowball languages and ships thirty stopword files in its own
/// repository (`blobs=true`'s own sibling list: the eighteen `fastembed` recognizes plus twelve more — Azerbaijani,
/// Basque, Bengali, Catalan, Chinese, Hebrew, Hinglish, Indonesian, Kazakh, Nepali, Slovene, Tajik — that
/// `fastembed`'s own hardcoded `supported_languages` list cannot reach at all); this port exposes none of that
/// choice today. The tokenizer and the punctuation filter are not themselves English-specific — both operate on
/// Unicode general properties, verified in this session against Hungarian and Japanese text alongside English —
/// so a whitespace-delimited non-English document still splits into real tokens through this port; it is only
/// stemming and stopword removal that stay English regardless of a document's own language, the same trade-off
/// `bm42` and `minicoil` already made and stated plainly rather than silently.
///
/// **Size and licence.** `apache-2.0`, not gated (both read directly from the API response above). The
/// repository's entire published content sums to 84 417 bytes (33 files, summed from the API's own byte-exact
/// `blobs=true` listing) — `size_gb` below, `0.0001`, is that measurement rounded to this field's own two-decimal
/// display precision, not `fastembed`'s own catalog record for the same id (`size_in_GB=0.01`, an order of
/// magnitude larger than this repository's own measured size, evidently a stale or copy-pasted minimum rather
/// than a real measurement of this specific repository). This port fetches none of it: the one file its own
/// computation depends on, the English stopword list, is byte-identical to `bm42`'s own copy (`git hash-object`
/// against a fresh download of both: `1280aa3b08d64b846272b2d23314377200db36e9`) and is compiled into the crate
/// the same way (`models/sparse/english_stopwords.txt`), so there is nothing this entry's own `fetch` needs to
/// download at all — the one genuine convenience of porting a model with no weights.
///
/// **The reference.** No network call runs `fastembed.sparse.Bm25` itself, and installing it was not necessary:
/// its own two dependencies beyond `re`/`unicodedata` stdlib — `mmh3` and `py-rust-stemmers` — were already
/// present in `scripts/.venv` from Phase 3c's `minicoil` work (confirmed by listing `site-packages` before running
/// anything; neither `fastembed` nor `onnxruntime` is installed there, and this port needs neither). The document
/// and query pipeline was hand-reconstructed from `fastembed/sparse/bm25.py`, `fastembed/sparse/utils/tokenizer.
/// py` and `fastembed/common/utils.py`, read directly this session rather than cited from an earlier summary, and
/// run as a small standalone script against the real `mmh3`/`py_rust_stemmers` packages and the real bundled
/// stopword file over all nine shared fixtures plus targeted cases for the punctuation filter, the length-cap
/// boundary, case-insensitivity and a possessive apostrophe. Every pinned value in `models::sparse::bm25`'s own
/// unit tests came from that run, not from hand arithmetic.
///
/// **What a golden module means for an entry with no device or dtype axis**: nothing sweepable, so there is no
/// `golden_sparse!`/`golden_sparse_dtype!` module for this id and none should be added — that harness fetches a
/// checkpoint and builds an `EncoderInput`, neither of which this head ever does. Its own proof is the pinned
/// unit-test suite in `models::sparse::bm25`, which runs unconditionally in `cargo test --workspace` rather than
/// behind the `model-tests` feature every fetched checkpoint's golden run needs, since nothing here is fetched
/// either.
pub(super) const BM25: SparseEntry = SparseEntry {
  id: "Qdrant/bm25",
  family: None,
  head: SparseHead::Bm25,
  vocab_size: 0,
  default_max_length: usize::MAX,
  cpu: Support::NotApplicable,
  metal: Support::NotApplicable,
  cuda: Support::NotApplicable,
  dtypes: DtypeSupport::not_applicable(),
  license: "Apache-2.0",
  size_gb: 0.0001,
  phase: 3,
  weights: WeightsFormat::NoWeights,
  gated: false,
  accel_only_dtypes: &[],
  head_source: None,
  head_revision: None,
  computation: SparseComputation::Computed,
};
