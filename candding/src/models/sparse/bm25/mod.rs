//! `Qdrant/bm25`'s own text pipeline: `fastembed.sparse.bm25.Bm25`, transcribed from its source
//! (`fastembed/sparse/bm25.py`, `fastembed/sparse/utils/tokenizer.py`, `fastembed/common/utils.py`) rather than
//! run through the reference package itself — see `registry::sparse::BM25`'s own doc comment for what that
//! reconstruction cost and what it did not settle.
//!
//! **This head has no neural network anywhere in it.** Its own catalog entry names a mock weight file
//! (`fastembed`'s own `model_file="mock.file"`, `vocab_size=0`); it loads no tensor, builds no graph and touches
//! no device or numeric format at any point. Every operation below is string or scalar arithmetic: split the
//! text (`tokenizer`), drop stopwords and punctuation and stem what survives (`pipeline`), then weight each stem
//! by term-frequency saturation at this model's own average length of 256 (`term_frequency`) and hash it
//! (`super::hash::bm25_hash`, the same plain, unshifted hash `bm42` already reuses).
//!
//! **This is why it implements no `SparseModel`.** That trait's one method takes an already-tokenized
//! `&EncoderInput` — four `candle_core::Tensor`s built by running a real tokenizer against a real model
//! vocabulary — and this head has no vocabulary, no tokenizer in that sense, and nothing to put in one. Forcing
//! it through would mean building a tensor nobody reads, on a device that means nothing to it, in a numeric
//! format it never uses. `embed::bm25::Bm25TextEmbedding` is this head's own entry point instead, calling
//! straight into `embed_document`/`embed_query` below with a `&str` and a `&Stopwords`, nothing else.
//!
//! **Language.** This port implements English only: the stemmer (`super::stemmer::stem`) is hardcoded to
//! `rust_stemmers::Algorithm::English`, the same hardcoding `bm42` and `minicoil` already carry, and the bundled
//! stopword list (`super::english_stopwords` via `pipeline`'s own `include_str!`) is the reference's own English
//! file. The reference itself supports eighteen languages, chosen by a constructor argument this port does not
//! expose; a caller who needs a different one is not served by this entry point today, and the registry entry's
//! own doc names this limitation directly rather than letting `describe` imply otherwise. The tokenizer
//! (`tokenizer`) and the punctuation filter (`super::punctuation`) are not English-specific — both operate on
//! Unicode general properties that hold for any script — so the language limitation is exactly stemming and
//! stopword removal, not text splitting.
//!
//! `tokenizer` and `term_frequency` are private to this module; `pipeline` is where they meet the stemmer, the
//! punctuation filter and the hash to produce a `SparseEmbedding`. Only `pipeline`'s two functions leave this
//! module, re-exported once more at `models::sparse`'s own level (`bm25_embed_document`/`bm25_embed_query`) for
//! `embed::bm25` to call — a cousin module, not a descendant of this one, which is why the re-export exists
//! rather than a direct path reaching this deep.

mod pipeline;
mod term_frequency;
mod tokenizer;

pub(crate) use pipeline::embed_document;
pub(crate) use pipeline::embed_query;
