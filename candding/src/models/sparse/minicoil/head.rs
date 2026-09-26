//! `Qdrant/minicoil-v1`'s sparse head: the already-shipped, already-verified `jinaai/jina-embeddings-v2-small-en`
//! encoder (`Family::JinaBert`), read for its plain final hidden states, followed by the pooling
//! `pooling::pool_row` owns.
//!
//! Unlike every other head this crate ships, minicoil has no network-free query shortcut
//! (`phase-3c-facts.md` §3.3 point 5): both `SparseModel::forward` (the passage path) and `forward_query` (the
//! query path) run the same encoder and the same per-word gather, `tanh` and normalization: the only difference
//! between them is which term-frequency weight `pooling::pool_row` multiplies by at the very end. `embed_rows`
//! is one private method taking a `uniform_weight` flag, called from two one-line trait methods, rather than a
//! boolean argument on `SparseModel::forward` itself: `forward_query` is a `SparseModel` default that just
//! calls `forward` for the three heads with no query/passage distinction, and this is the one head whose own
//! override actually differs from it.

use candle_core::DType;
use candle_core::Tensor;

use super::index;
use super::pooling;
use super::vocab::Vocab;
use crate::error::Result;
use crate::models::Encoder;
use crate::models::EncoderInput;
use crate::models::SparseModel;
use crate::models::sparse::stopwords::Stopwords;
use crate::sparse::SparseEmbedding;

/// `Qdrant/minicoil-v1`'s sparse head. `matrix`, `vocab`, `stopwords` and `token_text` are minicoil's own
/// side files and its encoder's own tokenizer vocabulary — none of them come from `jinaai/jina-embeddings-v2-small-en`'s
/// checkpoint itself, so `new` takes them already loaded rather than reading any file: which paths they came
/// from, and how they were fetched, is the registry entry's concern, not this struct's. `encoder` is boxed as
/// `dyn Encoder` rather than the concrete `JinaBertModel`, so the registry's own `models::load_sparse` can build
/// it through the same `load_encoder("jina_bert", ..)` every other family already goes through, instead of a
/// second, `MiniCoil`-only construction path for the one part of this head that is not actually new. `dyn
/// Encoder` carries no `Debug` bound (`Encoder: Send + Sync` only), the same reason `embed::sparse`'s own
/// `SparseTextEmbedding` — which holds a `Box<dyn SparseModel>` — derives no `Debug` either, so this struct stops
/// deriving it too rather than adding a bound every other family's `Encoder` impl would then have to satisfy.
pub struct MiniCoilSparse {
  encoder: Box<dyn Encoder>,
  /// `(vocab_size_including_unrecognized, hidden_size, embedding_size)` in F32, cast once here rather than on
  /// every row: `new` is the one place this model's own dtype choice (independent of whatever dtype the
  /// encoder itself runs at) is decided.
  matrix: Tensor,
  vocab: Vocab,
  stopwords: Stopwords,
  /// `jinaai/jina-embeddings-v2-small-en`'s own WordPiece vocabulary, id-indexed (`token_text[id]` is that id's
  /// own token text, `##`-prefixed for a continuation piece) — the encoder's tokenizer, not minicoil's private
  /// one, since `words::reconstruct` and `vocab::Vocab::resolve` both operate on the encoder's own subword
  /// surface text.
  token_text: Vec<String>,
}

impl MiniCoilSparse {
  /// Validates `matrix`'s own shape against `vocab`'s own word count before trusting either: a `(19125, 512,
  /// 4)` matrix paired with a vocabulary that does not resolve to 19124 words would silently gather the wrong
  /// row for every word id from that point on, with no later error to catch it. `dims[0] == vocab.len() + 1`
  /// mirrors `index.rs`'s own reserved-id-0 convention, not a coincidence: both encode "one more than the real
  /// word count."
  ///
  /// A third check follows the first two rather than standing alone: the largest dense index `dims[0]` rows can
  /// ever produce is compared against `index::SHIFT`, the fixed boundary where the hashed range for
  /// unrecognized words begins. A matrix and a vocabulary can grow together and stay perfectly self-consistent
  /// with each other — agreeing on `dims[0] == vocab.len() + 1` says nothing about which number that is — while
  /// every dense index built from the grown vocabulary climbs past `SHIFT` and collides with the hashed range,
  /// with no later error to catch it. This is a collision bound rather than an exact match against this
  /// vocabulary's own real word count on purpose: this crate's own unit tests build `MiniCoilSparse` directly
  /// over tiny, hand-picked matrices (`head/tests/query.rs`'s two-row one, among others) that are correctly
  /// far short of the real 19125 and must stay accepted, and a real vocabulary smaller than today's — should one
  /// ever ship — poses no collision risk either; only a matrix large enough to actually reach `SHIFT` is refused.
  pub fn new(
    encoder: Box<dyn Encoder>,
    matrix: Tensor,
    vocab: Vocab,
    stopwords: Stopwords,
    token_text: Vec<String>,
  ) -> Result<Self> {
    let dims = matrix.dims().to_vec();
    if dims.len() != 3 || dims[2] != index::EMBEDDING_SIZE as usize {
      return Err(
        candle_core::Error::Msg(format!(
          "minicoil's per-word matrix must be 3-dimensional with a last dimension of {}, got {dims:?}",
          index::EMBEDDING_SIZE
        ))
        .into(),
      );
    }
    if dims[0] != vocab.len() + 1 {
      return Err(
        candle_core::Error::Msg(format!(
          "minicoil's per-word matrix declares {} rows but the vocabulary's {} words plus the reserved \
           unrecognized id 0 is {}",
          dims[0],
          vocab.len(),
          vocab.len() + 1
        ))
        .into(),
      );
    }
    let max_dense_index = dims[0] as u64 * index::EMBEDDING_SIZE as u64;
    if max_dense_index > index::SHIFT as u64 {
      return Err(
        candle_core::Error::Msg(format!(
          "minicoil's per-word matrix has {} rows, {} more than the {} this crate's compiled-in index \
           arithmetic assumes (plus the reserved unrecognized id 0); a dense index built from a word this far \
           into the vocabulary would reach {}, past the {} boundary where the hashed range for unrecognized \
           words begins, silently colliding the two ranges — index.rs's own constants need updating for a \
           vocabulary this large before it can be loaded safely",
          dims[0],
          dims[0].saturating_sub(index::VOCAB_SIZE_INCLUDING_UNRECOGNIZED as usize),
          index::VOCAB_SIZE_INCLUDING_UNRECOGNIZED,
          max_dense_index - 1,
          index::SHIFT
        ))
        .into(),
      );
    }
    let matrix = matrix.to_dtype(DType::F32)?;
    Ok(Self {
      encoder,
      matrix,
      vocab,
      stopwords,
      token_text,
    })
  }

  /// Converts the encoder's own hidden states and input ids to host memory once per batch, then pools each row
  /// independently through `pooling::pool_row`. `hidden` is cast to F32 first: `pooling`'s own tensor math (the
  /// gather, the batched matmul, the normalization) runs in F32 regardless of what dtype the encoder itself was
  /// loaded in, the same simplification `SpladeSparse`/`M3Sparse` make before their own `to_vec2` calls.
  ///
  /// The encoder's own hidden width is checked against `self.matrix`'s before any of that: `descriptor` is
  /// public, so a caller can pair this head's matrix with a wider or narrower encoder than the one it was
  /// published for. `pooling::RecognizedGroup::add_token` pairs `hidden`'s own row against `token_sum` with
  /// `Iterator::zip`, which silently stops at the shorter side rather than failing — a wider encoder would
  /// otherwise drop the back half of every hidden state instead of erroring, and a narrower one would drop half
  /// of the matrix's own projection.
  fn embed_rows(
    &self,
    hidden: &Tensor,
    input_ids: &Tensor,
    lengths: &[usize],
    uniform_weight: bool,
  ) -> Result<Vec<SparseEmbedding>> {
    let matrix_hidden_size = self.matrix.dims()[1];
    if hidden.dims()[2] != matrix_hidden_size {
      return Err(
        candle_core::Error::Msg(format!(
          "the encoder's own hidden width ({}) does not match minicoil's per-word matrix ({}); pairing this \
           head with a mismatched encoder checkpoint would otherwise silently truncate every hidden state to \
           the narrower of the two instead of erroring",
          hidden.dims()[2],
          matrix_hidden_size
        ))
        .into(),
      );
    }
    let hidden = hidden.to_dtype(DType::F32)?;
    let hidden_rows = hidden.to_vec3::<f32>()?;
    let id_rows = input_ids.to_vec2::<u32>()?;
    hidden_rows
      .iter()
      .zip(id_rows.iter())
      .zip(lengths.iter())
      .map(|((hidden_row, id_row), &len)| {
        let len = len.min(id_row.len());
        pooling::pool_row(
          hidden_row,
          &id_row[..len],
          &self.token_text,
          &self.vocab,
          &self.stopwords,
          &self.matrix,
          uniform_weight,
        )
      })
      .collect()
  }
}

impl SparseModel for MiniCoilSparse {
  /// The passage path: real per-word term-frequency weights, computed over word-level counts after
  /// reconstruction (`pooling::pool_row`'s own doc).
  fn forward(&self, input: &EncoderInput) -> Result<Vec<SparseEmbedding>> {
    let hidden = self.encoder.forward(input)?;
    self.embed_rows(&hidden, input.input_ids, input.lengths, false)
  }

  /// The query path: `is_query=True` in the reference (`phase-3c-facts.md` §3.3 point 5) — the same encoder
  /// forward pass and the same per-word gather as `forward`, with every term's weight forced to 1.0 rather than
  /// computed from `term_frequency::saturation`. Overrides `SparseModel`'s own default (which just calls
  /// `forward`) because this is the one head among the four this trait serves whose query and passage weighting
  /// genuinely differ — every other head's own generated reference writes the same array for both columns, so
  /// the shared default is correct for them without a second implementation.
  fn forward_query(&self, input: &EncoderInput) -> Result<Vec<SparseEmbedding>> {
    let hidden = self.encoder.forward(input)?;
    self.embed_rows(&hidden, input.input_ids, input.lengths, true)
  }

  /// `self.matrix`'s own first dimension, matching the reference's own convention
  /// (`Encoder.__init__`: `self.vocab_size, self.input_dim, self.output_dim = weights.shape`,
  /// `phase-3c-facts.md` §3.1) rather than `vocab.len()`: the reference's `vocab_size` already counts the
  /// reserved unrecognized id 0, and this returns the same number for the same reason.
  fn vocab_size(&self) -> usize {
    self.matrix.dims()[0]
  }

  fn max_position_embeddings(&self) -> usize {
    self.encoder.max_position_embeddings()
  }

  fn weights_dtype(&self) -> DType {
    self.encoder.weights_dtype()
  }
}

#[cfg(test)]
mod tests;
