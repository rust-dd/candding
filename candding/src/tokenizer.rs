//! Tokenization into right-padded batches.

use std::fs;
use std::path::Path;

use candle_core::Device;
use candle_core::Tensor;
use serde::Deserialize;
use tokenizers::PaddingDirection;
use tokenizers::PaddingParams;
use tokenizers::PaddingStrategy;
use tokenizers::PostProcessor;
use tokenizers::Tokenizer;
use tokenizers::TruncationDirection;
use tokenizers::TruncationParams;
use tokenizers::TruncationStrategy;
use tokenizers::pad_encodings;

use crate::error::CanddingError;
use crate::error::Result;

/// Where the padding id comes from, in priority order: `config.json`, the `pad_token` of `tokenizer_config.json`, then 0.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PadToken {
  Id(u32),
  Named(String),
  Unknown,
}

/// Read as an `i64` because `config.json` writes `-1` for a model that has no pad token, and a `u32` field would
/// fail the whole build on that rather than reading on.
#[derive(Deserialize)]
struct PadConfig {
  #[serde(default)]
  pad_token_id: Option<i64>,
}

#[derive(Deserialize)]
struct TokenizerConfig {
  #[serde(default)]
  pad_token: Option<PadTokenField>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum PadTokenField {
  Plain(String),
  Added { content: String },
}

/// Priority order: `config.json`'s `pad_token_id`, then `tokenizer_config.json`'s `pad_token`, then `PadToken::Unknown`.
///
/// An id outside the vocabulary's `u32` is an absent one: `-1` is how a `config.json` says the model has no pad
/// token, and the repository usually names one in `tokenizer_config.json` anyway.
pub fn read_pad_token(config_json: &str, tokenizer_config: Option<&Path>) -> Result<PadToken> {
  let cfg: PadConfig = serde_json::from_str(config_json)?;
  if let Some(id) = cfg.pad_token_id.and_then(|id| u32::try_from(id).ok()) {
    return Ok(PadToken::Id(id));
  }
  if let Some(path) = tokenizer_config {
    let tc: TokenizerConfig = serde_json::from_str(&fs::read_to_string(path)?)?;
    if let Some(field) = tc.pad_token {
      return Ok(PadToken::Named(match field {
        PadTokenField::Plain(name) => name,
        PadTokenField::Added { content } => content,
      }));
    }
  }
  Ok(PadToken::Unknown)
}

/// `inner` never pads: `encode` pads the batch it builds and `count` reads lengths that no padding inflated. That
/// has to be enforced rather than assumed, because a published `tokenizer.json` can declare its own `padding` —
/// four catalog files declare `Fixed(128)`, one declares `Fixed(512)` and seven declare `BatchLongest` — and
/// `Tokenizer::from_file` installs it.
pub struct TextTokenizer {
  inner: Tokenizer,
  padding: PaddingParams,
  max_length: usize,
}

/// One padded batch on a device; every tensor is `(batch, seq)` in `u32`.
pub struct EncodedBatch {
  pub input_ids: Tensor,
  pub attention_mask: Tensor,
  pub token_type_ids: Tensor,
  pub lengths: Vec<usize>,
}

impl TextTokenizer {
  /// `max_length` includes special tokens; padding is always on the right.
  ///
  /// A `max_length` that leaves no room for a real token is refused here: the tokenizers crate subtracts the
  /// post-processor's added tokens from it unchecked, which panics in a debug build and wraps to a budget of
  /// about 2^64 tokens in a release one.
  pub fn from_file(path: &Path, max_length: usize, pad: PadToken) -> Result<Self> {
    let mut inner = Tokenizer::from_file(path).map_err(tokenizer_error)?;
    inner.with_padding(None);
    let added = inner
      .get_post_processor()
      .map(|processor| processor.added_tokens(false))
      .unwrap_or(0);
    if max_length <= added {
      return Err(CanddingError::MaxLengthTooSmall {
        requested: max_length,
        minimum: added + 1,
        added,
      });
    }
    let pad_id = match pad {
      PadToken::Id(id) => id,
      PadToken::Named(name) => inner.token_to_id(&name).unwrap_or(0),
      PadToken::Unknown => 0,
    };
    let pad_token = inner
      .id_to_token(pad_id)
      .unwrap_or_else(|| "[PAD]".to_string());
    inner
      .with_truncation(Some(TruncationParams {
        max_length,
        strategy: TruncationStrategy::LongestFirst,
        stride: 0,
        direction: TruncationDirection::Right,
      }))
      .map_err(tokenizer_error)?;
    Ok(Self {
      inner,
      padding: PaddingParams {
        strategy: PaddingStrategy::BatchLongest,
        direction: PaddingDirection::Right,
        pad_to_multiple_of: None,
        pad_id,
        pad_type_id: 0,
        pad_token,
      },
      max_length,
    })
  }

  pub fn max_length(&self) -> usize {
    self.max_length
  }

  pub fn encode(&self, texts: &[&str], device: &Device) -> Result<EncodedBatch> {
    let mut encodings = self
      .inner
      .encode_batch(texts.to_vec(), true)
      .map_err(tokenizer_error)?;
    pad_encodings(&mut encodings, &self.padding).map_err(tokenizer_error)?;
    let batch = encodings.len();
    let seq = encodings.first().map(|e| e.len()).unwrap_or(0);
    let mut ids = Vec::with_capacity(batch * seq);
    let mut mask = Vec::with_capacity(batch * seq);
    let mut types = Vec::with_capacity(batch * seq);
    let mut lengths = Vec::with_capacity(batch);
    for encoding in &encodings {
      ids.extend_from_slice(encoding.get_ids());
      mask.extend_from_slice(encoding.get_attention_mask());
      types.extend_from_slice(encoding.get_type_ids());
      lengths.push(real_tokens(encoding.get_attention_mask()));
    }
    Ok(EncodedBatch {
      input_ids: Tensor::from_vec(ids, (batch, seq), device)?,
      attention_mask: Tensor::from_vec(mask, (batch, seq), device)?,
      token_type_ids: Tensor::from_vec(types, (batch, seq), device)?,
      lengths,
    })
  }

  /// Token counts per text after truncation, special tokens included.
  ///
  /// The whole input list reaches this before any batching, so it must not pad: padding here would grow every
  /// short text to the length of the longest document in the list and hold all of them at once.
  pub fn count(&self, texts: &[&str]) -> Result<Vec<usize>> {
    let encodings = self
      .inner
      .encode_batch(texts.to_vec(), true)
      .map_err(tokenizer_error)?;
    Ok(encodings.iter().map(|e| e.len()).collect())
  }
}

fn real_tokens(mask: &[u32]) -> usize {
  mask.iter().filter(|m| **m == 1).count()
}

/// An id-indexed token-text table read straight from a published `tokenizer.json`: `result[id]` is that id's own
/// surface text, `##`-prefixed for a WordPiece continuation piece. `SparseHead::MiniCoil` is the one caller: its
/// own word reconstruction (`models::sparse::minicoil::words::reconstruct`) and vocabulary resolution both need
/// the encoder's subword surface text, not a decoded string, and nothing else `TextTokenizer` builds hands that
/// back. This reads the file a second time rather than reusing `TextTokenizer`'s own copy, because that struct
/// is built later in `SparseTextEmbeddingBuilder::build` than the model is — its own `max_length` depends on
/// `model.max_position_embeddings()`, which does not exist until the model this table feeds into is already
/// built. `Tokenizer::from_file`'s own vocabulary size (special tokens included) bounds the ids read; an id
/// outside it never occurs in a real `input_ids` tensor this same tokenizer produced.
pub fn token_text_from_file(path: &Path) -> Result<Vec<String>> {
  let inner = Tokenizer::from_file(path).map_err(tokenizer_error)?;
  let size = inner.get_vocab_size(true);
  Ok(
    (0..size as u32)
      .map(|id| inner.id_to_token(id).unwrap_or_default())
      .collect(),
  )
}

fn tokenizer_error(err: impl std::fmt::Display) -> CanddingError {
  CanddingError::Tokenizer(err.to_string())
}

#[cfg(test)]
mod tests;
