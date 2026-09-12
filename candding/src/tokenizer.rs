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

#[derive(Deserialize)]
struct PadConfig {
  #[serde(default)]
  pad_token_id: Option<u32>,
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
pub fn read_pad_token(config_json: &str, tokenizer_config: Option<&Path>) -> Result<PadToken> {
  let cfg: PadConfig = serde_json::from_str(config_json)?;
  if let Some(id) = cfg.pad_token_id {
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

/// `inner` never pads: `encode` pads the batch it builds and `count` reads lengths that no padding inflated.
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

fn tokenizer_error(err: impl std::fmt::Display) -> CanddingError {
  CanddingError::Tokenizer(err.to_string())
}

#[cfg(test)]
mod tests {
  use std::path::PathBuf;

  use tempfile::tempdir;

  use super::*;

  fn tiny(max_length: usize) -> TextTokenizer {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_tokenizer.json");
    TextTokenizer::from_file(&path, max_length, PadToken::Id(0)).unwrap()
  }

  #[test]
  fn pads_on_the_right_and_reports_lengths() {
    let batch = tiny(64)
      .encode(&["hello world", "the cat sat on the mat"], &Device::Cpu)
      .unwrap();
    assert_eq!(batch.input_ids.dims(), &[2, 8]);
    let ids = batch.input_ids.to_vec2::<u32>().unwrap();
    assert_eq!(ids[0], vec![2, 4, 5, 3, 0, 0, 0, 0]);
    assert_eq!(ids[1], vec![2, 6, 7, 8, 9, 6, 10, 3]);
    let mask = batch.attention_mask.to_vec2::<u32>().unwrap();
    assert_eq!(mask[0], vec![1, 1, 1, 1, 0, 0, 0, 0]);
    assert_eq!(
      batch.token_type_ids.to_vec2::<u32>().unwrap()[1],
      vec![0; 8]
    );
    assert_eq!(batch.lengths, vec![4, 8]);
  }

  #[test]
  fn truncates_to_max_length_including_special_tokens() {
    let tokenizer = tiny(5);
    let batch = tokenizer
      .encode(&["hello world", "the cat sat on the mat"], &Device::Cpu)
      .unwrap();
    assert_eq!(batch.input_ids.dims(), &[2, 5]);
    assert_eq!(
      batch.input_ids.to_vec2::<u32>().unwrap()[1],
      vec![2, 6, 7, 8, 3]
    );
    assert_eq!(batch.lengths, vec![4, 5]);
    assert_eq!(
      tokenizer.count(&["the cat sat on the mat", ""]).unwrap(),
      vec![5, 2]
    );
  }

  /// `TextEmbedding::run` counts the whole input list before it batches anything, so counting must not pad: one
  /// long document beside four thousand short texts would otherwise materialize four thousand encodings as long
  /// as the document, all at once. Only `encode` pads, and only the chunk it is given.
  #[test]
  fn counting_encodes_without_padding() {
    let tokenizer = tiny(64);
    assert!(
      tokenizer.inner.get_padding().is_none(),
      "the tokenizer that counts must carry no padding"
    );
    let texts = ["hello", "the cat sat on the mat", "hello world"];
    assert_eq!(tokenizer.count(&texts).unwrap(), vec![3, 8, 4]);
    let padded = tokenizer.encode(&texts, &Device::Cpu).unwrap();
    assert_eq!(padded.input_ids.dims(), &[3, 8], "encode still pads");
    assert_eq!(padded.lengths, vec![3, 8, 4]);
  }

  /// The tokenizers crate subtracts the post-processor's special tokens from `max_length` without checking, which
  /// panics in a debug build and wraps to a garbage budget in a release one. The fixture's `BertProcessing` adds
  /// two, so two is a budget with no room for text at all and three is the smallest that carries any.
  #[test]
  fn a_max_length_that_leaves_no_room_for_text_is_refused() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_tokenizer.json");
    for max_length in [0, 1, 2] {
      let err = match TextTokenizer::from_file(&path, max_length, PadToken::Id(0)) {
        Ok(_) => panic!("max_length {max_length} must be refused"),
        Err(err) => err,
      };
      assert!(
        matches!(err, CanddingError::MaxLengthTooSmall { minimum: 3, .. }),
        "{max_length}: {err}"
      );
      assert!(err.to_string().contains('3'), "{err}");
    }
    assert_eq!(tiny(3).count(&["hello world"]).unwrap(), vec![3]);
  }

  #[test]
  fn splits_subwords() {
    let ids = tiny(16)
      .encode(&["cats"], &Device::Cpu)
      .unwrap()
      .input_ids
      .to_vec2::<u32>()
      .unwrap();
    assert_eq!(ids[0], vec![2, 7, 11, 3]);
  }

  #[test]
  fn named_pad_token_is_looked_up_in_the_vocabulary() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_tokenizer.json");
    let tokenizer =
      TextTokenizer::from_file(&path, 64, PadToken::Named("[SEP]".to_string())).unwrap();
    let ids = tokenizer
      .encode(&["hello", "the cat sat"], &Device::Cpu)
      .unwrap()
      .input_ids
      .to_vec2::<u32>()
      .unwrap();
    assert_eq!(ids[0], vec![2, 4, 3, 3, 3]);
  }

  #[test]
  fn pad_token_prefers_config_then_tokenizer_config_then_unknown() {
    let dir = tempdir().unwrap();
    let plain = dir.path().join("plain.json");
    fs::write(&plain, r#"{"pad_token": "<|endoftext|>"}"#).unwrap();
    let added = dir.path().join("added.json");
    fs::write(
      &added,
      r#"{"pad_token": {"content": "<pad>", "lstrip": false}}"#,
    )
    .unwrap();
    assert!(matches!(
      read_pad_token(r#"{"pad_token_id": 1}"#, Some(plain.as_path())).unwrap(),
      PadToken::Id(1)
    ));
    assert!(matches!(
      read_pad_token(r#"{"pad_token_id": null}"#, Some(plain.as_path())).unwrap(),
      PadToken::Named(name) if name == "<|endoftext|>"
    ));
    assert!(matches!(
      read_pad_token("{}", Some(added.as_path())).unwrap(),
      PadToken::Named(name) if name == "<pad>"
    ));
    assert!(matches!(
      read_pad_token("{}", None).unwrap(),
      PadToken::Unknown
    ));
  }
}
