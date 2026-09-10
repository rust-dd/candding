//! Tokenization into right-padded batches.

use std::path::Path;

use candle_core::Device;
use candle_core::Tensor;
use tokenizers::PaddingDirection;
use tokenizers::PaddingParams;
use tokenizers::PaddingStrategy;
use tokenizers::Tokenizer;
use tokenizers::TruncationDirection;
use tokenizers::TruncationParams;
use tokenizers::TruncationStrategy;

use crate::error::CanddingError;
use crate::error::Result;

/// Where the padding id comes from, in priority order: `config.json`, the `pad_token` of `tokenizer_config.json`, then 0.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PadToken {
  Id(u32),
  Named(String),
  Unknown,
}

pub struct TextTokenizer {
  inner: Tokenizer,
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
  pub fn from_file(path: &Path, max_length: usize, pad: PadToken) -> Result<Self> {
    let mut inner = Tokenizer::from_file(path).map_err(tokenizer_error)?;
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
    inner.with_padding(Some(PaddingParams {
      strategy: PaddingStrategy::BatchLongest,
      direction: PaddingDirection::Right,
      pad_to_multiple_of: None,
      pad_id,
      pad_type_id: 0,
      pad_token,
    }));
    Ok(Self { inner, max_length })
  }

  pub fn max_length(&self) -> usize {
    self.max_length
  }

  pub fn encode(&self, texts: &[&str], device: &Device) -> Result<EncodedBatch> {
    let encodings = self
      .inner
      .encode_batch(texts.to_vec(), true)
      .map_err(tokenizer_error)?;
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
  pub fn count(&self, texts: &[&str]) -> Result<Vec<usize>> {
    let encodings = self
      .inner
      .encode_batch(texts.to_vec(), true)
      .map_err(tokenizer_error)?;
    Ok(
      encodings
        .iter()
        .map(|e| real_tokens(e.get_attention_mask()))
        .collect(),
    )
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
}
