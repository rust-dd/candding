use std::path::Path;

use candle_core::Device;
use candle_core::Tensor;
use tokenizers::Tokenizer;
use tokenizers::TruncationParams;

use crate::CanddingError;
use crate::Result;
use crate::tokenizer::EncodedBatch;

pub(super) struct PageTokens {
  tokenizer: Tokenizer,
  suffix: Vec<u32>,
  page: Vec<u32>,
  pad: u32,
}

impl PageTokens {
  pub fn load(
    path: &Path,
    image_tokens: usize,
    image_id: u32,
    positions: usize,
    query_limit: usize,
  ) -> Result<Self> {
    let mut tokenizer = Tokenizer::from_file(path).map_err(error)?;
    tokenizer
      .with_padding(None)
      .with_truncation(None)
      .map_err(error)?;
    let pad = tokenizer
      .token_to_id("<pad>")
      .ok_or_else(|| error("missing ColPali <pad> token"))?;
    if tokenizer.token_to_id("<image>") != Some(image_id) {
      return Err(error(
        "ColPali image token ID differs between the tokenizer and the model",
      ));
    }
    let encode = |s: &str| {
      tokenizer
        .encode(s, false)
        .map(|e| e.get_ids().to_vec())
        .map_err(error)
    };
    let mut page = vec![image_id; image_tokens];
    page.extend(encode("<bos>Describe the image.\n")?);
    if page.len() > positions {
      return Err(error(
        "ColPali's page prompt exceeds the model's position limit",
      ));
    }
    let suffix = encode(&format!("{}\n", "<pad>".repeat(10)))?;
    let minimum = encode("<bos>Query: ")?.len() + suffix.len();
    if query_limit < minimum {
      return Err(error(format!(
        "ColPali's query prompt needs at least {minimum} tokens, got {query_limit}"
      )));
    }
    tokenizer
      .with_truncation(Some(TruncationParams {
        max_length: query_limit - suffix.len(),
        ..Default::default()
      }))
      .map_err(error)?;
    Ok(Self {
      tokenizer,
      suffix,
      page,
      pad,
    })
  }

  pub fn queries<S: AsRef<str>>(&self, texts: &[S]) -> Result<Vec<Vec<u32>>> {
    let prompts = texts
      .iter()
      .map(|text| format!("<bos>Query: {}", text.as_ref()))
      .collect::<Vec<_>>();
    self
      .tokenizer
      .encode_batch(prompts, false)
      .map_err(error)
      .map(|batch| {
        batch
          .into_iter()
          .map(|encoding| {
            let mut ids = encoding.get_ids().to_vec();
            ids.extend_from_slice(&self.suffix);
            ids
          })
          .collect()
      })
  }

  pub fn pages(&self, count: usize, device: &Device) -> Result<EncodedBatch> {
    self.batch(&vec![self.page.as_slice(); count], device)
  }

  pub fn batch(&self, ids: &[impl AsRef<[u32]>], device: &Device) -> Result<EncodedBatch> {
    let lengths: Vec<_> = ids.iter().map(|row| row.as_ref().len()).collect();
    let width = lengths.iter().copied().max().unwrap_or(0);
    let shape = (ids.len(), width);
    let mut tokens = Vec::with_capacity(ids.len() * width);
    let mut mask = Vec::with_capacity(tokens.capacity());
    for row in ids {
      let row = row.as_ref();
      tokens.extend_from_slice(row);
      tokens.resize(tokens.len() + width - row.len(), self.pad);
      mask.extend(std::iter::repeat_n(1u32, row.len()));
      mask.resize(mask.len() + width - row.len(), 0);
    }
    Ok(EncodedBatch {
      input_ids: Tensor::from_vec(tokens, shape, device)?,
      attention_mask: Tensor::from_vec(mask, shape, device)?,
      token_type_ids: Tensor::zeros(shape, candle_core::DType::U32, device)?,
      lengths,
    })
  }
}

fn error(err: impl std::fmt::Display) -> CanddingError {
  CanddingError::Tokenizer(err.to_string())
}
