//! The tokenizer a `TextCrossEncoder` encodes its rows with, one per `RerankInput` kind, built from the descriptor's
//! own input so the kind, the pair policy and the default instruction the encoder uses are the entry's.

use std::path::Path;

use candle_core::Device;

use crate::error::Result;
use crate::registry::rerank::RerankInput;
use crate::tokenizer::EncodedBatch;
use crate::tokenizer::PadToken;
use crate::tokenizer::PairTruncationPolicy;
use crate::tokenizer::PromptTokenizer;
use crate::tokenizer::TextTokenizer;

pub(crate) enum InputTokenizer {
  Pair {
    tokenizer: TextTokenizer,
    truncation: PairTruncationPolicy,
  },
  Prompt {
    tokenizer: PromptTokenizer,
    default_instruction: String,
  },
}

impl InputTokenizer {
  /// A `max_length` too small for the input kind is refused here, with that kind's own minimum: a pair's special
  /// tokens plus one, or a prompt template's prefix and suffix plus one.
  pub(crate) fn from_file(
    input: &RerankInput,
    path: &Path,
    max_length: usize,
    pad: PadToken,
  ) -> Result<Self> {
    Ok(match input {
      RerankInput::Pair { truncation } => InputTokenizer::Pair {
        tokenizer: TextTokenizer::from_file_for_pairs(path, max_length, pad)?,
        truncation: *truncation,
      },
      RerankInput::Prompt {
        template,
        default_instruction,
      } => InputTokenizer::Prompt {
        tokenizer: PromptTokenizer::from_file(path, max_length, pad, *template)?,
        default_instruction: default_instruction.to_string(),
      },
    })
  }

  pub(crate) fn max_length(&self) -> usize {
    match self {
      InputTokenizer::Pair { tokenizer, .. } => tokenizer.max_length(),
      InputTokenizer::Prompt { tokenizer, .. } => tokenizer.max_length(),
    }
  }

  /// One padded batch of (query, document) pairs. A prompt input renders `instruction`, or its default one when
  /// the caller names none; an empty instruction renders empty. The caller has already refused an instruction for a
  /// pair input through `RerankInput::check_instruction`, so a pair input never sees one here.
  pub(crate) fn encode(
    &self,
    instruction: Option<&str>,
    pairs: &[(&str, &str)],
    device: &Device,
  ) -> Result<EncodedBatch> {
    match self {
      InputTokenizer::Pair {
        tokenizer,
        truncation,
      } => tokenizer.encode_pairs(pairs, *truncation, device),
      InputTokenizer::Prompt {
        tokenizer,
        default_instruction,
      } => tokenizer.encode(instruction.unwrap_or(default_instruction), pairs, device),
    }
  }

  /// Each pair's token count as `encode` builds it for the same instruction, with nothing padded.
  pub(crate) fn count(
    &self,
    instruction: Option<&str>,
    pairs: &[(&str, &str)],
  ) -> Result<Vec<usize>> {
    match self {
      InputTokenizer::Pair {
        tokenizer,
        truncation,
      } => tokenizer.count_pairs(pairs, *truncation),
      InputTokenizer::Prompt {
        tokenizer,
        default_instruction,
      } => tokenizer.count(instruction.unwrap_or(default_instruction), pairs),
    }
  }
}
