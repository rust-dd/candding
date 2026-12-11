//! The `qwen2` pre-tokenizer named in Qwen3's GGUF is NFC plus this Unicode split and byte-level BPE.

use tokenizers::AddedToken;
use tokenizers::PaddingStrategy;
use tokenizers::SplitDelimiterBehavior;
use tokenizers::Tokenizer;
use tokenizers::models::bpe::BPE;
use tokenizers::models::bpe::Vocab;
use tokenizers::normalizers::unicode::NFC;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::Split;
use tokenizers::pre_tokenizers::split::SplitPattern;
use tokenizers::processors::template::TemplateProcessing;

use super::PadToken;
use super::TextTokenizer;
use super::tokenizer_error;
use crate::error::Result;
use crate::weights::gguf::Gguf;

const QWEN_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

impl TextTokenizer {
  pub(crate) fn from_qwen3_gguf(file: &Gguf, max_length: usize) -> Result<Self> {
    let value = |key| file.value(&format!("tokenizer.ggml.{key}"));
    if value("model")?.to_string()? != "gpt2" || value("pre")?.to_string()? != "qwen2" {
      return Err(tokenizer_error(
        "Qwen3 GGUF requires the qwen2 byte-level BPE pre-tokenizer",
      ));
    }
    if !value("add_eos_token")?.to_bool()? || value("add_bos_token")?.to_bool()? {
      return Err(tokenizer_error(
        "Qwen3 GGUF embeddings require a final EOS and no initial BOS",
      ));
    }
    let tokens = value("tokens")?.to_vec()?;
    let kinds = value("token_type")?.to_vec()?;
    if kinds.len() != tokens.len() {
      return Err(tokenizer_error(
        "GGUF tokens and token_type differ in length",
      ));
    }
    let mut vocab = Vocab::default();
    let mut added = Vec::new();
    for (id, (token, kind)) in tokens.iter().zip(kinds).enumerate() {
      let text = token.to_string()?;
      vocab.insert(text.clone(), id as u32);
      match kind.to_i32()? {
        1 => (), // GGML_TOKEN_TYPE_NORMAL
        kind @ (3 | 4) => added.push(AddedToken::from(text.clone(), kind == 3).normalized(false)),
        kind => {
          return Err(tokenizer_error(format!(
            "unsupported Qwen3 GGUF token type {kind}"
          )));
        }
      }
    }
    let merges = value("merges")?
      .to_vec()?
      .iter()
      .map(|item| {
        let pair = item
          .to_string()?
          .split_once(' ')
          .ok_or_else(|| tokenizer_error("invalid GGUF BPE merge"))?;
        Ok((pair.0.to_owned(), pair.1.to_owned()))
      })
      .collect::<Result<Vec<_>>>()?;
    let model = BPE::builder()
      .vocab_and_merges(vocab, merges)
      .build()
      .map_err(tokenizer_error)?;
    let mut tokenizer = Tokenizer::new(model);
    tokenizer
      .with_normalizer(Some(NFC))
      .map_err(tokenizer_error)?;
    let split = Split::new(
      SplitPattern::Regex(QWEN_SPLIT.into()),
      SplitDelimiterBehavior::Isolated,
      false,
    )
    .map_err(tokenizer_error)?;
    tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![
      split.into(),
      ByteLevel::new(false, false, false).into(),
    ])));
    tokenizer.add_tokens(added).map_err(tokenizer_error)?;
    let eos = value("eos_token_id")?.to_u32()?;
    let pad = value("padding_token_id")?.to_u32()?;
    let eos_name = tokens
      .get(eos as usize)
      .ok_or_else(|| tokenizer_error("GGUF EOS id is outside the vocabulary"))?
      .to_string()?
      .as_str();
    if pad as usize >= tokens.len() {
      return Err(tokenizer_error("GGUF padding id is outside the vocabulary"));
    }
    let post = TemplateProcessing::builder()
      .try_single(vec!["$A", eos_name])
      .map_err(tokenizer_error)?
      .special_tokens(vec![(eos_name, eos)])
      .build()
      .map_err(tokenizer_error)?;
    tokenizer.with_post_processor(Some(post));
    Self::from_tokenizer(
      tokenizer,
      max_length,
      PadToken::Id(pad),
      PaddingStrategy::BatchLongest,
      false,
    )
  }
}
