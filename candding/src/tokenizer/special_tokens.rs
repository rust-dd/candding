//! Resolving a checkpoint's own special-token names from its published config, rather than assuming a shared
//! literal every family happens to use. Split out of `tokenizer.rs` once `read_mask_token` pushed that file over
//! the house 300-line cap — nothing here changed behaviour, only moved; every item is re-exported from
//! `tokenizer.rs` so `crate::tokenizer::{PadToken, read_pad_token, read_mask_token}` are unaffected by which file
//! defines them.

use std::fs;
use std::path::Path;

use serde::Deserialize;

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
  #[serde(default)]
  mask_token: Option<PadTokenField>,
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

/// The token a fixed-length query tokenizer fills its own padding positions with, past a query's real content —
/// resolved from a checkpoint's own `tokenizer_config.json`, the same file `read_pad_token` already reads,
/// because the name is not always the literal `"[MASK]"`: `jinaai/jina-colbert-v2`'s own SentencePiece
/// vocabulary names it `<mask>`, XLM-RoBERTa's own convention (`tokenizer_config.json`'s own `mask_token` key,
/// measured directly), where every BERT-family checkpoint this crate has multi-vector-ported so far names it
/// `[MASK]`. Falls back to that literal when the file names no `mask_token` at all, which is a strict
/// generalization of `embed::multi_vector::build::build_query_tokenizer`'s own hardcoded value before this
/// function existed, not a behaviour change for either already-shipped `colbert-ir/colbertv2.0`/`answerdotai/
/// answerai-colbert-small-v1` checkpoint.
pub fn read_mask_token(tokenizer_config: Option<&Path>) -> Result<String> {
  if let Some(path) = tokenizer_config {
    let tc: TokenizerConfig = serde_json::from_str(&fs::read_to_string(path)?)?;
    if let Some(field) = tc.mask_token {
      return Ok(match field {
        PadTokenField::Plain(name) => name,
        PadTokenField::Added { content } => content,
      });
    }
  }
  Ok("[MASK]".to_string())
}
