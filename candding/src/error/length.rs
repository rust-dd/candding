//! Which length a `CanddingError::LengthTooSmall` refuses, and its message.

use crate::tokenizer::PromptTemplate;

/// The length `CanddingError::LengthTooSmall` refused, with the fixed tokens it had to leave room beside.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LengthKind {
  /// A `max_length` for one text, whose post-processor adds `added` special tokens.
  Text { added: usize },
  /// A `max_length` for a (query, document) pair, whose post-processor adds `added` special tokens.
  Pair { added: usize },
  /// A `max_length` for a prompt of `template`, whose fixed prefix and suffix encode to `prefix` and `suffix` ids.
  Prompt {
    template: PromptTemplate,
    prefix: usize,
    suffix: usize,
  },
  /// A `max_length` for a windowed input whose query is cut to `query_cap` ids.
  Windowed { query_cap: usize },
  /// A windowed input's query cap, which has to fit the `added` special tokens a query gets and one real token.
  QueryCap { added: usize },
}

/// The message names the minimum and what the fixed tokens take, so the remedy is in it.
pub(super) fn message(requested: &usize, minimum: &usize, kind: &LengthKind) -> String {
  let below = format!("{requested} is below the minimum {minimum}");
  match kind {
    LengthKind::Text { added } => format!(
      "max_length {below} for this tokenizer: its post-processor adds {added} special tokens to every text, and one real token has to fit beside them"
    ),
    LengthKind::Pair { added } => format!(
      "max_length {below} for a (query, document) pair with this tokenizer: its post-processor adds {added} special tokens to every pair, and one real token has to fit beside them"
    ),
    LengthKind::Prompt {
      template,
      prefix,
      suffix,
    } => format!(
      "max_length {below} for the {} prompt template with this tokenizer: its fixed prefix is {prefix} tokens and its suffix {suffix}, and one content token has to fit between them",
      template.name()
    ),
    LengthKind::Windowed { query_cap } => format!(
      "max_length {below} for a windowed input with query cap {query_cap}: it needs twice the cap, which the reference's own rerank asserts, and room for a document token beside the capped query and two separators"
    ),
    LengthKind::QueryCap { added } => format!(
      "query cap {below} for a windowed input with this tokenizer: its post-processor adds {added} special tokens to a query, and one real token has to fit beside them"
    ),
  }
}
