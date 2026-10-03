use candding::RerankHead;
use candding::registry::rerank;
use candding::registry::rerank::RerankInput;

use crate::commands::common::serde_kind;
use crate::commands::common::serde_name;

pub(super) fn rerank_lines(descriptor: &rerank::RerankDescriptor) -> Vec<String> {
  let mut lines = vec![
    format!("id: {}", descriptor.id),
    format!("family: {}", serde_name(descriptor.family)),
    format!("head: {}", serde_kind(descriptor.head)),
  ];
  lines.extend(head_lines(descriptor.head));
  lines.extend([
    format!(
      "score activation: {}",
      serde_name(descriptor.score_activation)
    ),
    format!("input: {}", serde_kind(&descriptor.input)),
  ]);
  lines.extend(input_lines(&descriptor.input));
  lines.extend([
    format!(
      "alibi variant: {}",
      descriptor
        .alibi_variant
        .map_or_else(|| "none".to_string(), serde_name)
    ),
    format!(
      "position scheme: {}",
      descriptor
        .position_scheme
        .map_or_else(|| "none".to_string(), serde_name)
    ),
    format!("max length: {}", descriptor.default_max_length),
    format!("license: {}", descriptor.license),
    format!("size: {:.2} GB", descriptor.size_gb),
    format!("phase: {}", descriptor.phase),
    format!("weights: {}", serde_name(descriptor.weights)),
    format!("gated: {}", descriptor.gated),
    super::backends_line(&descriptor.backends),
    format!("default dtype: {}", descriptor.default_dtype.as_str()),
  ]);
  lines.extend(super::dtype_lines(&descriptor.dtype_backends));
  lines
}

pub(super) fn head_lines(head: RerankHead) -> Vec<String> {
  match head {
    RerankHead::LogitScore {
      true_token_id,
      false_token_id,
      unembedding,
    } => vec![
      format!("true token id: {true_token_id}"),
      format!("false token id: {false_token_id}"),
      format!("unembedding: {}", serde_name(unembedding)),
    ],
    _ => Vec::new(),
  }
}

pub(super) fn input_lines(input: &RerankInput) -> Vec<String> {
  match input {
    RerankInput::Pair { truncation } => {
      vec![format!("pair truncation: {}", serde_name(truncation))]
    }
    RerankInput::Prompt {
      template,
      default_instruction,
    } => vec![
      format!("prompt template: {}", serde_name(template)),
      format!("default instruction: {default_instruction}"),
    ],
    RerankInput::Windowed { query_cap, overlap } => vec![
      format!("query cap: {query_cap}"),
      format!("window overlap: {overlap}"),
    ],
    _ => Vec::new(),
  }
}
