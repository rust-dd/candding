use candding::registry::multi_vector;

use crate::commands::common::serde_name;

/// The fields a multi-vector entry actually has: no `dim`, `pooling` or `normalize` in the dense sense (its own
/// shape is a projection with an input width, an output width and a bias, not one pooled number) and no
/// `vocab_size` (nothing here indexes a shared vocabulary). `query marker`/`document marker`/`query length` print
/// `-` for `BAAI/bge-m3`, whose own head marks no such contract, rather than a blank line or a `None` that reads as
/// a bug — the same `-` convention the dense section already uses for an absent template. `position scheme` prints
/// the flash family's stored scheme, `none` for every other family, as the rerank section prints it.
pub(super) fn multi_vector_lines(descriptor: &multi_vector::MultiVectorDescriptor) -> Vec<String> {
  let mut lines = vec![
    format!("id: {}", descriptor.id),
    format!("family: {}", serde_name(descriptor.family)),
    format!(
      "position scheme: {}",
      descriptor
        .position_scheme
        .map_or_else(|| "none".to_string(), serde_name)
    ),
    format!("head: {}", serde_name(descriptor.head)),
    format!("max length: {}", descriptor.default_max_length),
    format!("keeps classification row: {}", descriptor.keeps_cls_row),
    format!(
      "projection: {} -> {} (bias: {})",
      descriptor.projection_in, descriptor.projection_out, descriptor.projection_bias
    ),
    format!("normalize: {}", descriptor.normalize),
    format!(
      "score reduction: {}",
      serde_name(descriptor.score_reduction)
    ),
    format!(
      "query marker: {}",
      descriptor.query_marker.as_deref().unwrap_or("-")
    ),
    format!(
      "document marker: {}",
      descriptor.document_marker.as_deref().unwrap_or("-")
    ),
    format!(
      "query length: {}",
      descriptor
        .query_length
        .map(|n| n.to_string())
        .unwrap_or_else(|| "-".to_string())
    ),
    format!(
      "attends to its own mask tokens: {}",
      descriptor.attends_to_mask_tokens
    ),
    format!("license: {}", descriptor.license),
    format!("size: {:.2} GB", descriptor.size_gb),
    format!("phase: {}", descriptor.phase),
    format!("weights: {}", serde_name(descriptor.weights)),
    format!("gated: {}", descriptor.gated),
    super::backends_line(&descriptor.backends),
  ];
  lines.extend(super::dtype_lines(&descriptor.dtype_backends));
  lines
}
