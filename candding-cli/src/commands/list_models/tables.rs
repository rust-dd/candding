//! One text table per catalog; every enum cell is its serde name, as `--json` spells it.

use candding::Family;
use candding::PositionScheme;
use candding::RerankHead;
use candding::registry;
use candding::registry::multi_vector;
use candding::registry::rerank;
use candding::registry::rerank::RerankInput;
use candding::registry::sparse;

use crate::commands::common::serde_kind;
use crate::commands::common::serde_name;

pub(super) fn dense_table(models: &[registry::ModelDescriptor]) -> Option<String> {
  if models.is_empty() {
    return None;
  }
  let mut lines = vec![format!(
    "{:<62} {:>5} {:<10} {:>7} {:>5} {:<8} {:<40} license",
    "model", "dim", "pooling", "max_len", "phase", "default", "dtypes"
  )];
  for model in models {
    lines.push(format!(
      "{:<62} {:>5} {:<10} {:>7} {:>5} {:<8} {:<40} {}",
      model.id,
      model.dim,
      serde_name(model.pooling),
      model.default_max_length,
      model.phase,
      model.default_dtype.as_str(),
      dtype_cells(&model.dtype_backends),
      model.license
    ));
  }
  lines.push(bf16_note(&bf16_exceptions(
    models
      .iter()
      .map(|m| (m.id.as_str(), m.dtype_backends.bf16)),
  )));
  Some(lines.join("\n"))
}

/// A `Computed` entry prints `n/a` for vocab and max length, where its stored `0` and `usize::MAX` would mislead.
pub(super) fn sparse_table(models: &[sparse::SparseDescriptor]) -> Option<String> {
  if models.is_empty() {
    return None;
  }
  let mut lines = vec![format!(
    "{:<62} {:<11} {:>8} {:>7} {:>5} {:<40} license",
    "model", "head", "vocab", "max_len", "phase", "dtypes"
  )];
  for model in models {
    let computed = model.computation == candding::SparseComputation::Computed;
    let vocab = if computed {
      "n/a".to_string()
    } else {
      model.vocab_size.to_string()
    };
    let max_len = if computed {
      "n/a".to_string()
    } else {
      model.default_max_length.to_string()
    };
    lines.push(format!(
      "{:<62} {:<11} {:>8} {:>7} {:>5} {:<40} {}",
      model.id,
      serde_name(model.head),
      vocab,
      max_len,
      model.phase,
      dtype_cells(&model.dtype_backends),
      model.license
    ));
  }
  lines.push(bf16_note(&bf16_exceptions(
    models
      .iter()
      .map(|m| (m.id.as_str(), m.dtype_backends.bf16)),
  )));
  Some(lines.join("\n"))
}

pub(super) fn multi_vector_table(models: &[multi_vector::MultiVectorDescriptor]) -> Option<String> {
  if models.is_empty() {
    return None;
  }
  let mut lines = vec![format!(
    "{:<62} {:<16} {:<11} {:<5} {:<5} {:<20} {:>5} {:>7} {:>5} {:<40} license",
    "model", "head", "width", "cls", "norm", "reduce", "qlen", "max_len", "phase", "dtypes"
  )];
  for model in models {
    let qlen = model
      .query_length
      .map(|n| n.to_string())
      .unwrap_or_else(|| "-".to_string());
    lines.push(format!(
      "{:<62} {:<16} {:<11} {:<5} {:<5} {:<20} {:>5} {:>7} {:>5} {:<40} {}",
      model.id,
      serde_name(model.head),
      format!("{}->{}", model.projection_in, model.projection_out),
      model.keeps_cls_row,
      model.normalize,
      serde_name(model.score_reduction),
      qlen,
      model.default_max_length,
      model.phase,
      dtype_cells(&model.dtype_backends),
      model.license
    ));
  }
  lines.push(bf16_note(&bf16_exceptions(
    models
      .iter()
      .map(|m| (m.id.as_str(), m.dtype_backends.bf16)),
  )));
  Some(lines.join("\n"))
}

pub(super) fn rerank_table(models: &[rerank::RerankDescriptor]) -> Option<String> {
  if models.is_empty() {
    return None;
  }
  let mut lines = vec![format!(
    "{:<62} {:<26} {:<27} {:<10} {:<37} {:>7} {:>5} {:<8} {:<40} license",
    "model", "family", "head", "activation", "input", "max_len", "phase", "default", "dtypes"
  )];
  for model in models {
    lines.push(format!(
      "{:<62} {:<26} {:<27} {:<10} {:<37} {:>7} {:>5} {:<8} {:<40} {}",
      model.id,
      family_cell(model.family, model.position_scheme),
      head_cell(model.head),
      serde_name(model.score_activation),
      input_cell(&model.input),
      model.default_max_length,
      model.phase,
      model.default_dtype.as_str(),
      dtype_cells(&model.dtype_backends),
      model.license
    ));
  }
  lines.push(bf16_note(&bf16_exceptions(
    models
      .iter()
      .map(|m| (m.id.as_str(), m.dtype_backends.bf16)),
  )));
  Some(lines.join("\n"))
}

pub(super) fn family_cell(family: Family, position_scheme: Option<PositionScheme>) -> String {
  match position_scheme {
    Some(scheme) => format!("{}:{}", serde_name(family), serde_name(scheme)),
    None => serde_name(family),
  }
}

pub(super) fn head_cell(head: RerankHead) -> String {
  match head {
    RerankHead::LogitScore { unembedding, .. } => {
      format!("{}:{}", serde_kind(head), serde_name(unembedding))
    }
    _ => serde_kind(head),
  }
}

pub(super) fn input_cell(input: &RerankInput) -> String {
  let detail = match input {
    RerankInput::Pair { truncation } => serde_name(truncation),
    RerankInput::Prompt { template, .. } => serde_name(template),
    RerankInput::Windowed { query_cap, overlap } => {
      format!("query_cap={query_cap},overlap={overlap}")
    }
    _ => return serde_kind(input),
  };
  format!("{}:{detail}", serde_kind(input))
}

fn dtype_cell(name: &str, row: candding::BackendSupport) -> String {
  if row.cpu == row.metal && row.metal == row.cuda {
    format!("{name}:{}", serde_name(row.cpu))
  } else {
    format!(
      "{name}(cpu:{} metal:{} cuda:{})",
      serde_name(row.cpu),
      serde_name(row.metal),
      serde_name(row.cuda)
    )
  }
}

pub(super) fn dtype_cells(dtype_backends: &candding::DtypeBackendSupport) -> String {
  format!(
    "{} {} {}",
    dtype_cell("f32", dtype_backends.f32),
    dtype_cell("f16", dtype_backends.f16),
    dtype_cell("bf16", dtype_backends.bf16)
  )
}

pub(super) fn bf16_exceptions<'a>(
  rows: impl Iterator<Item = (&'a str, candding::BackendSupport)>,
) -> Vec<&'a str> {
  rows
    .filter(|(_, bf16)| bf16.cpu != candding::Support::Unsupported)
    .map(|(id, _)| id)
    .collect()
}

pub(super) fn bf16_note(exceptions: &[&str]) -> String {
  let except = if exceptions.is_empty() {
    String::new()
  } else {
    format!(" except {} (not_applicable)", exceptions.join(", "))
  };
  format!(
    "note: bf16 is refused on the cpu for every entry above{except}; candle has no cpu bf16 matmul"
  )
}

#[cfg(test)]
mod tests;
