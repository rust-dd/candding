//! The four text tables `list-models` prints, one per catalog, each self-headed, with the cell helpers they share.
//! A table is built only when the filter selects a row of its catalog, and every enum cell is its serde name
//! (`serde_name`), the spelling `--json` and the site use.

use candding::Family;
use candding::RerankHead;
use candding::models::xlm_roberta_flash::PositionScheme;
use candding::registry;
use candding::registry::multi_vector;
use candding::registry::rerank;
use candding::registry::rerank::RerankInput;
use candding::registry::sparse;

use crate::commands::common::serde_kind;
use crate::commands::common::serde_name;

/// The dense table, or `None` when the filter selects no dense row.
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

/// A sparse row has no `dim`, `pooling` or `normalize`, so it cannot be a row in the dense table; it gets its own.
///
/// `vocab` and `max_len` print `n/a` for a `Computed` entry (`Qdrant/bm25` today) rather than its literal stored
/// values: `vocab_size` is `0`, which reads as a real, and wrong, vocabulary size rather than "there is no
/// vocabulary," and `default_max_length` is `usize::MAX`, which would blow out this column's own width and read
/// as a bug rather than "the reference does not truncate." Its dtype cells print the status's own serde name,
/// `not_applicable`, as every other status does.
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

/// A multi-vector row has no `dim` in the dense sense and no `vocab_size` in the sparse one: its own width is
/// `projection_out`, the row length every `MultiVectorEmbedding` this entry produces carries, shown here as
/// `in->out` since neither number alone explains the other. `cls`, `norm`, `reduce` and `qlen` are the four
/// facts neither other catalog can express: whether the classification row survives the head, whether every row
/// is L2-normalized, how `late_interaction_score_for` reduces the summed score, and the fixed row count a query is
/// padded to. `projection_bias`, `query_marker` and `document_marker` stay out of this table in favor of
/// `candding describe`, the same way the dense table omits `mrl`/`query_template`.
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

/// A rerank row scores a (query, document) pair rather than embedding one text, so it has no `dim`, `vocab` or
/// `width`: `family` and `head` name the architecture, `family_cell` adding a flash encoder's position scheme and
/// `head_cell` a logit-score head's unembedding,
/// `activation` says whether the score `candding rerank` prints
/// is a raw logit (`identity`) or a probability (`sigmoid`), `input` what the model reads, `input_cell`'s
/// `<kind>:<detail>`, and `default` the dtype the builder loads when none is requested, as in the dense table.
/// `alibi_variant` stays out of the table in favor of `candding describe`, the same way the multi-vector table
/// leaves its markers there.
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

/// A rerank family as its serde name, and a flash family as `xlm_roberta_flash:<scheme>`, `rotary` or `absolute`, each
/// half its serde spelling: the scheme is the flash encoder's one per-checkpoint fact the family name leaves open.
pub(super) fn family_cell(family: Family, position_scheme: Option<PositionScheme>) -> String {
  match position_scheme {
    Some(scheme) => format!("{}:{}", serde_name(family), serde_name(scheme)),
    None => serde_name(family),
  }
}

/// A rerank head as its kind, and a logit-score head as `logit_score:<unembedding>`, `tied` or `untied`, each half its
/// serde spelling. The head's token ids stay in `candding describe`.
pub(super) fn head_cell(head: RerankHead) -> String {
  match head {
    RerankHead::LogitScore { unembedding, .. } => {
      format!("{}:{}", serde_kind(head), serde_name(unembedding))
    }
    RerankHead::BertPooler | RerankHead::RobertaClassificationHead => serde_kind(head),
  }
}

/// A rerank input as `<kind>:<detail>`, each half its serde spelling: `pair:longest_first` for a segment pair and
/// its truncation policy, `prompt:qwen3_reranker` for a prompt and its template, and
/// `windowed:query_cap=512,overlap=80` for a windowed pair and its two numbers under their field names. A prompt's
/// default instruction stays in `candding describe`.
pub(super) fn input_cell(input: &RerankInput) -> String {
  let detail = match input {
    RerankInput::Pair { truncation } => serde_name(truncation),
    RerankInput::Prompt { template, .. } => serde_name(template),
    RerankInput::Windowed { query_cap, overlap } => {
      format!("query_cap={query_cap},overlap={overlap}")
    }
  };
  format!("{}:{detail}", serde_kind(input))
}

/// One dtype's row, compact when cpu, metal and cuda agree — every dense entry but the handful whose numbers or
/// device support genuinely differ by device — and spelled out cell by cell when they do not.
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

/// The three dtype cells of one row, the same for every table.
pub(super) fn dtype_cells(dtype_backends: &candding::DtypeBackendSupport) -> String {
  format!(
    "{} {} {}",
    dtype_cell("f32", dtype_backends.f32),
    dtype_cell("f16", dtype_backends.f16),
    dtype_cell("bf16", dtype_backends.bf16)
  )
}

/// Ids whose bf16 processor cell is anything but `unsupported`: `Qdrant/bm25`'s `not_applicable`, and no row that
/// computes on a processor.
pub(super) fn bf16_exceptions<'a>(
  rows: impl Iterator<Item = (&'a str, candding::BackendSupport)>,
) -> Vec<&'a str> {
  rows
    .filter(|(_, bf16)| bf16.cpu != candding::Support::Unsupported)
    .map(|(id, _)| id)
    .collect()
}

/// Printed once under each table rather than in every row: each row's own bf16 cell already reads
/// `cpu:unsupported`, and this names the reason.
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
