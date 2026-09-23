//! The four text tables `list-models` prints, one per catalog, each self-headed and separated by a blank line,
//! with the cell helpers they share.

use candding::registry;
use candding::registry::multi_vector;
use candding::registry::rerank;
use candding::registry::sparse;

/// The dense table prints its header even when a `--phase` filter selects no dense row, as it always has; the
/// bf16 note prints only under rows.
pub(super) fn print_dense_table(models: Vec<registry::ModelDescriptor>) {
  println!(
    "{:<62} {:>5} {:<10} {:>7} {:>5} {:<8} {:<40} license",
    "model", "dim", "pooling", "max_len", "phase", "default", "dtypes"
  );
  let note = (!models.is_empty()).then(|| {
    bf16_note(&bf16_exceptions(
      models
        .iter()
        .map(|m| (m.id.as_str(), m.dtype_backends.bf16)),
    ))
  });
  for model in models {
    let pooling = format!("{:?}", model.pooling).to_ascii_lowercase();
    let dtypes = dtype_cells(&model.dtype_backends);
    println!(
      "{:<62} {:>5} {:<10} {:>7} {:>5} {:<8} {:<40} {}",
      model.id,
      model.dim,
      pooling,
      model.default_max_length,
      model.phase,
      model.default_dtype.as_str(),
      dtypes,
      model.license
    );
  }
  if let Some(note) = note {
    println!("{note}");
  }
}

/// A sparse row has no `dim`, `pooling` or `normalize`, so it cannot be a row in the dense table above; this
/// prints as a second table with its own header, and only when the filter actually selects a sparse entry, so
/// a dense-only phase prints nothing new below its own table.
///
/// `vocab` and `max_len` print `n/a` for a `Computed` entry (`Qdrant/bm25` today) rather than its literal stored
/// values: `vocab_size` is `0`, which reads as a real, and wrong, vocabulary size rather than "there is no
/// vocabulary," and `default_max_length` is `usize::MAX`, which would blow out this column's own width and read
/// as a bug rather than "the reference does not truncate." `dtypes` goes through the dense table's own
/// `dtype_cell`, `Computed` included: a row whose cpu, metal and cuda agree prints compactly, and `status`'s own
/// lowercased `Support::NotApplicable` renders as `n/a`, so a `Computed` row's three dtype cells read
/// `f32:n/a f16:n/a bf16:n/a`, the same as its `n/a` vocabulary and length rather than a fourth,
/// differently-spelled way of saying the same thing.
pub(super) fn print_sparse_table(models: Vec<sparse::SparseDescriptor>) {
  if models.is_empty() {
    return;
  }
  println!();
  println!(
    "{:<62} {:<10} {:>8} {:>7} {:>5} {:<40} license",
    "model", "head", "vocab", "max_len", "phase", "dtypes"
  );
  let note = bf16_note(&bf16_exceptions(
    models
      .iter()
      .map(|m| (m.id.as_str(), m.dtype_backends.bf16)),
  ));
  for model in models {
    let computed = model.computation == candding::SparseComputation::Computed;
    let head = format!("{:?}", model.head).to_ascii_lowercase();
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
    let dtypes = dtype_cells(&model.dtype_backends);
    println!(
      "{:<62} {:<10} {:>8} {:>7} {:>5} {:<40} {}",
      model.id, head, vocab, max_len, model.phase, dtypes, model.license
    );
  }
  println!("{note}");
}

/// A multi-vector row has no `dim` in the dense sense and no `vocab_size` in the sparse one: its own width is
/// `projection_out`, the row length every `MultiVectorEmbedding` this entry produces carries, shown here as
/// `in->out` since neither number alone explains the other. `cls`, `norm`, `reduce` and `qlen` are the four
/// facts this milestone's own brief singles out as the ones neither existing catalog can express at all:
/// whether the classification row survives the head, whether every row is L2-normalized, how
/// `late_interaction_score_for` reduces the summed score, and the fixed row count a query is padded to.
/// `projection_bias`, `query_marker` and `document_marker` are real per-entry facts too, but they stay out of
/// this table in favor of `candding describe`, the same way the dense table omits `mrl`/`query_template` and
/// the sparse table omits `gated`.
pub(super) fn print_multi_vector_table(models: Vec<multi_vector::MultiVectorDescriptor>) {
  if models.is_empty() {
    return;
  }
  println!();
  println!(
    "{:<62} {:<16} {:<11} {:<5} {:<5} {:<18} {:>5} {:>7} {:>5} {:<40} license",
    "model", "head", "width", "cls", "norm", "reduce", "qlen", "max_len", "phase", "dtypes"
  );
  let note = bf16_note(&bf16_exceptions(
    models
      .iter()
      .map(|m| (m.id.as_str(), m.dtype_backends.bf16)),
  ));
  for model in models {
    let head = format!("{:?}", model.head).to_ascii_lowercase();
    let width = format!("{}->{}", model.projection_in, model.projection_out);
    let reduce = format!("{:?}", model.score_reduction).to_ascii_lowercase();
    let qlen = model
      .query_length
      .map(|n| n.to_string())
      .unwrap_or_else(|| "-".to_string());
    let dtypes = dtype_cells(&model.dtype_backends);
    println!(
      "{:<62} {:<16} {:<11} {:<5} {:<5} {:<18} {:>5} {:>7} {:>5} {:<40} {}",
      model.id,
      head,
      width,
      model.keeps_cls_row,
      model.normalize,
      reduce,
      qlen,
      model.default_max_length,
      model.phase,
      dtypes,
      model.license
    );
  }
  println!("{note}");
}

/// A rerank row scores a (query, document) pair rather than embedding one text, so it has no `dim`, `vocab` or
/// `width`: `family` and `head` name the architecture, `activation` says whether the score `candding rerank` prints
/// is a raw logit (`identity`) or a probability (`sigmoid`), and `truncation` how a pair over `max_len` is cut.
/// `alibi_variant` stays out of the table in favor of `candding describe`, the same way the multi-vector table
/// leaves its markers there.
pub(super) fn print_rerank_table(models: Vec<rerank::RerankDescriptor>) {
  if models.is_empty() {
    return;
  }
  println!();
  println!(
    "{:<62} {:<10} {:<25} {:<10} {:<28} {:>7} {:>5} {:<40} license",
    "model", "family", "head", "activation", "truncation", "max_len", "phase", "dtypes"
  );
  let note = bf16_note(&bf16_exceptions(
    models
      .iter()
      .map(|m| (m.id.as_str(), m.dtype_backends.bf16)),
  ));
  for model in models {
    println!(
      "{:<62} {:<10} {:<25} {:<10} {:<28} {:>7} {:>5} {:<40} {}",
      model.id,
      lowercase_debug(model.family),
      lowercase_debug(model.head),
      lowercase_debug(model.score_activation),
      lowercase_debug(model.pair_truncation),
      model.default_max_length,
      model.phase,
      dtype_cells(&model.dtype_backends),
      model.license
    );
  }
  println!("{note}");
}

/// The `format!("{:?}").to_ascii_lowercase()` spelling every table uses for an enum cell.
fn lowercase_debug(value: impl std::fmt::Debug) -> String {
  format!("{value:?}").to_ascii_lowercase()
}

/// `NotApplicable` renders as `n/a`, matching `print_sparse_table`'s own `vocab`/`max_len` cells for the same
/// row, rather than the derived-`Debug` `notapplicable` every other variant's lowercased name would otherwise
/// read as here — one unbroken word that reads as a typo next to `verified`/`untested`/`unsupported`.
pub(super) fn status(support: candding::Support) -> String {
  if support == candding::Support::NotApplicable {
    return "n/a".to_string();
  }
  format!("{support:?}").to_ascii_lowercase()
}

/// One dtype's row, compact when cpu, metal and cuda agree — every dense entry but the handful whose numbers or
/// device support genuinely differ by device — and spelled out cell by cell when they do not, so this table
/// keeps the common row exactly as narrow as it was under the old flat shape without hiding the axis this
/// milestone added for the entries that actually use it.
fn dtype_cell(name: &str, row: candding::BackendSupport) -> String {
  if row.cpu == row.metal && row.metal == row.cuda {
    format!("{name}:{}", status(row.cpu))
  } else {
    format!(
      "{name}(cpu:{} metal:{} cuda:{})",
      status(row.cpu),
      status(row.metal),
      status(row.cuda)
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

/// Ids whose bf16 processor cell is anything but `unsupported`: `Qdrant/bm25`'s `n/a`, and no row that computes on
/// a processor.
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
    format!(" except {} (n/a)", exceptions.join(", "))
  };
  format!(
    "note: bf16 is refused on the cpu for every entry above{except}; candle has no cpu bf16 matmul"
  )
}

#[cfg(test)]
mod tests;
