use anyhow::Result;
use candding::SparseEmbedding;
use candding::SparseTextEmbedding;
use candding::TextEmbedding;

use super::common::device_from;
use super::common::dtype_from;
use crate::cli::EmbedArgs;

pub fn run(args: EmbedArgs) -> Result<()> {
  if args.sparse {
    return run_sparse(args);
  }
  let mut builder = TextEmbedding::builder(&args.model).device(device_from(args.device)?);
  if let Some(dtype) = args.dtype {
    builder = builder.dtype(dtype_from(dtype));
  }
  if let Some(max_length) = args.max_length {
    builder = builder.max_length(max_length);
  }
  if args.no_normalize {
    builder = builder.normalize(false);
  }
  let model = builder.build()?;
  if args.count {
    let counts = match (args.query, args.passage) {
      (true, _) => model.query_token_count(&args.texts)?,
      (_, true) => model.passage_token_count(&args.texts)?,
      _ => model.token_count(&args.texts)?,
    };
    for (text, count) in args.texts.iter().zip(counts) {
      println!("{count}\t{text}");
    }
    return Ok(());
  }
  let rows = match (args.query, args.passage, args.dim) {
    (true, _, Some(dim)) => model.query_embed_dim(&args.texts, dim, None)?,
    (true, _, None) => model.query_embed(&args.texts, None)?,
    (_, true, Some(dim)) => model.passage_embed_dim(&args.texts, dim, None)?,
    (_, true, None) => model.passage_embed(&args.texts, None)?,
    (_, _, Some(dim)) => model.embed_dim(&args.texts, dim, None)?,
    _ => model.embed(&args.texts, None)?,
  };
  if args.json {
    println!("{}", serde_json::to_string(&rows)?);
    return Ok(());
  }
  for row in rows {
    let line: Vec<String> = row.iter().map(|v| format!("{v:.6}")).collect();
    println!("{}", line.join(" "));
  }
  Ok(())
}

fn run_sparse(args: EmbedArgs) -> Result<()> {
  let mut builder = SparseTextEmbedding::builder(&args.model).device(device_from(args.device)?);
  if let Some(dtype) = args.dtype {
    builder = builder.dtype(dtype_from(dtype));
  }
  if let Some(max_length) = args.max_length {
    builder = builder.max_length(max_length);
  }
  let model = builder.build()?;
  if args.count {
    let counts = model.token_count(&args.texts)?;
    for (text, count) in args.texts.iter().zip(counts) {
      println!("{count}\t{text}");
    }
    return Ok(());
  }
  let rows = model.embed(&args.texts, None)?;
  if args.json {
    let json_rows: Vec<serde_json::Value> = rows
      .iter()
      .map(|row| serde_json::json!({ "indices": &row.indices, "values": &row.values }))
      .collect();
    println!("{}", serde_json::to_string(&json_rows)?);
    return Ok(());
  }
  let width = terminal_width();
  for row in &rows {
    println!("{}", format_capped(row, width));
  }
  Ok(())
}

/// `id:weight` pairs, sorted by descending weight (ties broken by ascending index, for a deterministic line),
/// and appended only while the growing line still fits in `width`. The first pair is always kept even if it
/// alone overflows: a capped line that shows nothing is worse than one that runs long by one token.
fn format_capped(row: &SparseEmbedding, width: usize) -> String {
  let mut pairs: Vec<(u32, f32)> = row
    .indices
    .iter()
    .copied()
    .zip(row.values.iter().copied())
    .collect();
  pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
  let mut line = String::new();
  for (index, value) in pairs {
    let token = format!("{index}:{value:.6}");
    let separator = usize::from(!line.is_empty());
    if !line.is_empty() && line.len() + separator + token.len() > width {
      break;
    }
    if !line.is_empty() {
      line.push(' ');
    }
    line.push_str(&token);
  }
  line
}

/// No crate in this workspace reads the terminal size, and none may be added for it: `COLUMNS` is what an
/// interactive shell exports, and a non-interactive one (a pipe, a CI log) has no width to report at all, so 80
/// — the conventional terminal default — is the fallback rather than an error.
const DEFAULT_TERMINAL_WIDTH: usize = 80;

fn terminal_width() -> usize {
  std::env::var("COLUMNS")
    .ok()
    .and_then(|value| value.trim().parse::<usize>().ok())
    .filter(|&width| width > 0)
    .unwrap_or(DEFAULT_TERMINAL_WIDTH)
}
