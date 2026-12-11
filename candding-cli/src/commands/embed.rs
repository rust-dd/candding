use anyhow::Result;
use candding::ImageEmbedding;
use candding::MultiVectorTextEmbedding;
use candding::SparseEmbedding;
use candding::SparseTextEmbedding;
use candding::TextEmbedding;

use super::common::device_from;
use super::common::dtype_from;
use super::common::terminal_width;
use crate::cli::EmbedArgs;

pub fn run(args: EmbedArgs) -> Result<()> {
  if args.image {
    let mut builder = ImageEmbedding::builder(&args.model)
      .device(device_from(args.device)?)
      .normalize(!args.no_normalize);
    if let Some(dtype) = args.dtype {
      builder = builder.dtype(dtype_from(dtype));
    }
    return print_vectors(builder.build()?.embed(&args.texts, None)?, args.json);
  }
  if args.sparse {
    return run_sparse(args);
  }
  if args.multi_vector {
    return run_multi_vector(args);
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
  print_vectors(rows, args.json)
}

fn print_vectors(rows: Vec<Vec<f32>>, json: bool) -> Result<()> {
  if json {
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

fn run_multi_vector(args: EmbedArgs) -> Result<()> {
  let mut builder =
    MultiVectorTextEmbedding::builder(&args.model).device(device_from(args.device)?);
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
    let counts = model.token_count(&args.texts)?;
    for (text, count) in args.texts.iter().zip(counts) {
      println!("{count}\t{text}");
    }
    return Ok(());
  }
  let rows = if args.query {
    model.query_embed(&args.texts, None)?
  } else {
    model.embed(&args.texts, None)?
  };
  if args.json {
    let json_rows: Vec<Vec<Vec<f32>>> = rows
      .iter()
      .map(|embedding| embedding.rows().map(<[f32]>::to_vec).collect())
      .collect();
    println!("{}", serde_json::to_string(&json_rows)?);
    return Ok(());
  }
  for embedding in &rows {
    println!("{} rows x {}", embedding.row_count(), embedding.dim());
  }
  Ok(())
}

/// The first pair always prints, even alone past `width`: an empty line is worse than one token too long.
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

#[cfg(test)]
mod tests {
  use clap::Parser;

  use crate::cli::Cli;
  use crate::cli::Command;

  #[test]
  fn multi_vector_takes_no_normalize() {
    let words = [
      "candding",
      "embed",
      "m",
      "t",
      "--multi-vector",
      "--no-normalize",
    ];
    let Command::Embed(args) = Cli::try_parse_from(words).unwrap().command else {
      panic!("not embed");
    };
    assert!(args.multi_vector && args.no_normalize);
  }
}
