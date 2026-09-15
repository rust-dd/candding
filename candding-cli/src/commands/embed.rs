use anyhow::Result;
use candding::TextEmbedding;

use super::common::device_from;
use super::common::dtype_from;
use crate::cli::EmbedArgs;

pub fn run(args: EmbedArgs) -> Result<()> {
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
