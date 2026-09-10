use std::time::Instant;

use anyhow::Result;
use candding::TextEmbedding;
use candding::device;

use super::common::device_from;
use super::common::dtype_from;
use crate::cli::BenchArgs;

/// Documents cycle through lengths of 8 to 200 words so batches mix short and long inputs.
fn synthetic_docs(count: usize) -> Vec<String> {
  (0..count)
    .map(|i| {
      let words = 8 + (i * 37) % 193;
      (0..words)
        .map(|w| format!("token{}", (w * 7 + i) % 1000))
        .collect::<Vec<_>>()
        .join(" ")
    })
    .collect()
}

pub fn run(args: BenchArgs) -> Result<()> {
  let mut builder = TextEmbedding::builder(&args.model).device(device_from(args.device)?);
  if let Some(dtype) = args.dtype {
    builder = builder.dtype(dtype_from(dtype));
  }
  let model = builder.build()?;
  let docs = synthetic_docs(args.docs);
  model.embed(&docs[..args.docs.min(8)], Some(8))?;
  println!(
    "model {} device {} dtype {} docs {}",
    args.model,
    device::describe(model.device()),
    model.dtype().as_str(),
    args.docs
  );
  for batch_size in args.batch_sizes {
    let start = Instant::now();
    model.embed(&docs, Some(batch_size))?;
    let secs = start.elapsed().as_secs_f64();
    println!(
      "batch {batch_size:>4}: {:>8.1} docs/s  {:>7.1} ms total",
      args.docs as f64 / secs,
      secs * 1000.0
    );
  }
  Ok(())
}
