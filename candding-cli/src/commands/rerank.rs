//! Prints each score as the head reports it, a raw logit or a probability, applying no activation.

use std::cmp::Reverse;

use anyhow::Result;
use candding::RerankScore;
use candding::TextCrossEncoder;
use candding::TextCrossEncoderBuilder;
use candding::registry::rerank;
use serde::Serialize;

use super::common::device_from;
use super::common::dtype_from;
use super::common::terminal_width;
use crate::cli::RerankArgs;

pub fn run(args: RerankArgs) -> Result<()> {
  let model = builder(&args)?.build()?;
  for line in output(&model, &args, terminal_width())? {
    println!("{line}");
  }
  Ok(())
}

/// Refuses `--instruction` for a registered pair entry before anything is fetched or loaded.
fn builder(args: &RerankArgs) -> Result<TextCrossEncoderBuilder> {
  if let Some(descriptor) = rerank::lookup(&args.model) {
    let instruction = args.instruction.as_deref();
    descriptor
      .input
      .check_instruction(&descriptor.id, instruction)?;
  }
  let mut builder = TextCrossEncoder::builder(&args.model).device(device_from(args.device)?);
  if let Some(dtype) = args.dtype {
    builder = builder.dtype(dtype_from(dtype));
  }
  if let Some(max_length) = args.max_length {
    builder = builder.max_length(max_length);
  }
  if let Some(batch_size) = args.batch_size {
    builder = builder.batch_size(batch_size);
  }
  Ok(builder)
}

/// `--instruction` reaches the library unchanged, so an empty one renders empty.
fn output(model: &TextCrossEncoder, args: &RerankArgs, width: usize) -> Result<Vec<String>> {
  let (query, documents) = (args.query.as_str(), args.documents.as_slice());
  let instruction = args.instruction.as_deref();
  if args.count {
    let counts = match instruction {
      Some(instruction) => {
        model.pair_token_count_with_instruction(query, documents, instruction)?
      }
      None => model.pair_token_count(query, documents)?,
    };
    let lines = counts.iter().zip(documents).enumerate();
    return Ok(
      lines
        .map(|(index, (count, document))| line(index, &count.to_string(), document, width))
        .collect(),
    );
  }
  let scores = match instruction {
    Some(instruction) => model.rerank_with_instruction(query, documents, instruction, None)?,
    None => model.rerank(query, documents, None)?,
  };
  let ranked = ranked(&scores);
  if args.json {
    return Ok(vec![json(&ranked)?]);
  }
  let lines = ranked.into_iter().map(|(index, score)| {
    let value = format!("{:.6}", score.value());
    line(index, &value, &documents[index], width)
  });
  Ok(lines.collect())
}

/// Best first: `RerankScore`'s `Ord` keeps ties in input order and ranks a NaN of either sign last.
fn ranked(scores: &[RerankScore]) -> Vec<(usize, RerankScore)> {
  let mut ranked: Vec<(usize, RerankScore)> = scores.iter().copied().enumerate().collect();
  ranked.sort_by_key(|&(_, score)| Reverse(score));
  ranked
}

#[derive(Serialize)]
struct Ranked {
  index: usize,
  score: f32,
}

/// `score` serializes from the `f32` itself, the shortest decimal that reads back as the same value.
fn json(ranked: &[(usize, RerankScore)]) -> serde_json::Result<String> {
  let rows: Vec<Ranked> = ranked
    .iter()
    .map(|&(index, score)| Ranked {
      index,
      score: score.value(),
    })
    .collect();
  serde_json::to_string(&rows)
}

const TAB_STOP: usize = 8;

/// Measures the document in UTF-8 bytes, as `embed --sparse` does, which never undercounts terminal columns.
fn line(index: usize, value: &str, document: &str, width: usize) -> String {
  let mut out = format!("{index}\t{value}\t");
  let columns = out.chars().fold(0, |column, c| {
    if c == '\t' {
      (column / TAB_STOP + 1) * TAB_STOP
    } else {
      column + 1
    }
  });
  let mut budget = width.saturating_sub(columns);
  for c in document.chars() {
    let c = if c.is_control() { ' ' } else { c };
    if c.len_utf8() > budget {
      break;
    }
    budget -= c.len_utf8();
    out.push(c);
  }
  out
}

#[cfg(test)]
mod tests;
