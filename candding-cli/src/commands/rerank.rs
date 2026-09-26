//! `candding rerank`: one relevance score per document for a query, printed best first. The score is
//! `RerankScore::value()` exactly as the checkpoint's own head reports it — a raw logit for an `identity` entry, a
//! probability for a `sigmoid` one — and nothing here applies or removes an activation.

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

/// The builder `run` builds from, after refusing what the registered entry already answers: `--instruction` for a
/// pair entry, which has no instruction slot, is refused here with the library's own error, before anything is
/// fetched or loaded. The library refuses the same call again once the model is built, for any caller that builds
/// its own; an id outside the rerank registry is left to the builder, which refuses it by name.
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

/// What `run` prints for a built model, one string per line: each pair's token count in input order with `--count`,
/// otherwise the scores best first, as lines or as one JSON array. `--instruction` reaches the library unchanged on
/// both paths, so an empty one renders empty and a pair entry refuses it with the library's own
/// `CanddingError::InstructionOnPairInput`.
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

/// Each document's input position with its score, best first: a stable sort on `RerankScore`'s own `Ord`,
/// reversed, so documents with equal scores keep their input order and a `NaN` score, of either sign, ranks last.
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

/// `--json`'s one array, in `ranked`'s order. `score` is serialized from the `f32` itself, as the shortest decimal
/// that reads back as the same value.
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

/// A tab advances to the next multiple of this many columns.
const TAB_STOP: usize = 8;

/// `<index>\t<value>\t<document>`, capped to `width` terminal columns the way `embed --sparse` caps its lines: the
/// index and value always print, and the document's characters follow only while the line still fits. The
/// document is measured in UTF-8 bytes, as `embed --sparse` measures its line, which never counts fewer than a
/// character's terminal columns, and is never cut inside a character; the two tabs count as far as the next tab
/// stop. A control character in the document prints as a space, so one document stays one line.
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
