//! `candding rerank`: one relevance score per document for a query, printed best first. The score is
//! `RerankScore::value()` exactly as the checkpoint's own head reports it — a raw logit for an `identity` entry, a
//! probability for a `sigmoid` one — and nothing here applies or removes an activation.

use std::cmp::Reverse;

use anyhow::Result;
use candding::RerankScore;
use candding::TextCrossEncoder;
use serde::Serialize;

use super::common::device_from;
use super::common::dtype_from;
use super::common::terminal_width;
use crate::cli::RerankArgs;

pub fn run(args: RerankArgs) -> Result<()> {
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
  let model = builder.build()?;
  let width = terminal_width();
  if args.count {
    let counts = model.pair_token_count(&args.query, &args.documents)?;
    for (index, (count, document)) in counts.iter().zip(&args.documents).enumerate() {
      println!("{}", line(index, &count.to_string(), document, width));
    }
    return Ok(());
  }
  let ranked = ranked(&model.rerank(&args.query, &args.documents, None)?);
  if args.json {
    println!("{}", json(&ranked)?);
    return Ok(());
  }
  for (index, score) in ranked {
    let value = format!("{:.6}", score.value());
    println!("{}", line(index, &value, &args.documents[index], width));
  }
  Ok(())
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
