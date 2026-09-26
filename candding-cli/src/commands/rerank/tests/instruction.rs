//! `--instruction` from the command line to the library: parsed as typed, handed unchanged to
//! `rerank_with_instruction` and `pair_token_count_with_instruction`, and refused for a pair entry with the library's
//! own error, each on a real `TextCrossEncoder` built from a synthetic checkpoint, and refused for a registered pair
//! entry before anything is built.

use candding::CanddingError;
use candding::RerankScore;
use candding::TextCrossEncoder;
use clap::Parser;

use super::super::builder;
use super::super::line;
use super::super::output;
use super::super::ranked;
use super::checkpoint;
use crate::cli::Cli;
use crate::cli::Command;
use crate::cli::RerankArgs;

const QUERY: &str = "What is the capital of China?";
const DOCUMENTS: [&str; 3] = [
  "The capital of China is Beijing.",
  "",
  "Dense retrieval encodes documents into vectors.",
];
const OTHER: &str = "Judge whether the document is written in French";
const WIDTH: usize = 80;

/// `candding rerank <model> QUERY DOCUMENTS.. <extra..>`; the model argument is never read once a model is built.
fn parse(extra: &[&str]) -> RerankArgs {
  parse_for("unused/model", extra)
}

fn parse_for(model: &str, extra: &[&str]) -> RerankArgs {
  let mut words = vec!["candding", "rerank", model, QUERY];
  words.extend(DOCUMENTS);
  words.extend(extra);
  let Command::Rerank(args) = Cli::try_parse_from(words).unwrap().command else {
    panic!("parsed as another subcommand")
  };
  args
}

fn values(scores: &[RerankScore]) -> Vec<f32> {
  scores.iter().map(RerankScore::value).collect()
}

/// The scores `--json` prints, back in input order.
fn json_scores(model: &TextCrossEncoder, extra: &[&str]) -> Vec<f32> {
  let lines = output(model, &parse(&[extra, &["--json"]].concat()), WIDTH).unwrap();
  assert_eq!(lines.len(), 1, "{lines:?}");
  let rows: Vec<serde_json::Value> = serde_json::from_str(&lines[0]).unwrap();
  let mut scores = vec![f32::NAN; DOCUMENTS.len()];
  for row in rows {
    scores[row["index"].as_u64().unwrap() as usize] = row["score"].as_f64().unwrap() as f32;
  }
  scores
}

/// The lines `output` prints for these scores without `--json`, best first.
fn score_lines(scores: &[RerankScore]) -> Vec<String> {
  let rows = ranked(scores).into_iter();
  rows
    .map(|(index, score)| {
      let value = format!("{:.6}", score.value());
      line(index, &value, DOCUMENTS[index], WIDTH)
    })
    .collect()
}

fn count_lines(counts: &[usize]) -> Vec<String> {
  let rows = counts.iter().zip(DOCUMENTS).enumerate();
  rows
    .map(|(index, (count, document))| line(index, &count.to_string(), document, WIDTH))
    .collect()
}

/// An empty instruction is a value of its own, not the flag left out, and the flag combines with both outputs.
#[test]
fn the_instruction_flag_takes_a_text_or_an_empty_one() {
  assert_eq!(parse(&[]).instruction, None);
  assert_eq!(
    parse(&["--instruction", OTHER]).instruction.as_deref(),
    Some(OTHER)
  );
  assert_eq!(
    parse(&["--instruction", ""]).instruction.as_deref(),
    Some("")
  );
  assert_eq!(parse(&["--instruction="]).instruction.as_deref(), Some(""));
  assert!(parse(&["--count", "--instruction", OTHER]).count);
  assert!(parse(&["--json", "--instruction", OTHER]).json);
  let missing = Cli::try_parse_from(["candding", "rerank", "m", "q", "d", "--instruction"]);
  assert!(missing.is_err(), "--instruction without a value parsed");
}

/// Without the flag the scores are `rerank`'s, the descriptor's default instruction; with it they are
/// `rerank_with_instruction`'s for exactly that text, bit for bit, and the text moves them.
#[test]
fn the_instruction_reaches_the_scored_prompt() {
  let model = checkpoint::prompt();
  let default = values(&model.rerank(QUERY, &DOCUMENTS, None).unwrap());
  assert_eq!(json_scores(&model, &[]), default);
  for instruction in [OTHER, ""] {
    let scores = model
      .rerank_with_instruction(QUERY, &DOCUMENTS, instruction, None)
      .unwrap();
    let expected = values(&scores);
    let printed = json_scores(&model, &["--instruction", instruction]);
    assert_eq!(printed, expected, "{instruction:?}");
    assert!(
      expected
        .iter()
        .zip(&default)
        .any(|(a, b)| (a - b).abs() > 1e-4),
      "{instruction:?} scores as the default does: {expected:?}"
    );
    let printed = output(&model, &parse(&["--instruction", instruction]), WIDTH).unwrap();
    assert_eq!(printed, score_lines(&scores), "{instruction:?}");
  }
}

/// `--count` counts the prompt the scores would be computed on: `pair_token_count_with_instruction`'s rows for the
/// given text, `pair_token_count`'s without the flag.
#[test]
fn count_counts_the_prompt_with_the_instruction_it_is_given() {
  let model = checkpoint::prompt();
  let default = model.pair_token_count(QUERY, &DOCUMENTS).unwrap();
  let printed = output(&model, &parse(&["--count"]), WIDTH).unwrap();
  assert_eq!(printed, count_lines(&default));
  for instruction in [OTHER, ""] {
    let counts = model
      .pair_token_count_with_instruction(QUERY, &DOCUMENTS, instruction)
      .unwrap();
    assert_ne!(counts, default, "{instruction:?}");
    let args = parse(&["--count", "--instruction", instruction]);
    let printed = output(&model, &args, WIDTH).unwrap();
    assert_eq!(printed, count_lines(&counts), "{instruction:?}");
  }
}

/// A pair entry has no instruction slot: every path that takes the flag fails with the library's own error and its
/// own message, empty instruction included, and the same model scores and counts without the flag.
#[test]
fn a_pair_entry_refuses_an_instruction_with_the_librarys_own_error() {
  let model = checkpoint::pair();
  let expected = CanddingError::InstructionOnPairInput {
    model: checkpoint::PAIR_ID.to_string(),
  };
  for extra in [
    &["--instruction", OTHER][..],
    &["--instruction", ""],
    &["--json", "--instruction", OTHER],
    &["--count", "--instruction", OTHER],
  ] {
    let error = output(&model, &parse(extra), WIDTH).expect_err("refused");
    assert!(
      matches!(
        error.downcast_ref::<CanddingError>(),
        Some(CanddingError::InstructionOnPairInput { model }) if model == checkpoint::PAIR_ID
      ),
      "{extra:?}: {error:#}"
    );
    assert_eq!(error.to_string(), expected.to_string(), "{extra:?}");
  }
  let scored = output(&model, &parse(&[]), WIDTH).unwrap();
  assert_eq!(scored.len(), DOCUMENTS.len());
  let counted = output(&model, &parse(&["--count"]), WIDTH).unwrap();
  assert_eq!(counted.len(), DOCUMENTS.len());
}

/// `run` refuses `--instruction` for a registered pair entry before it builds anything, so nothing is fetched or
/// loaded for a flag the entry cannot take: `builder` answers from the registry alone, with the library's own error,
/// the empty instruction included. Without the flag, and for a prompt entry or an id no registry carries with it,
/// `builder` hands the builder back and leaves the rest to the build.
#[test]
fn a_pair_entry_refuses_the_instruction_before_anything_is_built() {
  let expected = CanddingError::InstructionOnPairInput {
    model: checkpoint::PAIR_ID.to_string(),
  };
  for instruction in [OTHER, ""] {
    let args = parse_for(checkpoint::PAIR_ID, &["--instruction", instruction]);
    let error = builder(&args).err().expect("refused before the build");
    assert!(
      matches!(
        error.downcast_ref::<CanddingError>(),
        Some(CanddingError::InstructionOnPairInput { model }) if model == checkpoint::PAIR_ID
      ),
      "{instruction:?}: {error:#}"
    );
    assert_eq!(error.to_string(), expected.to_string(), "{instruction:?}");
  }
  assert!(builder(&parse_for(checkpoint::PAIR_ID, &[])).is_ok());
  let prompt = parse_for(checkpoint::PROMPT_ID, &["--instruction", OTHER]);
  assert!(builder(&prompt).is_ok());
  let unregistered = parse_for("org/unregistered", &["--instruction", OTHER]);
  assert!(builder(&unregistered).is_ok());
}
