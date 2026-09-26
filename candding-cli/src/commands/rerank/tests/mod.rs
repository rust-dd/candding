use clap::Parser;

use super::*;
use crate::cli::Cli;
use crate::cli::Command;

mod checkpoint;
mod instruction;

fn scores(values: &[f32]) -> Vec<RerankScore> {
  values.iter().copied().map(RerankScore::new).collect()
}

fn order(ranked: &[(usize, RerankScore)]) -> Vec<(usize, f32)> {
  ranked
    .iter()
    .map(|&(index, score)| (index, score.value()))
    .collect()
}

#[test]
fn ranked_puts_the_highest_score_first() {
  let ranked = ranked(&scores(&[0.5, 8.25, -11.0]));
  assert_eq!(order(&ranked), vec![(1, 8.25), (0, 0.5), (2, -11.0)]);
}

/// Equal scores keep the order the documents came in, whichever position each tie sits at.
#[test]
fn ranked_keeps_ties_in_input_order() {
  let ranked = ranked(&scores(&[1.0, 3.0, 1.0, 3.0, 2.0]));
  assert_eq!(
    order(&ranked),
    vec![(1, 3.0), (3, 3.0), (4, 2.0), (0, 1.0), (2, 1.0)]
  );
}

/// A `NaN` score ranks after every number whichever sign bit it carries, and two of them keep their input order:
/// `f32::total_cmp` alone would rank the one with the sign bit clear first.
#[test]
fn ranked_puts_a_nan_of_either_sign_last() {
  let positive = f32::from_bits(0x7fc0_0000);
  let negative = f32::from_bits(0xffc0_0000);
  let ranked = ranked(&scores(&[positive, 0.5, negative, -11.0]));
  let indices: Vec<usize> = ranked.iter().map(|&(index, _)| index).collect();
  assert_eq!(indices, vec![1, 3, 0, 2]);
}

/// Every index is the document's position in the input, carried with that document's own score.
#[test]
fn ranked_preserves_each_documents_original_index() {
  let input = [0.1, 0.9, 0.4, 0.7];
  let ranked = ranked(&scores(&input));
  let mut indices: Vec<usize> = ranked.iter().map(|&(index, _)| index).collect();
  for &(index, score) in &ranked {
    assert_eq!(score.value(), input[index]);
  }
  indices.sort();
  assert_eq!(indices, vec![0, 1, 2, 3]);
}

#[test]
fn a_line_is_index_value_and_document_separated_by_tabs() {
  assert_eq!(
    line(0, "8.845856", "Berlin has a population of 3.5 million.", 80),
    "0\t8.845856\tBerlin has a population of 3.5 million."
  );
  assert_eq!(line(2, "1.000000", "", 80), "2\t1.000000\t");
}

/// `0\t8.845856\t` reaches column 24 on a terminal, not 11: the first tab stops at column 8 and the second at 24.
#[test]
fn a_line_is_capped_to_the_width_counting_each_tab_to_its_stop() {
  assert_eq!(line(0, "8.845856", "Berlin has", 30), "0\t8.845856\tBerlin");
  assert_eq!(
    line(12, "-11.245562", "abcdefgh", 26),
    "12\t-11.245562\tab",
    "an index of two digits still stops at column 8, a ten-character value at column 24"
  );
}

/// Like `embed --sparse`'s first pair, the index and value print even when the width leaves no room for them.
#[test]
fn a_line_always_keeps_its_index_and_value() {
  assert_eq!(line(0, "8.845856", "Berlin", 5), "0\t8.845856\t");
}

/// `é` is two bytes: with one column of budget left the second one does not fit, and nothing splits it.
#[test]
fn a_line_counts_a_multibyte_character_by_its_bytes_and_never_splits_one() {
  assert_eq!(line(0, "0.500000", "ééé", 29), "0\t0.500000\téé");
  assert_eq!(line(0, "0.500000", "ééé", 30), "0\t0.500000\tééé");
}

#[test]
fn a_control_character_in_a_document_prints_as_a_space() {
  assert_eq!(
    line(0, "0.500000", "a\nb\tc\rd", 80),
    "0\t0.500000\ta b c d"
  );
}

/// The score in the JSON is the `f32` itself, as its shortest decimal, and reads back as the same value.
#[test]
fn json_is_one_array_in_ranked_order_with_each_exact_value() {
  let ranked = ranked(&scores(&[0.25, 8.845_856, -0.001_3]));
  let text = json(&ranked).unwrap();
  assert_eq!(
    text,
    r#"[{"index":1,"score":8.845856},{"index":0,"score":0.25},{"index":2,"score":-0.0013}]"#
  );
  let rows: Vec<serde_json::Value> = serde_json::from_str(&text).unwrap();
  for (row, &(index, score)) in rows.iter().zip(&ranked) {
    assert_eq!(row["index"], index);
    assert_eq!(row["score"].as_f64().unwrap() as f32, score.value());
  }
}

fn parse(args: &[&str]) -> Result<Cli, clap::Error> {
  Cli::try_parse_from(["candding", "rerank"].iter().chain(args))
}

#[test]
fn every_documented_option_parses() {
  let cli = parse(&[
    "m",
    "q",
    "d0",
    "d1",
    "--json",
    "--device",
    "cpu",
    "--dtype",
    "f16",
    "--max-length",
    "128",
    "--batch-size",
    "4",
    "--instruction",
    "i",
  ])
  .unwrap();
  let Command::Rerank(args) = cli.command else {
    panic!("parsed as another subcommand")
  };
  assert_eq!(args.model, "m");
  assert_eq!(args.query, "q");
  assert_eq!(args.documents, vec!["d0", "d1"]);
  assert!(args.json && !args.count);
  assert_eq!(args.max_length, Some(128));
  assert_eq!(args.batch_size, Some(4));
  assert_eq!(args.instruction.as_deref(), Some("i"));
  assert!(parse(&["m", "q", "d0", "--count"]).is_ok());
}

#[test]
fn at_least_one_document_is_required() {
  assert!(parse(&["m", "q"]).is_err());
}

/// `--count` prints token counts instead of scores, so combining it with `--json` is refused rather than one of
/// the two being ignored.
#[test]
fn count_and_json_are_refused_together() {
  assert!(parse(&["m", "q", "d0", "--count", "--json"]).is_err());
}

/// The embedding flags have no meaning for a pair score and do not exist on this subcommand.
#[test]
fn no_embedding_flag_exists_on_rerank() {
  for flag in [
    &["--query"][..],
    &["--passage"],
    &["--dim", "8"],
    &["--sparse"],
    &["--multi-vector"],
    &["--no-normalize"],
  ] {
    let mut args = vec!["m", "q", "d0"];
    args.extend_from_slice(flag);
    let Err(err) = parse(&args) else {
      panic!("{} parsed", flag[0])
    };
    assert_eq!(
      err.kind(),
      clap::error::ErrorKind::UnknownArgument,
      "{}",
      flag[0]
    );
  }
}
