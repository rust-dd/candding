use candding::MultiVectorEmbedding;
use clap::Parser;
use serde_json::json;
use tempfile::tempdir;

use super::is_page_model;
use super::run;
use super::write_multi_vector;
use crate::cli::Cli;
use crate::cli::Command;
use crate::cli::EmbedArgs;

fn parse(model: &str, flags: &[&str]) -> Result<EmbedArgs, clap::Error> {
  let words = ["candding", "embed", model, "input"]
    .into_iter()
    .chain(flags.iter().copied());
  let Command::Embed(args) = Cli::try_parse_from(words)?.command else {
    unreachable!()
  };
  Ok(args)
}

#[test]
fn multi_vector_takes_no_normalize() {
  let args = parse("m", &["--multi-vector", "--no-normalize"]).unwrap();
  assert!(args.multi_vector && args.no_normalize);
}

#[test]
fn page_files_and_queries_have_separate_flags() {
  let args = parse("m", &["--image", "--multi-vector", "--json"]).unwrap();
  assert!(args.image && args.multi_vector && args.json);
  let args = parse("m", &["--query", "--multi-vector", "--count"]).unwrap();
  assert!(args.query && args.multi_vector && args.count);
  for invalid in [
    "--query",
    "--sparse",
    "--passage",
    "--count",
    "--dim",
    "--max-length",
  ] {
    let mut flags = vec!["--image", "--multi-vector", invalid];
    if matches!(invalid, "--dim" | "--max-length") {
      flags.push("64");
    }
    assert!(parse("m", &flags).is_err(), "{flags:?}");
  }
}

#[test]
fn page_retrieval_rejects_missing_role_and_raw_rows_before_loading() {
  for (flags, message) in [
    (&["--multi-vector"][..], "--image"),
    (
      &["--multi-vector", "--query", "--no-normalize"],
      "L2-normalized",
    ),
    (
      &["--multi-vector", "--image", "--no-normalize"],
      "L2-normalized",
    ),
  ] {
    let error = run(parse("vidore/colpali-v1.3", flags).unwrap()).unwrap_err();
    assert!(error.to_string().contains(message), "{error}");
  }
}

#[test]
fn page_detection_accepts_registry_and_local_checkpoints() {
  for model in ["vidore/colpali-v1.3", "VIDORE/colpali-v1.3-merged"] {
    assert!(is_page_model(model).unwrap(), "{model}");
  }
  assert!(!is_page_model("colbert-ir/colbertv2.0").unwrap());
  let tmp = tempdir().unwrap();
  std::fs::write(
    tmp.path().join("config.json"),
    r#"{"model_type":"paligemma","architectures":["ColPali"]}"#,
  )
  .unwrap();
  assert!(is_page_model(tmp.path().to_str().unwrap()).unwrap());
}

#[test]
fn multi_vector_output_reports_shapes_and_preserves_every_row_in_json() {
  let rows = [
    MultiVectorEmbedding::from_rows(2, [vec![1., 0.], vec![0., 1.]]),
    MultiVectorEmbedding::from_rows(2, []),
  ];
  let mut out = Vec::new();
  write_multi_vector(&mut out, &rows, false).unwrap();
  assert_eq!(out.as_slice(), b"2 rows x 2\n0 rows x 2\n");
  out.clear();
  write_multi_vector(&mut out, &rows, true).unwrap();
  assert_eq!(
    serde_json::from_slice::<serde_json::Value>(&out).unwrap(),
    json!([[[1., 0.], [0., 1.]], []])
  );
}

#[test]
fn a_dense_task_accepts_a_dimension_or_count_and_conflicts_with_other_heads_and_roles() {
  let args = parse("m", &["--task", "text-matching", "--dim", "32"]).unwrap();
  assert_eq!(args.task.as_deref(), Some("text-matching"));
  assert_eq!(args.dim, Some(32));
  assert!(
    parse("m", &["--task", "retrieval.query", "--count"])
      .unwrap()
      .count
  );
  for conflicting in [
    "--query",
    "--passage",
    "--image",
    "--sparse",
    "--multi-vector",
  ] {
    assert!(
      parse("m", &["--task", "classification", conflicting]).is_err(),
      "{conflicting}"
    );
  }
}
