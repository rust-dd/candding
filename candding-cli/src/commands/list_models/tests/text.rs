//! The text form `run` prints: which tables appear for a phase, the error for a phase no catalog carries, and every
//! enum cell spelled the way `--json` spells it.

use serde_json::Value;

use super::super::output;
use crate::cli::ListModelsArgs;

fn text(phase: Option<u8>) -> String {
  output(&ListModelsArgs { phase, json: false }).unwrap()
}

/// Each table's header row, told apart by the one column only that table has.
fn headers(text: &str) -> Vec<&'static str> {
  text
    .lines()
    .filter(|line| line.starts_with("model "))
    .map(|header| {
      [
        (" dim ", "dense"),
        (" vocab ", "sparse"),
        (" qlen ", "multi-vector"),
        (" activation ", "rerank"),
      ]
      .into_iter()
      .find(|(column, _)| header.contains(column))
      .map(|(_, table)| table)
      .unwrap_or_else(|| panic!("unknown header: {header}"))
    })
    .collect()
}

/// A table prints only above rows of its own catalog: the dense header no longer heads a phase with no dense
/// entry, and each phase prints exactly the tables of the catalogs it has entries in.
#[test]
fn each_table_prints_only_when_the_phase_selects_a_row_of_its_catalog() {
  for (phase, expected) in [
    (Some(0), vec!["dense"]),
    (Some(2), vec!["dense"]),
    (Some(3), vec!["sparse"]),
    (Some(4), vec!["multi-vector"]),
    (Some(5), vec!["rerank"]),
    (None, vec!["dense", "sparse", "multi-vector", "rerank"]),
  ] {
    let text = text(phase);
    assert_eq!(headers(&text), expected, "--phase {phase:?}");
    assert!(
      text.starts_with("model "),
      "--phase {phase:?} starts with a header: {text}"
    );
  }
}

/// A phase no catalog carries is an error naming it, in the text form and the JSON form alike, rather than an
/// output with no row that exits 0.
#[test]
fn a_phase_no_catalog_carries_is_an_error_naming_it() {
  for json in [false, true] {
    let err = output(&ListModelsArgs {
      phase: Some(99),
      json,
    })
    .expect_err("phase 99 has no entry");
    assert_eq!(err.to_string(), "no registered model has phase 99");
  }
}

/// The text rows of one table, keyed by the id in their first column.
fn rows<'a>(text: &'a str, table: &str) -> Vec<&'a str> {
  text
    .split("\n\n")
    .find(|block| headers(block) == [table])
    .unwrap_or_else(|| panic!("no {table} table"))
    .lines()
    .skip(1)
    .filter(|line| !line.starts_with("note: "))
    .collect()
}

fn row<'a>(rows: &[&'a str], id: &str) -> &'a str {
  rows
    .iter()
    .find(|line| line.split_whitespace().next() == Some(id))
    .copied()
    .unwrap_or_else(|| panic!("no row for {id}"))
}

/// Every enum value a text row prints is the string `--json` carries for the same field, so a value copied from
/// either surface is found in the other: the dense pooling, the sparse head, the multi-vector head and reduction,
/// the rerank family and position scheme, head, activation, input and default dtype, and every dtype cell's status on
/// every device.
#[test]
fn every_enum_cell_in_the_text_tables_is_its_json_value() {
  let text = text(None);
  let json: Value = serde_json::from_str(
    &output(&ListModelsArgs {
      phase: None,
      json: true,
    })
    .unwrap(),
  )
  .unwrap();
  for (key, table, fields) in [
    ("dense", "dense", &["pooling"][..]),
    ("sparse", "sparse", &["head"][..]),
    (
      "multi_vector",
      "multi-vector",
      &["head", "score_reduction"][..],
    ),
    (
      "rerank",
      "rerank",
      &["score_activation", "default_dtype"][..],
    ),
  ] {
    let rows = rows(&text, table);
    for entry in json[key].as_array().unwrap() {
      let id = entry["id"].as_str().unwrap();
      let line = row(&rows, id);
      for field in fields {
        let value = field.split('.').fold(entry, |value, key| &value[key]);
        let value = value.as_str().unwrap();
        assert!(
          line.contains(&format!(" {value} ")),
          "{table} {id}: {field} {value:?} not in {line:?}"
        );
      }
      if key == "rerank" {
        let family = entry["family"].as_str().unwrap();
        let cell = match entry["position_scheme"].as_str() {
          Some(scheme) => format!(" {family}:{scheme} "),
          None => format!(" {family} "),
        };
        assert!(
          line.contains(&cell),
          "rerank {id}: family {cell:?} not in {line:?}"
        );
        let head = &entry["head"];
        let kind = head["kind"].as_str().unwrap();
        let cell = match head.get("unembedding").and_then(Value::as_str) {
          Some(unembedding) => format!(" {kind}:{unembedding} "),
          None => format!(" {kind} "),
        };
        assert!(
          line.contains(&cell),
          "rerank {id}: head {cell:?} not in {line:?}"
        );
        let input = &entry["input"];
        let detail = match input.get("truncation").or(input.get("template")) {
          Some(detail) => detail.as_str().unwrap().to_string(),
          None => format!(
            "query_cap={},overlap={}",
            input["query_cap"], input["overlap"]
          ),
        };
        let cell = format!(" {}:{detail} ", input["kind"].as_str().unwrap());
        assert!(
          line.contains(&cell),
          "rerank {id}: input {cell:?} not in {line:?}"
        );
      }
      for dtype in ["f32", "f16", "bf16"] {
        for device in ["cpu", "metal", "cuda"] {
          let status = entry["dtype_backends"][dtype][device].as_str().unwrap();
          assert!(
            line.contains(&format!(":{status}")),
            "{table} {id}: {dtype} {device} {status:?} not in {line:?}"
          );
        }
      }
    }
  }
}
