//! `describe`'s text form: every enum value spelled the way `describe --json` spells it.

use serde_json::Value;

use super::super::describe_json;
use super::super::resolve;
use super::super::text_lines;

/// The `<label>: <value>` lines a section prints for its enum fields, the backends line and the dtype lines, each
/// compared with the value `--json` carries for the same field. A key with a dot reads a nested field, such as
/// `input.kind`.
fn assert_enum_lines_are_json_values(id: &str, fields: &[(&str, &str)]) {
  let resolved = resolve(id).unwrap();
  let lines = text_lines(&resolved);
  let json = describe_json(&resolved).unwrap();
  let name = |value: &Value| match value {
    Value::String(name) => name.clone(),
    Value::Null => "none".to_string(),
    other => panic!("{id}: not an enum value: {other}"),
  };
  for (label, key) in fields {
    let value = key.split('.').fold(&json, |value, field| &value[field]);
    let line = format!("{label}: {}", name(value));
    assert!(lines.contains(&line), "{id}: no {line:?} in {lines:#?}");
  }
  let status = |row: &Value, device: &str| name(&row[device]);
  let backends = &json["backends"];
  let line = format!(
    "backends: cpu={} metal={} cuda={}",
    status(backends, "cpu"),
    status(backends, "metal"),
    status(backends, "cuda")
  );
  assert!(lines.contains(&line), "{id}: no {line:?}");
  for dtype in ["f32", "f16", "bf16"] {
    let row = &json["dtype_backends"][dtype];
    let line = format!(
      "  {dtype}: cpu={} metal={} cuda={}",
      status(row, "cpu"),
      status(row, "metal"),
      status(row, "cuda")
    );
    assert!(lines.contains(&line), "{id}: no {line:?}");
  }
}

/// Every enum value `describe` prints is its serde name, the string `describe --json` carries: statuses read
/// `verified`, not `Verified`, and a reranker's head reads `bert_pooler`, not `BertPooler`.
#[test]
fn describe_text_prints_every_enum_value_as_its_json_value() {
  assert_enum_lines_are_json_values(
    "BAAI/bge-small-en-v1.5",
    &[("family", "family"), ("pooling", "pooling")],
  );
  assert_enum_lines_are_json_values(
    "prithivida/Splade_PP_en_v1",
    &[
      ("computation", "computation"),
      ("family", "family"),
      ("head", "head"),
      ("weights", "weights"),
    ],
  );
  assert_enum_lines_are_json_values(
    "Qdrant/bm25",
    &[
      ("computation", "computation"),
      ("head", "head"),
      ("weights", "weights"),
    ],
  );
  for id in ["colbert-ir/colbertv2.0", "jinaai/jina-colbert-v2"] {
    assert_enum_lines_are_json_values(
      id,
      &[
        ("family", "family"),
        ("position scheme", "position_scheme"),
        ("head", "head"),
        ("score reduction", "score_reduction"),
        ("weights", "weights"),
      ],
    );
  }
  for id in [
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    "jinaai/jina-reranker-v1-tiny-en",
    "BAAI/bge-reranker-base",
    "BAAI/bge-reranker-v2-m3",
  ] {
    assert_enum_lines_are_json_values(
      id,
      &[
        ("family", "family"),
        ("head", "head.kind"),
        ("score activation", "score_activation"),
        ("input", "input.kind"),
        ("pair truncation", "input.truncation"),
        ("alibi variant", "alibi_variant"),
        ("position scheme", "position_scheme"),
        ("weights", "weights"),
        ("default dtype", "default_dtype"),
      ],
    );
  }
  assert_enum_lines_are_json_values(
    "Qwen/Qwen3-Reranker-0.6B",
    &[
      ("family", "family"),
      ("head", "head.kind"),
      ("score activation", "score_activation"),
      ("input", "input.kind"),
      ("prompt template", "input.template"),
      ("default instruction", "input.default_instruction"),
      ("alibi variant", "alibi_variant"),
      ("position scheme", "position_scheme"),
      ("weights", "weights"),
      ("default dtype", "default_dtype"),
    ],
  );
  let lines = text_lines(&resolve("Qwen/Qwen3-Reranker-0.6B").unwrap());
  for line in ["true token id: 9693", "false token id: 2152"] {
    assert!(lines.iter().any(|l| l == line), "no {line:?}");
  }
}

/// An id three catalogs carry prints one headed section per catalog, each in the same spelling.
#[test]
fn describe_text_heads_each_section_of_a_triple_registered_id() {
  let lines = text_lines(&resolve("BAAI/bge-m3").unwrap());
  for line in [
    "dense:",
    "sparse:",
    "multi-vector:",
    "pooling: cls",
    "head: m3_linear",
    "head: m3_colbert",
    "score reduction: mean_by_query_length",
  ] {
    assert!(lines.iter().any(|l| l == line), "no {line:?}");
  }
}

/// A prompt input's detail lines print its template and default instruction as `--json` carries them, for an input
/// built here with an instruction no entry registers.
#[test]
fn a_prompt_inputs_lines_are_its_json_values() {
  let input = candding::registry::rerank::RerankInput::Prompt {
    template: candding::tokenizer::PromptTemplate::Qwen3Reranker,
    default_instruction: "Given a query, judge the passage".into(),
  };
  let json = serde_json::to_value(&input).unwrap();
  assert_eq!(
    super::super::print_rerank::input_lines(&input),
    vec![
      format!("prompt template: {}", json["template"].as_str().unwrap()),
      format!(
        "default instruction: {}",
        json["default_instruction"].as_str().unwrap()
      ),
    ]
  );
}

/// A rerank entry's position scheme line prints the scheme as `--json` spells it, for an entry built here from a
/// registered one with the flash family and a scheme of its own, and `none` for the registered one.
#[test]
fn a_rerank_entrys_position_scheme_line_is_its_json_value() {
  use candding::models::xlm_roberta_flash::PositionScheme;
  let registered =
    candding::registry::rerank::lookup("BAAI/bge-reranker-base").expect("registered");
  let lines = super::super::print_rerank::rerank_lines(&registered);
  assert!(
    lines.iter().any(|l| l == "position scheme: none"),
    "{lines:#?}"
  );
  let mut flash = registered;
  flash.family = candding::Family::XlmRobertaFlash;
  flash.position_scheme = Some(PositionScheme::Absolute);
  let json = serde_json::to_value(&flash).unwrap();
  let line = format!(
    "position scheme: {}",
    json["position_scheme"].as_str().unwrap()
  );
  let lines = super::super::print_rerank::rerank_lines(&flash);
  assert!(lines.contains(&line), "no {line:?} in {lines:#?}");
}

/// A windowed input's detail lines print its query cap and its overlap as `--json` carries them, for an input built
/// here with numbers no entry registers.
#[test]
fn a_windowed_inputs_lines_are_its_json_values() {
  let input = candding::registry::rerank::RerankInput::Windowed {
    query_cap: 7,
    overlap: 3,
  };
  let json = serde_json::to_value(&input).unwrap();
  assert_eq!(
    super::super::print_rerank::input_lines(&input),
    vec![
      format!("query cap: {}", json["query_cap"]),
      format!("window overlap: {}", json["overlap"]),
    ]
  );
}

/// The logit-score head's detail lines print its two token ids and its unembedding as `--json` carries them; the
/// other heads have none. An untied head is built here, since no registered reranker is untied.
#[test]
fn a_logit_score_heads_lines_are_its_json_values() {
  let head = candding::RerankHead::LogitScore {
    true_token_id: 9693,
    false_token_id: 2152,
    unembedding: candding::Unembedding::Untied,
  };
  let json = serde_json::to_value(head).unwrap();
  assert_eq!(
    super::super::print_rerank::head_lines(head),
    vec![
      format!("true token id: {}", json["true_token_id"]),
      format!("false token id: {}", json["false_token_id"]),
      format!("unembedding: {}", json["unembedding"].as_str().unwrap()),
    ]
  );
  assert!(super::super::print_rerank::head_lines(candding::RerankHead::BertPooler).is_empty());
}
