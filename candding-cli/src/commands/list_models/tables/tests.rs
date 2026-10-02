use candding::Support;
use candding::registry;
use candding::registry::multi_vector;
use candding::registry::rerank::RerankInput;
use candding::registry::sparse;
use candding::tokenizer::PairTruncationPolicy;
use candding::tokenizer::PromptTemplate;

use super::bf16_exceptions;
use super::bf16_note;
use super::dtype_cells;
use super::family_cell;
use super::head_cell;
use super::input_cell;
use super::rerank_table;
use crate::commands::common::serde_name;

/// A status prints as its serde name, the value `--json` carries, `not_applicable` included.
#[test]
fn every_status_prints_as_its_serde_name() {
  for (support, name) in [
    (Support::Verified, "verified"),
    (Support::Pending, "pending"),
    (Support::Untested, "untested"),
    (Support::Unsupported, "unsupported"),
    (Support::NotApplicable, "not_applicable"),
  ] {
    assert_eq!(serde_name(support), name);
    assert_eq!(
      serde_json::to_value(support).unwrap(),
      serde_json::Value::String(name.to_string())
    );
  }
}

/// The sparse table's own reason for carrying the per-device axis: `BAAI/bge-m3`'s F16 prints its CPU refusal
/// beside its Metal verification, where the flat status printed `f16:verified`.
#[test]
fn a_sparse_accelerator_only_f16_prints_its_cpu_refusal() {
  let bge_m3 = sparse::lookup("BAAI/bge-m3").expect("registered");
  let cells = dtype_cells(&bge_m3.dtype_backends);
  assert!(
    cells.contains("f16(cpu:unsupported metal:verified cuda:untested)"),
    "{cells}"
  );
  let bm25 = sparse::lookup("Qdrant/bm25").expect("registered");
  assert_eq!(
    dtype_cells(&bm25.dtype_backends),
    "f32:not_applicable f16:not_applicable bf16:not_applicable"
  );
}

/// Every row with a processor refuses BF16 there, so the note under each table names only the rows it does not
/// apply to: none in the dense and multi-vector catalogs, `Qdrant/bm25` in the sparse one.
#[test]
fn bf16_exceptions_are_only_the_rows_with_no_processor() {
  let bf16 = |rows: Vec<(String, candding::BackendSupport)>| -> Vec<String> {
    bf16_exceptions(rows.iter().map(|(id, row)| (id.as_str(), *row)))
      .into_iter()
      .map(str::to_string)
      .collect()
  };
  let dense = registry::dense::all()
    .into_iter()
    .map(|d| (d.id, d.dtype_backends.bf16))
    .collect();
  assert!(bf16(dense).is_empty());
  let multi_vector = multi_vector::all()
    .into_iter()
    .map(|d| (d.id, d.dtype_backends.bf16))
    .collect();
  assert!(bf16(multi_vector).is_empty());
  let sparse = sparse::all()
    .into_iter()
    .map(|d| (d.id, d.dtype_backends.bf16))
    .collect();
  assert_eq!(bf16(sparse), vec!["Qdrant/bm25".to_string()]);
}

#[test]
fn bf16_note_names_its_exceptions_once() {
  assert_eq!(
    bf16_note(&[]),
    "note: bf16 is refused on the cpu for every entry above; candle has no cpu bf16 matmul"
  );
  assert_eq!(
    bf16_note(&["Qdrant/bm25"]),
    "note: bf16 is refused on the cpu for every entry above except Qdrant/bm25 (not_applicable); candle has no cpu bf16 matmul"
  );
}

/// An input cell is the input's `kind` and its detail, each spelled as `--json` spells it: the truncation policy of
/// a pair, the template of a prompt, for inputs built here with a policy and an instruction of their own.
#[test]
fn an_input_cell_is_the_kind_and_its_detail_as_json_spells_them() {
  let prompt = RerankInput::Prompt {
    template: PromptTemplate::Qwen3Reranker,
    default_instruction: "Judge it".into(),
  };
  let pair = RerankInput::Pair {
    truncation: PairTruncationPolicy::PreserveQueryToThreeQuarters,
  };
  for (input, detail) in [(&prompt, "template"), (&pair, "truncation")] {
    let json = serde_json::to_value(input).unwrap();
    let expected = format!(
      "{}:{}",
      json["kind"].as_str().unwrap(),
      json[detail].as_str().unwrap()
    );
    assert_eq!(input_cell(input), expected);
  }
  assert_eq!(input_cell(&prompt), "prompt:qwen3_reranker");
}

/// A windowed input's cell is its `kind`, then its two numbers under the field names `--json` gives them, for an
/// input built here with numbers no entry registers.
#[test]
fn a_windowed_input_cell_names_its_query_cap_and_overlap_as_json_does() {
  let input = RerankInput::Windowed {
    query_cap: 7,
    overlap: 3,
  };
  let json = serde_json::to_value(&input).unwrap();
  let expected = format!(
    "{}:query_cap={},overlap={}",
    json["kind"].as_str().unwrap(),
    json["query_cap"],
    json["overlap"]
  );
  assert_eq!(input_cell(&input), expected);
  assert_eq!(input_cell(&input), "windowed:query_cap=7,overlap=3");
}

/// A family cell is the family's serde name, and for a flash row its position scheme after it, each spelled as
/// `--json` spells them; no rerank family but the flash one stores a scheme.
#[test]
fn a_family_cell_adds_a_flash_rows_position_scheme_as_json_spells_it() {
  use candding::Family;
  use candding::models::xlm_roberta_flash::PositionScheme;
  for scheme in [PositionScheme::Rotary, PositionScheme::Absolute] {
    let expected = format!(
      "{}:{}",
      serde_name(Family::XlmRobertaFlash),
      serde_json::to_value(scheme).unwrap().as_str().unwrap()
    );
    assert_eq!(family_cell(Family::XlmRobertaFlash, Some(scheme)), expected);
  }
  assert_eq!(
    family_cell(Family::XlmRobertaFlash, Some(PositionScheme::Absolute)),
    "xlm_roberta_flash:absolute"
  );
  assert_eq!(family_cell(Family::XlmRoberta, None), "xlm_roberta");
}

/// The rerank table prints a flash row's family cell with its scheme, for a row built here from a registered entry
/// with the flash family and a scheme of its own.
#[test]
fn the_rerank_table_prints_a_flash_rows_position_scheme() {
  let mut descriptor =
    candding::registry::rerank::lookup("BAAI/bge-reranker-base").expect("registered");
  descriptor.family = candding::Family::XlmRobertaFlash;
  descriptor.position_scheme = Some(candding::models::xlm_roberta_flash::PositionScheme::Absolute);
  let table = rerank_table(&[descriptor]).expect("one row");
  let row = table
    .lines()
    .find(|line| line.starts_with("BAAI/bge-reranker-base "))
    .expect("the row");
  assert!(row.contains(" xlm_roberta_flash:absolute "), "{row}");
}

/// A head cell is the head's `kind`, and for a logit-score head its unembedding after it, each spelled as `--json`
/// spells them.
#[test]
fn a_head_cell_is_the_kind_and_a_logit_score_heads_unembedding() {
  for (unembedding, cell) in [
    (candding::Unembedding::Tied, "logit_score:tied"),
    (candding::Unembedding::Untied, "logit_score:untied"),
  ] {
    let head = candding::RerankHead::LogitScore {
      true_token_id: 9693,
      false_token_id: 2152,
      unembedding,
    };
    let json = serde_json::to_value(head).unwrap();
    let expected = format!(
      "{}:{}",
      json["kind"].as_str().unwrap(),
      json["unembedding"].as_str().unwrap()
    );
    assert_eq!(head_cell(head), expected);
    assert_eq!(head_cell(head), cell);
  }
  assert_eq!(head_cell(candding::RerankHead::BertPooler), "bert_pooler");
}
