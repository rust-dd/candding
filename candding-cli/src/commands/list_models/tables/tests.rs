use candding::Support;
use candding::registry;
use candding::registry::multi_vector;
use candding::registry::sparse;

use super::bf16_exceptions;
use super::bf16_note;
use super::dtype_cells;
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
  let dense = registry::all()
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
