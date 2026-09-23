use candding::Support;
use candding::registry;
use candding::registry::multi_vector;
use candding::registry::sparse;

use super::bf16_exceptions;
use super::bf16_note;
use super::dtype_cells;
use super::json_value;
use super::status;

#[test]
fn not_applicable_renders_as_n_slash_a_not_a_run_together_word() {
  assert_eq!(status(Support::NotApplicable), "n/a");
}

#[test]
fn every_other_status_still_lowercases_its_debug_name() {
  assert_eq!(status(Support::Verified), "verified");
  assert_eq!(status(Support::Untested), "untested");
  assert_eq!(status(Support::Unsupported), "unsupported");
  assert_eq!(status(Support::Pending), "pending");
}

/// `Qdrant/bm25` is a real registered entry by the time this runs; if `list-models`'s own filter ever stopped
/// finding it, this fails here rather than only by a human noticing a missing row in the printed table.
#[test]
fn bm25_is_reachable_through_the_sparse_registry_for_phase_three() {
  assert!(sparse::by_phase(3).iter().any(|d| d.id == "Qdrant/bm25"));
}

/// The multi-vector counterpart: `BAAI/bge-m3`'s own multi-vector entry is a real registered row by the time
/// this runs, and its own phase is 4, not the 2 its dense entry carries or the 3 its sparse one does.
#[test]
fn bge_m3_is_reachable_through_the_multi_vector_registry_for_phase_four() {
  assert!(
    multi_vector::by_phase(4)
      .iter()
      .any(|d| d.id == "BAAI/bge-m3")
  );
}

/// The three catalogs stay three arrays in `--json` too, matching the three tables the text output prints: a
/// merged array would need every consumer to tolerate absent `dim`/`pooling`/`vocab_size` on some rows rather
/// than reading a `dense` array where those fields are always present.
#[test]
fn json_value_keeps_dense_sparse_and_multi_vector_as_three_separate_top_level_arrays() {
  let value = json_value(&registry::all(), &sparse::all(), &multi_vector::all()).unwrap();
  assert_eq!(
    value["dense"].as_array().unwrap().len(),
    registry::all().len()
  );
  assert_eq!(
    value["sparse"].as_array().unwrap().len(),
    sparse::all().len()
  );
  assert_eq!(
    value["multi_vector"].as_array().unwrap().len(),
    multi_vector::all().len()
  );
}

/// Registering a sparse-only id must never grow the dense array: the dense catalog's own count is the one this
/// repository states as 35 models across nine families in the README, the docs and three registry tests, and
/// nothing about listing sparse models alongside it may make that number ambiguous.
#[test]
fn json_value_dense_array_never_carries_a_sparse_only_id() {
  let value = json_value(&registry::all(), &sparse::all(), &multi_vector::all()).unwrap();
  let dense_ids: Vec<&str> = value["dense"]
    .as_array()
    .unwrap()
    .iter()
    .map(|d| d["id"].as_str().unwrap())
    .collect();
  assert!(!dense_ids.contains(&"prithivida/Splade_PP_en_v1"));
  assert!(!dense_ids.contains(&"Qdrant/bm25"));
}

/// The equivalent guard for the third catalog: `colbert-ir/colbertv2.0` and
/// `answerdotai/answerai-colbert-small-v1` are registered only in the multi-vector catalog, never in the dense
/// one, and nothing about listing them alongside the dense table may grow the dense array's own count past 35.
/// Swapping which computed array `json_value` inserts under `"dense"` and `"multi_vector"` makes this fail (see
/// this part's own report for the transcript); reverted once that failure was captured.
#[test]
fn json_value_dense_array_never_carries_a_multi_vector_only_id() {
  let value = json_value(&registry::all(), &sparse::all(), &multi_vector::all()).unwrap();
  let dense_ids: Vec<&str> = value["dense"]
    .as_array()
    .unwrap()
    .iter()
    .map(|d| d["id"].as_str().unwrap())
    .collect();
  assert!(!dense_ids.contains(&"colbert-ir/colbertv2.0"));
  assert!(!dense_ids.contains(&"answerdotai/answerai-colbert-small-v1"));
}

/// The same guard again for the sparse array against the third catalog: the sparse count this repository states
/// as six stands apart from the multi-vector one exactly as the dense count stands apart from both, so a
/// multi-vector-only id leaking into `sparse` would be just as much a silent miscount.
#[test]
fn json_value_sparse_array_never_carries_a_multi_vector_only_id() {
  let value = json_value(&registry::all(), &sparse::all(), &multi_vector::all()).unwrap();
  let sparse_ids: Vec<&str> = value["sparse"]
    .as_array()
    .unwrap()
    .iter()
    .map(|d| d["id"].as_str().unwrap())
    .collect();
  assert!(!sparse_ids.contains(&"colbert-ir/colbertv2.0"));
  assert!(!sparse_ids.contains(&"answerdotai/answerai-colbert-small-v1"));
}

/// The guards above cover the dense array (against both siblings) and the sparse array (against the
/// multi-vector one), but not the multi-vector array itself in either direction
/// (`.superpowers/sdd/phase-4a-review.md`, "known and deferred," the unnumbered note on `list_models/tests.rs`).
/// `BAAI/bge-small-en-v1.5` is registered only in the dense catalog, never in the multi-vector one: nothing about
/// listing it alongside the multi-vector table may grow that array's own count past four. Swapping which
/// computed array `json_value` inserts under `"dense"` and `"multi_vector"` makes this fail the same way it makes
/// `json_value_dense_array_never_carries_a_multi_vector_only_id` fail (see this part's own report for the
/// transcript); reverted once that failure was captured.
#[test]
fn json_value_multi_vector_array_never_carries_a_dense_only_id() {
  let value = json_value(&registry::all(), &sparse::all(), &multi_vector::all()).unwrap();
  let multi_vector_ids: Vec<&str> = value["multi_vector"]
    .as_array()
    .unwrap()
    .iter()
    .map(|d| d["id"].as_str().unwrap())
    .collect();
  assert!(!multi_vector_ids.contains(&"BAAI/bge-small-en-v1.5"));
}

/// The same guard again for the multi-vector array against the sparse one: `Qdrant/bm25` is registered only in
/// the sparse catalog, never in the multi-vector one, so a sparse-only id leaking into `multi_vector` would be
/// just as much a silent miscount as either direction already guarded above. Swapping which computed array
/// `json_value` inserts under `"sparse"` and `"multi_vector"` makes this fail the same way; reverted once that
/// failure was captured.
#[test]
fn json_value_multi_vector_array_never_carries_a_sparse_only_id() {
  let value = json_value(&registry::all(), &sparse::all(), &multi_vector::all()).unwrap();
  let multi_vector_ids: Vec<&str> = value["multi_vector"]
    .as_array()
    .unwrap()
    .iter()
    .map(|d| d["id"].as_str().unwrap())
    .collect();
  assert!(!multi_vector_ids.contains(&"Qdrant/bm25"));
}

/// `Qdrant/bm25`'s JSON here must read the same as `describe --json` already renders it: `null` family, the
/// literal `no_weights` format and `computed`, never a value that reads as a checked, verified checkpoint.
#[test]
fn json_value_renders_bm25_as_honestly_as_describe_does() {
  let value = json_value(&registry::all(), &sparse::all(), &multi_vector::all()).unwrap();
  let bm25 = value["sparse"]
    .as_array()
    .unwrap()
    .iter()
    .find(|d| d["id"] == "Qdrant/bm25")
    .expect("Qdrant/bm25 is a registered sparse entry");
  assert_eq!(bm25["family"], serde_json::Value::Null);
  assert_eq!(bm25["weights"], "no_weights");
  assert_eq!(bm25["computation"], "computed");
  assert_eq!(bm25["vocab_size"], 0);
}

/// `--json` filters all three catalogs by the same `--phase` the text tables already use; phase 3 has no dense
/// or multi-vector entries at all today, so a mix-up here would show up as a nonempty `dense` or `multi_vector`
/// array instead.
#[test]
fn json_value_applies_the_same_phase_filter_to_all_three_catalogs_at_phase_three() {
  let value = json_value(
    &registry::by_phase(3),
    &sparse::by_phase(3),
    &multi_vector::by_phase(3),
  )
  .unwrap();
  assert!(value["dense"].as_array().unwrap().is_empty());
  assert!(value["multi_vector"].as_array().unwrap().is_empty());
  assert_eq!(
    value["sparse"].as_array().unwrap().len(),
    sparse::by_phase(3).len()
  );
}

/// The mirrored case at phase 4, the multi-vector registry's own phase: dense and sparse both have no phase-4
/// entries today, so a caller filtering `list-models --phase 4 --json` gets exactly the three multi-vector rows
/// rather than the empty response every registry gave it before this milestone.
#[test]
fn json_value_applies_the_same_phase_filter_to_all_three_catalogs_at_phase_four() {
  let value = json_value(
    &registry::by_phase(4),
    &sparse::by_phase(4),
    &multi_vector::by_phase(4),
  )
  .unwrap();
  assert!(value["dense"].as_array().unwrap().is_empty());
  assert!(value["sparse"].as_array().unwrap().is_empty());
  assert_eq!(
    value["multi_vector"].as_array().unwrap().len(),
    multi_vector::by_phase(4).len()
  );
}

/// `BAAI/bge-m3`'s multi-vector row reads honestly too: `keeps_cls_row` and `score_reduction` are the two facts
/// this milestone's own brief calls out by name as the ones bge-m3 and the two Stanford-ColBERT-style
/// checkpoints disagree on, so this pins bge-m3's own measured values here rather than only checking presence.
#[test]
fn json_value_multi_vector_array_renders_bge_m3s_measured_shape() {
  let value = json_value(&registry::all(), &sparse::all(), &multi_vector::all()).unwrap();
  let bge_m3 = value["multi_vector"]
    .as_array()
    .unwrap()
    .iter()
    .find(|d| d["id"] == "BAAI/bge-m3")
    .expect("BAAI/bge-m3 is a registered multi-vector entry");
  assert_eq!(bge_m3["keeps_cls_row"], false);
  assert_eq!(bge_m3["score_reduction"], "mean_by_query_length");
  assert_eq!(bge_m3["projection_out"], 1024);
  assert!(bge_m3.get("vocab_size").is_none());
  assert!(bge_m3.get("dim").is_none());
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
    "f32:n/a f16:n/a bf16:n/a"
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
    "note: bf16 is refused on the cpu for every entry above except Qdrant/bm25 (n/a); candle has no cpu bf16 matmul"
  );
}
