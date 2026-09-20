//! The multi-vector counterpart of this module's dense `Reference`/`Tolerance` and sparse `SparseReference`/
//! `SparseTolerance`: a matrix per input rather than one pooled vector or one sparse row, stored the same
//! offset-delimited way the sparse fixture stores its own variable-length rows, plus a full late-interaction
//! score matrix (`multi_vector.safetensors`'s own `scores` tensor) so a golden test can cross-check
//! `multi_vector::late_interaction_score_for` end to end against the reference's own scoring, not only the raw
//! rows it reduces.

use std::collections::HashMap;
use std::fs;

use candding::Device;
use candding::MultiVectorEmbedding;
use candle_core::DType;
use candle_core::Tensor;
use serde::Deserialize;

use super::fixture_dir;

mod tolerance;

pub use tolerance::MultiVectorTolerance;
pub use tolerance::multi_vector_tolerance_for_dtype;

#[derive(Deserialize)]
pub struct MultiVectorMeta {
  pub model_id: String,
  /// The generator's own spelling of which multi-vector head this checkpoint runs (`scripts/gen_reference.py`'s
  /// `--head` value, e.g. `"m3_colbert"`), checked against `registry::multi_vector::MultiVectorHead`'s own serde
  /// name for the same id by `load_multi_vector_reference` below — the identical drift guard
  /// `sparse::SparseMeta::head`'s own doc names for `naver/splade-code-06B`'s fixture, applied here before this
  /// registry's first entry has the chance to grow a second one that could drift the same way.
  pub head: String,
  pub dim: usize,
  pub max_length: usize,
  pub n_inputs: usize,
  /// `float32` or `bfloat16`: the dtype the reference ran the encoder in.
  #[serde(default = "float32")]
  pub dtype: String,
  pub keeps_cls_row: bool,
  pub projection_in: usize,
  pub projection_out: usize,
  pub projection_bias: bool,
  pub normalize: bool,
  /// `multi_vector::ScoreReduction`'s own serde spelling (`"sum"` or `"mean_by_query_length"`), checked against
  /// the registry entry the same way `head` is.
  pub score_reduction: String,
  #[serde(default)]
  pub empty_tokens: Option<usize>,
  #[serde(default)]
  pub long_tokens: Option<usize>,
  /// Rows this fixture's own reference is known, by construction, to disagree with candding on for a structural
  /// (tokenization) reason, never a numeric one — the multi-vector counterpart of `sparse::ExpectedDivergence`.
  #[serde(default)]
  pub expected_row_count_divergence: Vec<ExpectedRowCountDivergence>,
}

fn float32() -> String {
  "float32".to_string()
}

/// One fixture row a reference is known, by construction, to disagree with candding's own row count on: the
/// row's input tokenizes to different ids through the reference's own `AutoTokenizer` pipeline than through the
/// published `tokenizer.json` candding replays, so dropping the same classification row from two different real
/// lengths leaves two different row counts, and no tolerance column could ever reconcile them. `BAAI/bge-m3`'s
/// `whitespace` row is the one instance today, the identical root cause `sparse::ExpectedDivergence`'s own doc
/// names for its sparse sibling's fixture.
#[derive(Deserialize)]
pub struct ExpectedRowCountDivergence {
  pub row: usize,
  pub name: String,
  pub candding_rows: usize,
  pub reference_rows: usize,
}

/// The multi-vector counterpart of `dense::Reference`/`sparse::SparseReference`: one `MultiVectorEmbedding` per
/// row of each of the three offset-delimited matrices the generator writes, plus the full `n_inputs × n_inputs`
/// late-interaction score matrix (`scores[i][j]` is input `i` as a query against input `j` as a document, through
/// `query`/`passage` respectively). `query` and `passage` equal `raw` for `BAAI/bge-m3` today (its own head marks
/// no distinction, `.superpowers/sdd/phase-4-facts.md` §5.3) but are kept as their own fields, mirroring
/// `SparseReference`'s identical choice, so a fixture format check always has real data to read and Part 3's own
/// checkpoints (which do carry a distinct query formula) need no format change here.
pub struct MultiVectorReference {
  pub raw: Vec<MultiVectorEmbedding>,
  pub query: Vec<MultiVectorEmbedding>,
  pub passage: Vec<MultiVectorEmbedding>,
  pub scores: Vec<Vec<f32>>,
  pub meta: MultiVectorMeta,
}

/// Mirrors `sparse::sparse_dtype_runs_on`/`dense::dtype_runs_on` against the multi-vector registry: candle has no
/// CPU BF16 matmul on any model, and `registry::multi_vector::dtype_needs_accelerator` is
/// `MultiVectorEntry::accel_only_dtypes`'s own check, mirroring both other registries'.
pub fn multi_vector_dtype_runs_on(model: &str, device: &Device, dtype: DType) -> bool {
  if device.is_cpu() && dtype == DType::BF16 {
    return false;
  }
  if device.is_cpu() && candding::registry::multi_vector::dtype_needs_accelerator(model, dtype) {
    return false;
  }
  candding::registry::multi_vector::lookup(model)
    .map(|d| d.dtypes.status(dtype) != candding::registry::Support::Unsupported)
    .unwrap_or(true)
}

/// Reads `multi_vector.safetensors`/`multi_vector_meta.json` — its own filenames, not `reference.safetensors`/
/// `meta.json` or `sparse.safetensors`/`sparse_meta.json`: `BAAI/bge-m3` already has both of those under the same
/// fixture directory, and reusing either name would collide with an existing fixture this catalog already reads.
pub fn load_multi_vector_reference(model_id: &str) -> MultiVectorReference {
  let dir = fixture_dir(model_id);
  let tensors: HashMap<String, Tensor> =
    candle_core::safetensors::load(dir.join("multi_vector.safetensors"), &Device::Cpu)
      .expect("multi_vector.safetensors");
  let meta: MultiVectorMeta = serde_json::from_str(
    &fs::read_to_string(dir.join("multi_vector_meta.json")).expect("multi_vector_meta.json"),
  )
  .expect("multi_vector_meta.json parses");
  assert_head_matches_registry(model_id, &meta.head, &meta.score_reduction);
  let scores = tensors["scores"].to_vec2::<f32>().expect("scores");
  MultiVectorReference {
    raw: rows_from_offsets(&tensors, "raw", meta.dim),
    query: rows_from_offsets(&tensors, "query", meta.dim),
    passage: rows_from_offsets(&tensors, "passage", meta.dim),
    scores,
    meta,
  }
}

/// Every golden test loads its fixture through `load_multi_vector_reference`, so this runs before any of them —
/// the multi-vector counterpart of `sparse::assert_head_matches_registry`, extended to the second fact this
/// milestone's own brief singles out for the same treatment: the score reduction. An id the multi-vector registry
/// does not carry has nothing to compare against and passes, the same as every other registry-drift guard in this
/// suite.
fn assert_head_matches_registry(model_id: &str, head: &str, score_reduction: &str) {
  let Some(descriptor) = candding::registry::multi_vector::lookup(model_id) else {
    return;
  };
  let registered_head =
    serde_json::to_value(descriptor.head).expect("MultiVectorHead always serializes to a string");
  assert_eq!(
    serde_json::Value::String(head.to_string()),
    registered_head,
    "{model_id}: multi_vector_meta.json's \"head\" ({head:?}) does not match the registry's own \
     MultiVectorHead ({registered_head}) for this id — regenerate the fixture or fix the registry entry"
  );
  let registered_reduction = serde_json::to_value(descriptor.score_reduction)
    .expect("ScoreReduction always serializes to a string");
  assert_eq!(
    serde_json::Value::String(score_reduction.to_string()),
    registered_reduction,
    "{model_id}: multi_vector_meta.json's \"score_reduction\" ({score_reduction:?}) does not match the \
     registry's own ScoreReduction ({registered_reduction}) for this id — the trap this milestone's own brief \
     names by name: a swapped reduction must fail here, not silently score every fixture with the wrong formula"
  );
}

/// One `MultiVectorEmbedding` per row of a `<name>_{values,offsets}` pair: `values` is `(total_rows, dim)`
/// flattened row-major, `offsets` is `n_inputs + 1` cumulative row counts, the dense-matrix counterpart of
/// `sparse::csr_rows`'s sparse-pair one.
fn rows_from_offsets(
  tensors: &HashMap<String, Tensor>,
  name: &str,
  dim: usize,
) -> Vec<MultiVectorEmbedding> {
  let values = tensors[format!("{name}_values").as_str()]
    .to_dtype(DType::F32)
    .expect("values dtype")
    .to_vec2::<f32>()
    .expect("values");
  let offsets = tensors[format!("{name}_offsets").as_str()]
    .to_vec1::<u32>()
    .expect("offsets");
  offsets
    .windows(2)
    .map(|pair| {
      let (start, end) = (pair[0] as usize, pair[1] as usize);
      MultiVectorEmbedding::from_rows(dim, values[start..end].iter().cloned())
    })
    .collect()
}

/// Compares one embedding with its reference at row granularity, aware of
/// `MultiVectorMeta::expected_row_count_divergence` — the multi-vector counterpart of `sparse::assert_sparse_row`:
/// a row named there is checked against the **recorded** row counts rather than against each other and then
/// returned early without a content comparison (the two sides' rows are not even known to align position-for-
/// position once their counts disagree), and every other row compares normally, per row, by cosine and max-abs —
/// `dense::assert_close`'s own two columns, applied once per row rather than once per pooled vector.
pub fn assert_multi_vector_row(
  label: &str,
  row: usize,
  actual: &MultiVectorEmbedding,
  expected: &MultiVectorEmbedding,
  tol: &MultiVectorTolerance,
  meta: &MultiVectorMeta,
) {
  if let Some(div) = meta
    .expected_row_count_divergence
    .iter()
    .find(|d| d.row == row)
  {
    assert!(
      actual.row_count() == div.candding_rows && expected.row_count() == div.reference_rows,
      "{label} ({}): the recorded divergence is stale — candding now returns {} rows (recorded {}), the \
       reference {} rows (recorded {}); if the two genuinely agree now, remove this row from \
       multi_vector_meta.json's expected_row_count_divergence and let it compare normally",
      div.name,
      actual.row_count(),
      div.candding_rows,
      expected.row_count(),
      div.reference_rows
    );
    return;
  }
  assert_eq!(
    actual.row_count(),
    expected.row_count(),
    "{label}: row count"
  );
  for (i, (a, e)) in actual.rows().zip(expected.rows()).enumerate() {
    let cos = super::cosine(a, e);
    let diff = super::max_abs_diff(&super::normalized(a), &super::normalized(e));
    assert!(
      cos >= tol.cosine && diff <= tol.max_abs,
      "{label}[{i}]: cosine {cos:.6} (min {}) max_abs {diff:.2e} (max {:.0e})\n actual   {a:?}\n expected {e:?}",
      tol.cosine,
      tol.max_abs
    );
  }
}

#[cfg(test)]
mod tests;
