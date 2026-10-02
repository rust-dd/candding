//! The sparse counterpart of the dense `Tolerance`, `assert_close` and `Reference`: a Jaccard of the two index sets
//! in place of a per-element comparison, and a CSR fixture format in place of one dense matrix per column.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fs;

use candding::Device;
use candding::SparseEmbedding;
use candle_core::DType;
use candle_core::Tensor;
use serde::Deserialize;

use super::fixture_dir;

#[derive(Deserialize)]
pub struct SparseMeta {
  pub model_id: String,
  /// The generator's `--head` spelling (e.g. `"splade_tied"`), checked against `SparseHead`'s serde name for the id
  /// by `load_sparse_reference`, so a fixture cannot drift from the registry unnoticed.
  pub head: String,
  pub vocab_size: usize,
  pub max_length: usize,
  pub n_inputs: usize,
  /// `float32` or `bfloat16`: the dtype the reference ran the encoder in. The sparse head's own on-disk dtype
  /// (`meta.json`'s `head_dtype`) is a separate question `SparseMeta` does not carry, because no golden test
  /// reads it — `float32` for SPLADE, whose head shares storage with the tied embedding table, and always
  /// `float16` for bge-m3's own `sparse_linear.pt`, regardless of what this field says.
  #[serde(default = "float32")]
  pub dtype: String,
  #[serde(default)]
  pub empty_tokens: Option<usize>,
  #[serde(default)]
  pub long_tokens: Option<usize>,
  /// Rows this fixture's own reference is known, by construction, to disagree with candding on — never a
  /// numeric tolerance miss, always a structural one. Empty for every fixture but one today; see
  /// `ExpectedDivergence`'s own doc for what asserting one means.
  #[serde(default)]
  pub expected_divergence: Vec<ExpectedDivergence>,
}

fn float32() -> String {
  "float32".to_string()
}

/// A row whose input tokenizes differently through the reference's pipeline (`BAAI/bge-m3`'s `whitespace`), so no
/// tolerance reconciles it; `assert_sparse_row` requires the divergence and fails once the two sides agree again.
#[derive(Deserialize)]
pub struct ExpectedDivergence {
  /// Zero-based index into the fixture's own input order (`tests/fixtures/inputs.json`).
  pub row: usize,
  /// The input's own name, so a panic message names it without the reader having to count.
  pub name: String,
  /// candding's own non-zero count on this row, at every dtype — the divergence is a tokenization fact, so it
  /// does not vary with dtype the way a numeric miss would.
  pub candding_nnz: usize,
  /// The reference's own non-zero count on this row.
  pub reference_nnz: usize,
}

/// The sparse counterpart of `Reference`: one `SparseEmbedding` per row of each of the three CSR matrices the
/// generator writes. `query` and `passage` equal `raw` for three of today's four heads — none of `splade_mlm`,
/// `m3_linear` or `splade_tied` carries a template or a distinct query formula — but `mini_coil` is the
/// exception: its own `query` column is genuinely different from `raw`/`passage`, a uniformly-weighted pass
/// rather than a term-frequency-weighted one (`scripts/gen_reference.py`'s own `uniform_weight`). Kept as their
/// own fields rather than aliased to `raw` regardless, so a fixture format check always has real data to read.
pub struct SparseReference {
  pub raw: Vec<SparseEmbedding>,
  pub query: Vec<SparseEmbedding>,
  pub passage: Vec<SparseEmbedding>,
  pub meta: SparseMeta,
}

mod tolerance;

pub use tolerance::SparseTolerance;
pub use tolerance::sparse_tolerance_for_dtype;

/// Parallel to `dtype_runs_on`, against the sparse registry: candle has no CPU BF16 matmul on any model, and the
/// entry's own per-device row — the one `SparseTextEmbeddingBuilder::build` refuses from — marks a dtype
/// `Unsupported` everywhere or on the processor alone, so an accelerator-only dtype computes for real on the
/// accelerator and asserts the builder's refusal on the processor.
pub fn sparse_dtype_runs_on(model: &str, device: &Device, dtype: DType) -> bool {
  if device.is_cpu() && dtype == DType::BF16 {
    return false;
  }
  candding::registry::sparse::lookup(model)
    .map(|d| d.dtype_backends.status(dtype, device) != candding::registry::Support::Unsupported)
    .unwrap_or(true)
}

/// Reads `sparse.safetensors`/`sparse_meta.json`, not `reference.safetensors`/`meta.json`: bge-m3 already has a
/// dense fixture directory under the same id, and reusing the dense filenames for its sparse entry would read
/// (and the generator, write) the wrong artifact.
pub fn load_sparse_reference(model_id: &str) -> SparseReference {
  let dir = fixture_dir(model_id);
  let tensors: HashMap<String, Tensor> =
    candle_core::safetensors::load(dir.join("sparse.safetensors"), &Device::Cpu)
      .expect("sparse.safetensors");
  let meta: SparseMeta = serde_json::from_str(
    &fs::read_to_string(dir.join("sparse_meta.json")).expect("sparse_meta.json"),
  )
  .expect("sparse_meta.json parses");
  assert_head_matches_registry(model_id, &meta.head);
  SparseReference {
    raw: csr_rows(&tensors, "raw"),
    query: csr_rows(&tensors, "query"),
    passage: csr_rows(&tensors, "passage"),
    meta,
  }
}

/// Every golden test loads its fixture through `load_sparse_reference`, so this runs before any of them, on
/// every run, rather than living as a one-off check someone has to remember to call. An id the sparse registry
/// does not carry has nothing to compare against and passes, the same as `sparse_dtype_runs_on`'s own unregistered
/// case above.
fn assert_head_matches_registry(model_id: &str, head: &str) {
  let Some(descriptor) = candding::registry::sparse::lookup(model_id) else {
    return;
  };
  let registered =
    serde_json::to_value(descriptor.head).expect("SparseHead always serializes to a JSON string");
  assert_eq!(
    serde_json::Value::String(head.to_string()),
    registered,
    "{model_id}: sparse_meta.json's \"head\" ({head:?}) does not match the registry's own SparseHead \
     ({registered}) for this id — regenerate the fixture or fix the registry entry, whichever is stale"
  );
}

/// One `SparseEmbedding` per row of a `<name>_{indices,values,offsets}` CSR triple. Folding each row through
/// `SparseEmbedding::from_pairs` canonicalizes it (ascending, deduplicated, positive-only) regardless of the
/// order the generator wrote it in, the same guarantee every other caller of that type gets.
fn csr_rows(tensors: &HashMap<String, Tensor>, name: &str) -> Vec<SparseEmbedding> {
  let indices = tensors[format!("{name}_indices").as_str()]
    .to_vec1::<u32>()
    .expect("indices");
  let values = tensors[format!("{name}_values").as_str()]
    .to_vec1::<f32>()
    .expect("values");
  let offsets = tensors[format!("{name}_offsets").as_str()]
    .to_vec1::<u32>()
    .expect("offsets");
  offsets
    .windows(2)
    .map(|pair| {
      let (start, end) = (pair[0] as usize, pair[1] as usize);
      SparseEmbedding::from_pairs(
        indices[start..end]
          .iter()
          .copied()
          .zip(values[start..end].iter().copied()),
      )
    })
    .collect()
}

/// The sparse `assert_close`: Jaccard, cosine and max-abs over the union of both ascending index sets. Two empty
/// vectors agree (bge-m3's `empty` fixture) without dividing by a zero norm; an empty and a non-empty one never do.
pub fn assert_sparse_close(
  label: &str,
  actual: &SparseEmbedding,
  expected: &SparseEmbedding,
  tol: &SparseTolerance,
) {
  if actual.is_empty() && expected.is_empty() {
    return;
  }
  assert!(
    !actual.is_empty() && !expected.is_empty(),
    "{label}: one side is empty (actual {} nnz, expected {} nnz)",
    actual.len(),
    expected.len()
  );
  let (mut i, mut j) = (0usize, 0usize);
  let (mut union, mut intersection) = (0usize, 0usize);
  let mut max_abs = 0f32;
  loop {
    match (actual.indices.get(i), expected.indices.get(j)) {
      (None, None) => break,
      (Some(_), None) => {
        max_abs = max_abs.max(actual.values[i].abs());
        union += 1;
        i += 1;
      }
      (None, Some(_)) => {
        max_abs = max_abs.max(expected.values[j].abs());
        union += 1;
        j += 1;
      }
      (Some(a), Some(b)) => match a.cmp(b) {
        Ordering::Less => {
          max_abs = max_abs.max(actual.values[i].abs());
          union += 1;
          i += 1;
        }
        Ordering::Greater => {
          max_abs = max_abs.max(expected.values[j].abs());
          union += 1;
          j += 1;
        }
        Ordering::Equal => {
          max_abs = max_abs.max((actual.values[i] - expected.values[j]).abs());
          union += 1;
          intersection += 1;
          i += 1;
          j += 1;
        }
      },
    }
  }
  let jaccard = intersection as f32 / union as f32;
  let norm_a = actual.dot(actual).sqrt();
  let norm_b = expected.dot(expected).sqrt();
  let cosine = actual.dot(expected) / (norm_a * norm_b).max(1e-12);
  assert!(
    jaccard >= tol.jaccard && cosine >= tol.cosine && max_abs <= tol.max_abs,
    "{label}: jaccard {jaccard:.4} (min {}) cosine {cosine:.6} (min {}) max_abs {max_abs:.2e} (max {:.0e}) — actual {} nnz, expected {} nnz",
    tol.jaccard,
    tol.cosine,
    tol.max_abs,
    actual.len(),
    expected.len()
  );
}

/// The sparse counterpart of `assert_close` at row granularity, but aware of `SparseMeta::expected_divergence`:
/// a row named there is checked against the **recorded** counts rather than against each other — the row is
/// verified as a known disagreement, not skipped — and every other row compares normally through
/// `assert_sparse_close`. A stale annotation (either side's count no longer matches what was recorded) fails
/// loudly and names itself as stale, rather than silently letting a real disagreement close without anyone
/// updating the record, or silently letting the row start comparing normally with a floor it may not clear.
pub fn assert_sparse_row(
  label: &str,
  row: usize,
  actual: &SparseEmbedding,
  expected: &SparseEmbedding,
  tol: &SparseTolerance,
  meta: &SparseMeta,
) {
  if let Some(div) = meta.expected_divergence.iter().find(|d| d.row == row) {
    assert!(
      actual.len() == div.candding_nnz && expected.len() == div.reference_nnz,
      "{label} ({}): the recorded divergence is stale — candding now returns {} nnz (recorded {}), the \
       reference {} nnz (recorded {}); if the two genuinely agree now, remove this row from \
       sparse_meta.json's expected_divergence and let it compare normally",
      div.name,
      actual.len(),
      div.candding_nnz,
      expected.len(),
      div.reference_nnz
    );
    return;
  }
  assert_sparse_close(label, actual, expected, tol);
}

#[cfg(test)]
mod tests;
