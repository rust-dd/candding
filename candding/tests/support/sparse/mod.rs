//! Sparse fixtures compare index sets by Jaccard and store rows as CSR.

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
  pub revision: String,
  pub model_id: String,
  pub head: String,
  pub vocab_size: usize,
  pub max_length: usize,
  pub n_inputs: usize,
  /// `float32` or `bfloat16`: the dtype the reference ran the encoder in.
  #[serde(default = "float32")]
  pub dtype: String,
  #[serde(default)]
  pub empty_tokens: Option<usize>,
  #[serde(default)]
  pub long_tokens: Option<usize>,
  /// Rows the reference disagrees on for a structural reason, never a numeric one.
  #[serde(default)]
  pub expected_divergence: Vec<ExpectedDivergence>,
}

fn float32() -> String {
  "float32".to_string()
}

/// A row the reference tokenizes differently (`BAAI/bge-m3`'s `whitespace`), so no tolerance reconciles it.
#[derive(Deserialize)]
pub struct ExpectedDivergence {
  /// Zero-based index into the fixture's own input order (`tests/fixtures/inputs.json`).
  pub row: usize,
  pub name: String,
  /// The same at every dtype, since the divergence is a tokenization fact.
  pub candding_nnz: usize,
  pub reference_nnz: usize,
}

/// `query` differs from `raw` only for `mini_coil`, whose query pass is uniformly weighted.
pub struct SparseReference {
  pub raw: Vec<SparseEmbedding>,
  pub query: Vec<SparseEmbedding>,
  pub passage: Vec<SparseEmbedding>,
  pub meta: SparseMeta,
}

mod tolerance;

pub use tolerance::SparseTolerance;
pub use tolerance::sparse_tolerance_for_dtype;

pub fn sparse_dtype_runs_on(model: &str, device: &Device, dtype: DType) -> bool {
  if device.is_cpu() && dtype == DType::BF16 {
    return false;
  }
  candding::registry::sparse::lookup(model)
    .map(|d| d.dtype_backends.status(dtype, device) != candding::registry::Support::Unsupported)
    .unwrap_or(true)
}

pub fn sparse_metadata(model_id: &str) -> SparseMeta {
  let path = fixture_dir(model_id).join("sparse_meta.json");
  serde_json::from_slice(&fs::read(path).expect("sparse_meta.json"))
    .expect("sparse_meta.json parses")
}

pub fn load_sparse_reference(model_id: &str) -> SparseReference {
  let dir = fixture_dir(model_id);
  let tensors: HashMap<String, Tensor> =
    candle_core::safetensors::load(dir.join("sparse.safetensors"), &Device::Cpu)
      .expect("sparse.safetensors");
  let meta = sparse_metadata(model_id);
  assert_head_matches_registry(model_id, &meta.head);
  SparseReference {
    raw: csr_rows(&tensors, "raw"),
    query: csr_rows(&tensors, "query"),
    passage: csr_rows(&tensors, "passage"),
    meta,
  }
}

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

/// `from_pairs` canonicalizes each row whatever order the generator wrote it in.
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

/// Two empty vectors agree without dividing by a zero norm; an empty and a non-empty one never do.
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

/// A row named in `expected_divergence` is checked against its recorded counts and fails once they go stale.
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
