//! The sparse counterpart of this module's dense `Tolerance`, `assert_close` and `Reference`: three tolerance
//! columns instead of five, a Jaccard of the two index sets in place of a per-element comparison, and a CSR
//! fixture format in place of one dense matrix per column. Split out of `mod.rs` so that file stays under the
//! house 300-line cap without dropping a test or an assertion to fit.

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
}

fn float32() -> String {
  "float32".to_string()
}

/// The sparse counterpart of `Reference`: one `SparseEmbedding` per row of each of the three CSR matrices the
/// generator writes. `query` and `passage` equal `raw` for both of today's heads — neither carries a template —
/// but are kept as their own fields rather than aliased to `raw`, so a fixture format check (or a future head
/// that does carry one) has real data to read.
pub struct SparseReference {
  pub raw: Vec<SparseEmbedding>,
  pub query: Vec<SparseEmbedding>,
  pub passage: Vec<SparseEmbedding>,
  pub meta: SparseMeta,
}

pub struct SparseTolerance {
  pub jaccard: f32,
  pub cosine: f32,
  pub max_abs: f32,
}

impl SparseTolerance {
  /// F32 model against the fp32 reference. A ruling floor: never loosened by a run, and a dtype that misses it
  /// gets a measured status instead of a passing test bent to fit it.
  pub const F32: SparseTolerance = SparseTolerance {
    jaccard: 1.0,
    cosine: 0.9999,
    max_abs: 1e-4,
  };
  /// SPLADE's own f16 run measured cosine 0.999990 to 1.000000 against its f32 run, with support Jaccard 0.963
  /// to 1.000 (the milestone's facts file, section 8.3): half precision moves which logits cross the `relu`
  /// threshold while leaving their direction alone. The floor sits under the worst of those.
  pub const F16: SparseTolerance = SparseTolerance {
    jaccard: 0.95,
    cosine: 0.999,
    max_abs: 5e-3,
  };
  /// SPLADE's own bf16 run measured cosine 0.999904 to 0.999975 with Jaccard as low as 0.926 — eight mantissa
  /// bits move more logits across the threshold than eleven do.
  pub const BF16: SparseTolerance = SparseTolerance {
    jaccard: 0.90,
    cosine: 0.999,
    max_abs: 5e-2,
  };
}

/// Which column applies, keyed only on the candding-side model's own compute dtype: unlike the dense table,
/// none of the three columns split by device or by the reference's own dtype, because both sparse references
/// are generated once, at f32, and every candding dtype is compared against that same run.
pub fn sparse_tolerance_for_dtype(dtype: DType) -> SparseTolerance {
  match dtype {
    DType::F16 => SparseTolerance::F16,
    DType::BF16 => SparseTolerance::BF16,
    _ => SparseTolerance::F32,
  }
}

/// Parallel to `dtype_runs_on`, against the sparse registry: candle has no CPU BF16 matmul, and a `SparseEntry`
/// has no `accel_only_dtypes` field of its own to check beyond that.
pub fn sparse_dtype_runs_on(model: &str, device: &Device, dtype: DType) -> bool {
  if device.is_cpu() && dtype == DType::BF16 {
    return false;
  }
  candding::registry::sparse::lookup(model)
    .map(|d| d.dtypes.status(dtype) != candding::registry::Support::Unsupported)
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
  SparseReference {
    raw: csr_rows(&tensors, "raw"),
    query: csr_rows(&tensors, "query"),
    passage: csr_rows(&tensors, "passage"),
    meta,
  }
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

/// The sparse counterpart of `assert_close`: a Jaccard of the two index sets, a cosine and a max-abs difference
/// over their union, computed in one merge over both sides' already-ascending indices (`SparseEmbedding`'s own
/// invariant, which this function consumes rather than re-checks). Two empty vectors are the same legitimate
/// answer — `bge-m3`'s `empty` and `whitespace` fixtures are exactly that, per the milestone's facts file — and
/// pass without dividing by a zero norm; `assert_close`'s own `cosine` would score that pair 0 and fail every
/// column. One empty against one non-empty is always a real difference and is never folded into that same pass.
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

#[cfg(test)]
mod tests {
  use super::*;

  fn se(pairs: &[(u32, f32)]) -> SparseEmbedding {
    SparseEmbedding::from_pairs(pairs.iter().copied())
  }

  #[test]
  fn identical_vectors_pass_the_tightest_column() {
    let a = se(&[(1, 0.5), (7, 1.5), (9, 0.25)]);
    let b = se(&[(1, 0.5), (7, 1.5), (9, 0.25)]);
    assert_sparse_close("identical", &a, &b, &SparseTolerance::F32);
  }

  /// `{1,2}` against `{1}`: intersection `{1}`, union `{1,2}` → Jaccard 1/2. Index 2's own tiny weight leaves
  /// the cosine and the max-abs both comfortably inside even the loosest column, so only Jaccard can fail this
  /// floor — a version that compared only the shared index would report Jaccard 1/1 = 1.0 and this floor would
  /// never fire.
  #[test]
  #[should_panic(expected = "jaccard 0.5000")]
  fn one_missing_index_is_measured_over_the_union_not_the_intersection() {
    let a = se(&[(1, 1.0), (2, 0.001)]);
    let b = se(&[(1, 1.0)]);
    let tol = SparseTolerance {
      jaccard: 0.7,
      ..SparseTolerance::BF16
    };
    assert_sparse_close("one missing", &a, &b, &tol);
  }

  #[test]
  fn two_empty_vectors_pass_without_dividing_by_a_zero_norm() {
    let empty = se(&[]);
    assert_sparse_close("both empty", &empty, &se(&[]), &SparseTolerance::F32);
  }

  #[test]
  #[should_panic(expected = "actual 0 nnz, expected 1 nnz")]
  fn one_empty_against_one_non_empty_fails_naming_both_counts() {
    let empty = se(&[]);
    let full = se(&[(3, 1.0)]);
    assert_sparse_close("mismatch", &empty, &full, &SparseTolerance::F32);
  }
}
