//! The per-dtype test-module generators: `golden_dense_dtype!` and its accelerator-only sibling `golden_dense_dtype_accel!`.
//!
//! Every integration-test file under `tests/` compiles this module as its own crate and uses only a subset of these macros; `#![allow(unused_macros)]` keeps the rest from being a hard error under `-D warnings`.

#![allow(unused_macros)]

/// Six golden tests for one model at an explicit dtype. `$accel_only` modules run on the accelerator only, either
/// because the model does not fit a CPU run or because candle's CPU f16 matmul (which accumulates in f16) drifts
/// past the column; they fail loudly without `CANDDING_TEST_DEVICE=auto`; a dtype the device cannot run makes every
/// test assert the builder's refusal.
macro_rules! golden_dense_dtype_impl {
  ($module:ident, $id:literal, $dtype:expr, $accel_only:expr, #[$gate:meta]) => {
    mod $module {
      use super::*;

      const ID: &str = $id;
      const DTYPE: DType = $dtype;
      const ACCEL_ONLY: bool = $accel_only;
      static MODEL: std::sync::OnceLock<TextEmbedding> = std::sync::OnceLock::new();

      fn model() -> Option<&'static TextEmbedding> {
        let device = support::test_device();
        if ACCEL_ONLY {
          assert!(
            !device.is_cpu(),
            "{ID} in {DTYPE:?} needs an accelerator: run with CANDDING_TEST_DEVICE=auto"
          );
        }
        if !support::dtype_runs_on(ID, &device, DTYPE) {
          let err = TextEmbedding::builder(ID)
            .device(device)
            .dtype(DTYPE)
            .build()
            .err()
            .expect("an unsupported dtype is refused before loading");
          assert!(
            matches!(
              err,
              CanddingError::UnsupportedOnDevice { .. } | CanddingError::UnsupportedDtype { .. }
            ),
            "{err}"
          );
          return None;
        }
        Some(MODEL.get_or_init(|| {
          TextEmbedding::builder(ID)
            .device(device)
            .dtype(DTYPE)
            .build()
            .expect("model loads")
        }))
      }

      fn tolerance(reference: &support::Reference) -> Tolerance {
        support::tolerance_for_dtype(&support::test_device(), DTYPE, &reference.meta.dtype)
      }

      fn texts() -> Vec<String> {
        support::load_inputs()
          .into_iter()
          .map(|item| item.text)
          .collect()
      }

      fn check_rows(label: &str, actual: &[Vec<f32>], expected: &[Vec<f32>], tol: &Tolerance) {
        assert_eq!(actual.len(), expected.len(), "{label}: row count");
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
          support::assert_close(&format!("{ID} {DTYPE:?} {label}[{i}]"), a, e, tol);
        }
      }

      #[test]
      #[$gate]
      fn raw_matches_reference() {
        let Some(model) = model() else { return };
        assert_eq!(model.dtype(), DTYPE);
        let reference = support::load_reference(ID);
        check_rows(
          "raw",
          &model.embed(&texts(), None).unwrap(),
          &reference.raw,
          &tolerance(&reference),
        );
      }

      #[test]
      #[$gate]
      fn query_matches_reference() {
        let Some(model) = model() else { return };
        let reference = support::load_reference(ID);
        check_rows(
          "query",
          &model.query_embed(&texts(), None).unwrap(),
          &reference.query,
          &tolerance(&reference),
        );
      }

      #[test]
      #[$gate]
      fn passage_matches_reference() {
        let Some(model) = model() else { return };
        let reference = support::load_reference(ID);
        check_rows(
          "passage",
          &model.passage_embed(&texts(), None).unwrap(),
          &reference.passage,
          &tolerance(&reference),
        );
      }

      #[test]
      #[$gate]
      fn single_matches_batch() {
        let Some(model) = model() else { return };
        let texts = texts();
        let batched = model.embed(&texts, Some(4)).unwrap();
        let tol = tolerance(&support::load_reference(ID));
        for (i, text) in texts.iter().enumerate() {
          let alone = model.embed(&[text], None).unwrap();
          let diff = support::max_abs_diff(&alone[0], &batched[i]);
          assert!(
            diff <= tol.single_vs_batch,
            "{ID} {DTYPE:?} input {i}: single vs batch max_abs {diff:.2e}"
          );
        }
      }

      #[test]
      #[$gate]
      fn unit_norm_when_normalized() {
        let Some(model) = model() else { return };
        if !model.descriptor().normalize {
          return;
        }
        let tol = tolerance(&support::load_reference(ID));
        for (i, row) in model.embed(&texts(), None).unwrap().iter().enumerate() {
          let n = support::norm(row);
          assert!(
            (n - 1.0).abs() <= tol.norm,
            "{ID} {DTYPE:?} input {i}: norm {n}"
          );
        }
      }

      #[test]
      #[$gate]
      fn sts_smoke() {
        let Some(model) = model() else { return };
        let reference = support::load_reference(ID);
        let pairs = support::load_sts();
        let left: Vec<String> = pairs.iter().map(|p| p.a.clone()).collect();
        let right: Vec<String> = pairs.iter().map(|p| p.b.clone()).collect();
        let left = model.embed(&left, None).unwrap();
        let right = model.embed(&right, None).unwrap();
        let sims: Vec<f64> = left
          .iter()
          .zip(&right)
          .map(|(a, b)| support::cosine(a, b) as f64)
          .collect();
        let gold: Vec<f64> = pairs.iter().map(|p| p.score).collect();
        let rho = support::spearman(&sims, &gold);
        let floor = reference.meta.sts_spearman - tolerance(&reference).sts_slack;
        assert!(
          rho >= floor,
          "{ID} {DTYPE:?}: sts spearman {rho:.4} below {floor:.4}"
        );
      }
    }
  };
}

macro_rules! golden_dense_dtype {
  ($module:ident, $id:literal, $dtype:expr) => {
    golden_dense_dtype_impl!($module, $id, $dtype, false, #[cfg_attr(not(feature = "model-tests"), ignore)]);
  };
}

macro_rules! golden_dense_dtype_accel {
  ($module:ident, $id:literal, $dtype:expr) => {
    golden_dense_dtype_impl!(
      $module,
      $id,
      $dtype,
      true,
      #[cfg_attr(not(all(feature = "model-tests", any(feature = "metal", feature = "cuda"))), ignore)]
    );
  };
}

/// Three tests for one sparse registry model at an explicit dtype — the sparse counterpart of
/// `golden_dense_dtype!`, with no accelerator-only sibling yet: a dtype a device cannot run makes every test
/// assert the builder's refusal, the same way the dense one does. `query_matches_reference` goes through
/// `embed_query`, not `embed`, the same reason `golden_sparse!`'s own copy does: `MiniCoil`'s own query
/// weighting genuinely differs from its passage one, and the shared `SparseModel::forward_query` default makes
/// this a no-op for the other three heads rather than a second call needing its own reference.
macro_rules! golden_sparse_dtype {
  ($module:ident, $id:literal, $dtype:expr) => {
    mod $module {
      use super::*;

      const ID: &str = $id;
      const DTYPE: DType = $dtype;
      static MODEL: std::sync::OnceLock<SparseTextEmbedding> = std::sync::OnceLock::new();

      fn model() -> Option<&'static SparseTextEmbedding> {
        let device = support::test_device();
        if !support::sparse_dtype_runs_on(ID, &device, DTYPE) {
          let err = SparseTextEmbedding::builder(ID)
            .device(device)
            .dtype(DTYPE)
            .build()
            .err()
            .expect("an unsupported dtype is refused before loading");
          assert!(
            matches!(
              err,
              CanddingError::UnsupportedOnDevice { .. } | CanddingError::UnsupportedDtype { .. }
            ),
            "{err}"
          );
          return None;
        }
        Some(MODEL.get_or_init(|| {
          SparseTextEmbedding::builder(ID)
            .device(device)
            .dtype(DTYPE)
            .build()
            .expect("model loads")
        }))
      }

      fn tolerance() -> support::SparseTolerance {
        support::sparse_tolerance_for_dtype(&support::test_device(), DTYPE)
      }

      fn texts() -> Vec<String> {
        support::load_inputs()
          .into_iter()
          .map(|item| item.text)
          .collect()
      }

      fn check_rows(
        label: &str,
        actual: &[SparseEmbedding],
        expected: &[SparseEmbedding],
        tol: &support::SparseTolerance,
        meta: &support::SparseMeta,
      ) {
        assert_eq!(actual.len(), expected.len(), "{label}: row count");
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
          support::assert_sparse_row(&format!("{ID} {DTYPE:?} {label}[{i}]"), i, a, e, tol, meta);
        }
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn raw_matches_reference() {
        let Some(model) = model() else { return };
        assert_eq!(model.dtype(), DTYPE);
        let reference = support::load_sparse_reference(ID);
        check_rows(
          "raw",
          &model.embed(&texts(), None).unwrap(),
          &reference.raw,
          &tolerance(),
          &reference.meta,
        );
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn query_matches_reference() {
        let Some(model) = model() else { return };
        let reference = support::load_sparse_reference(ID);
        check_rows(
          "query",
          &model.embed_query(&texts(), None).unwrap(),
          &reference.query,
          &tolerance(),
          &reference.meta,
        );
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn passage_matches_reference() {
        let Some(model) = model() else { return };
        let reference = support::load_sparse_reference(ID);
        check_rows(
          "passage",
          &model.embed(&texts(), None).unwrap(),
          &reference.passage,
          &tolerance(),
          &reference.meta,
        );
      }
    }
  };
}
