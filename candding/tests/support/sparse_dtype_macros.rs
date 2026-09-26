//! The `golden_sparse_dtype!` test-module generator, split out of `dtype_macros.rs` so that file stays under the
//! house 300-line cap: with this macro included it measured 301 lines, and the file-size rule applies to test
//! files the same way it applies to library ones.
//!
//! Every integration-test file under `tests/` compiles this module as its own crate and uses only a subset of
//! these macros; `#![allow(unused_macros)]` keeps the rest from being a hard error under `-D warnings`.
#![allow(unused_macros)]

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
      /// Lives for the whole test process the same way `golden_dense!`'s own `MODEL` does; see that macro's own
      /// doc (`macros.rs`) for the measured wall-clock cost of dropping this cache and the decision to keep it.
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
        assert_eq!(
          model.weights_dtype(),
          DTYPE,
          "{ID}: the loaded weights' own dtype"
        );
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
