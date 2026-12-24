#![allow(unused_macros)]

/// A dtype the device cannot run makes every test assert the builder's refusal.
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
            .revision(support::sparse_metadata(ID).revision)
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
            .revision(support::sparse_metadata(ID).revision)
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
          &model.query_embed(&texts(), None).unwrap(),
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
          &model.passage_embed(&texts(), None).unwrap(),
          &reference.passage,
          &tolerance(),
          &reference.meta,
        );
      }
    }
  };
}
