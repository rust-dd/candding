//! The `golden_multi_vector_dtype!` test-module generator, split out of `multi_vector_macros.rs` once adding the
//! redesigned `check_scores!` (required row-count assertions for a divergent pair rather than a silent skip, and
//! the doc comment explaining why) pushed that file to the house 300-line cap — the same move `sparse_dtype_macros.rs`
//! made out of `sparse_macros.rs` for the identical reason. Depends on `check_scores!`, defined there; `mod.rs`
//! declares that module first so this one's own macro-expansion site sees it.
//!
//! Every integration-test file under `tests/` compiles this module as its own crate and uses only a subset of
//! these macros; `#![allow(unused_macros)]` keeps the rest from being a hard error under `-D warnings`.
#![allow(unused_macros)]

/// Four tests for one multi-vector registry model at an explicit dtype — the multi-vector counterpart of
/// `golden_sparse_dtype!`.
macro_rules! golden_multi_vector_dtype {
  ($module:ident, $id:literal, $dtype:expr) => {
    mod $module {
      use super::*;

      const ID: &str = $id;
      const DTYPE: DType = $dtype;
      static MODEL: std::sync::OnceLock<MultiVectorTextEmbedding> = std::sync::OnceLock::new();

      fn model() -> Option<&'static MultiVectorTextEmbedding> {
        let device = support::test_device();
        if !support::multi_vector_dtype_runs_on(ID, &device, DTYPE) {
          let err = MultiVectorTextEmbedding::builder(ID)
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
          MultiVectorTextEmbedding::builder(ID)
            .device(device)
            .dtype(DTYPE)
            .build()
            .expect("model loads")
        }))
      }

      fn tolerance() -> support::MultiVectorTolerance {
        support::multi_vector_tolerance_for_dtype(&support::test_device(), DTYPE, "float32")
      }

      fn texts() -> Vec<String> {
        support::load_inputs()
          .into_iter()
          .map(|item| item.text)
          .collect()
      }

      fn check_rows(
        label: &str,
        actual: &[MultiVectorEmbedding],
        expected: &[MultiVectorEmbedding],
        tol: &support::MultiVectorTolerance,
        meta: &support::MultiVectorMeta,
      ) {
        assert_eq!(actual.len(), expected.len(), "{label}: row count");
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
          support::assert_multi_vector_row(
            &format!("{ID} {DTYPE:?} {label}[{i}]"),
            i,
            a,
            e,
            tol,
            meta,
          );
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
        let reference = support::load_multi_vector_reference(ID);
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
        let reference = support::load_multi_vector_reference(ID);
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
        let reference = support::load_multi_vector_reference(ID);
        check_rows(
          "passage",
          &model.passage_embed(&texts(), None).unwrap(),
          &reference.passage,
          &tolerance(),
          &reference.meta,
        );
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn late_interaction_scores_match_the_reference() {
        let Some(model) = model() else { return };
        let reference = support::load_multi_vector_reference(ID);
        check_scores!(model, &reference, tolerance());
      }
    }
  };
}
