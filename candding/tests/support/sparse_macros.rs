//! The `golden_sparse!` test-module generator, split out of `macros.rs` so that file stays under the house
//! 300-line cap: with this macro included it measured 366 lines, and the file-size rule applies to test files
//! the same way it applies to library ones. `golden_sparse_dtype!` has since made the same move for the same
//! reason and lives in `sparse_dtype_macros.rs`.
//!
//! Every integration-test file under `tests/` compiles this module as its own crate and uses only a subset of
//! these macros; `#![allow(unused_macros)]` keeps the rest from being a hard error under `-D warnings`.

#![allow(unused_macros)]

/// Five tests for one sparse registry model at its default dtype — the sparse counterpart of `golden_dense!`.
/// `raw` and `passage` are both checked against plain `embed`, since neither carries a template at this level;
/// `query` is checked against `embed_query`, which is `embed` itself for every head but `MiniCoil` (`SparseModel`'s
/// own default `forward_query` just calls `forward`) and a genuinely different weighting for that one head — so
/// this one test is exercising a real, distinct code path for `MiniCoil` and a no-op indirection for the other
/// three, rather than always comparing the same call against three copies of one fixture column. The call site
/// needs `SparseTextEmbedding` and `SparseEmbedding` in scope alongside `support`, the same way a `golden_dense!`
/// call site needs `TextEmbedding` and `Tolerance`.
macro_rules! golden_sparse {
  ($module:ident, $id:literal) => {
    mod $module {
      use super::*;

      const ID: &str = $id;
      /// Lives for the whole test process the same way `golden_dense!`'s own `MODEL` does (`macros.rs`); see
      /// that macro's own doc for the measured wall-clock cost of dropping this cache and the decision to keep
      /// it, including `SparseHead::MiniCoil`'s own measured build cost specifically, the most expensive of the
      /// heads measured there.
      static MODEL: std::sync::OnceLock<SparseTextEmbedding> = std::sync::OnceLock::new();

      /// `pub(crate)` rather than private: `splade_code_batch_tolerance` (a sibling module, not a descendant of
      /// this one) reuses this same cached instance instead of building its own second copy of the model.
      pub(crate) fn model() -> &'static SparseTextEmbedding {
        MODEL.get_or_init(|| {
          SparseTextEmbedding::builder(ID)
            .device(support::test_device())
            .build()
            .expect("model loads")
        })
      }

      /// Follows the dtype the builder resolved and the device the suite is running on, the same way
      /// `golden_dense!`'s own `tolerance` does.
      fn tolerance() -> support::SparseTolerance {
        support::sparse_tolerance_for_dtype(&support::test_device(), model().dtype())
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
          support::assert_sparse_row(&format!("{ID} {label}[{i}]"), i, a, e, tol, meta);
        }
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn raw_matches_reference() {
        let model = model();
        let reference = support::load_sparse_reference(ID);
        assert_eq!(
          model.weights_dtype(),
          model.dtype(),
          "{ID}: the loaded weights' own dtype"
        );
        assert_eq!(model.descriptor().vocab_size, reference.meta.vocab_size);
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
        let reference = support::load_sparse_reference(ID);
        check_rows(
          "query",
          &model().embed_query(&texts(), None).unwrap(),
          &reference.query,
          &tolerance(),
          &reference.meta,
        );
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn passage_matches_reference() {
        let reference = support::load_sparse_reference(ID);
        check_rows(
          "passage",
          &model().embed(&texts(), None).unwrap(),
          &reference.passage,
          &tolerance(),
          &reference.meta,
        );
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn deterministic() {
        let model = model();
        let texts = texts();
        assert_eq!(
          model.embed(&texts, None).unwrap(),
          model.embed(&texts, None).unwrap()
        );
      }

      /// Mirrors `golden_dense!`'s own long/empty test: models whose limit is below the long fixture truncate
      /// to it, the others count it exactly as the reference tokenizer did.
      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn long_and_empty_inputs_count_like_the_reference() {
        let model = model();
        let reference = support::load_sparse_reference(ID);
        let long = support::load_inputs()
          .into_iter()
          .find(|item| item.name == "long")
          .unwrap()
          .text;
        assert_eq!(model.max_length(), reference.meta.max_length);
        let count = model.token_count(&[long]).unwrap()[0];
        assert!(
          count <= model.max_length(),
          "{ID}: {count} tokens over the limit"
        );
        match reference.meta.long_tokens {
          Some(expected) => assert_eq!(count, expected, "{ID}: long fixture token count"),
          None => assert_eq!(
            count,
            model.max_length(),
            "{ID}: the long fixture must hit the limit"
          ),
        }
        assert_eq!(
          model.token_count(&[""]).unwrap(),
          vec![reference.meta.empty_tokens.unwrap_or(2)]
        );
      }
    }
  };
}
