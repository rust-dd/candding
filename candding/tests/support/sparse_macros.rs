#![allow(unused_macros)]

/// A call site needs `SparseTextEmbedding` and `SparseEmbedding` in scope.
macro_rules! golden_sparse {
  ($module:ident, $id:literal) => {
    mod $module {
      use super::*;

      const ID: &str = $id;
      static MODEL: std::sync::OnceLock<SparseTextEmbedding> = std::sync::OnceLock::new();

      /// `pub(crate)` so `splade_code_batch_tolerance` reuses this cached model.
      pub(crate) fn model() -> &'static SparseTextEmbedding {
        MODEL.get_or_init(|| {
          SparseTextEmbedding::builder(ID)
            .revision(support::sparse_metadata(ID).revision)
            .device(support::test_device())
            .build()
            .expect("model loads")
        })
      }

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
          &model().query_embed(&texts(), None).unwrap(),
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
          &model().passage_embed(&texts(), None).unwrap(),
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
