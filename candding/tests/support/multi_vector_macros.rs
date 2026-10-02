//! `check_scores!` and `golden_multi_vector!`, the multi-vector counterpart of `sparse_macros.rs` — `golden_
//! multi_vector_dtype!` moved out to its own `multi_vector_dtype_macros.rs` once the redesigned `check_scores!`
//! (required row-count assertions for a divergent pair rather than a silent skip, and the doc comment explaining
//! why) pushed this file past the house 300-line cap, the same move `sparse_dtype_macros.rs` made out of
//! `sparse_macros.rs` for the identical reason.
//!
//! Every integration-test file under `tests/` compiles this module as its own crate and uses only a subset of
//! these macros; `#![allow(unused_macros)]` keeps the rest from being a hard error under `-D warnings`.
#![allow(unused_macros)]

/// Scores all `n × n` pairs, `query_embed` against `embed`; a pair listed in `expected_row_count_divergence`
/// asserts its exact row counts instead of a score, since a row-count mismatch can move a MaxSim score either way.
macro_rules! check_scores {
  ($model:expr, $reference:expr, $tol:expr) => {{
    let reference = $reference;
    let texts = support::load_inputs()
      .into_iter()
      .map(|item| item.text)
      .collect::<Vec<_>>();
    let queries = $model.query_embed(&texts, None).unwrap();
    let documents = $model.embed(&texts, None).unwrap();
    let reduction = $model.descriptor().score_reduction;
    let masked_document_row_fill = $model.descriptor().masked_document_row_fill;
    let divergence_for = |row: usize| {
      reference
        .meta
        .expected_row_count_divergence
        .iter()
        .find(|d| d.row == row)
    };
    for i in 0..texts.len() {
      for j in 0..texts.len() {
        let query_divergence = divergence_for(i);
        let document_divergence = divergence_for(j);
        if query_divergence.is_none() && document_divergence.is_none() {
          let actual = candding::multi_vector::late_interaction_score_for(
            reduction,
            &queries[i],
            &documents[j],
            masked_document_row_fill,
          );
          let expected = reference.scores[i][j];
          let diff = (actual - expected).abs();
          assert!(
            diff <= $tol.score_max_abs,
            "score[{i}][{j}]: actual {actual} expected {expected} diff {diff:.4e} (max {:.0e})",
            $tol.score_max_abs
          );
          continue;
        }
        if let Some(div) = query_divergence {
          assert_eq!(
            queries[i].row_count(),
            div.candding_rows,
            "score[{i}][{j}]: query {i} ({}) no longer matches its recorded row-count divergence — {} rows \
             now, {} recorded; if the tokenizers have converged, remove this row from \
             expected_row_count_divergence and let it score normally",
            div.name,
            queries[i].row_count(),
            div.candding_rows
          );
        }
        if let Some(div) = document_divergence {
          assert_eq!(
            documents[j].row_count(),
            div.candding_rows,
            "score[{i}][{j}]: document {j} ({}) no longer matches its recorded row-count divergence — {} \
             rows now, {} recorded; if the tokenizers have converged, remove this row from \
             expected_row_count_divergence and let it score normally",
            div.name,
            documents[j].row_count(),
            div.candding_rows
          );
        }
      }
    }
  }};
}

/// Six tests for one multi-vector registry model at its default dtype: `raw` through `embed`, `passage` through
/// `passage_embed` and `query` through `query_embed`.
macro_rules! golden_multi_vector {
  ($module:ident, $id:literal) => {
    mod $module {
      use super::*;

      const ID: &str = $id;
      static MODEL: std::sync::OnceLock<MultiVectorTextEmbedding> = std::sync::OnceLock::new();

      pub(crate) fn model() -> &'static MultiVectorTextEmbedding {
        MODEL.get_or_init(|| {
          MultiVectorTextEmbedding::builder(ID)
            .device(support::test_device())
            .build()
            .expect("model loads")
        })
      }

      fn tolerance() -> support::MultiVectorTolerance {
        support::multi_vector_tolerance_for_dtype(
          &support::test_device(),
          model().dtype(),
          "float32",
        )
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
          support::assert_multi_vector_row(&format!("{ID} {label}[{i}]"), i, a, e, tol, meta);
        }
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn raw_matches_reference() {
        let model = model();
        let reference = support::load_multi_vector_reference(ID);
        assert_eq!(
          model.weights_dtype(),
          model.dtype(),
          "{ID}: the loaded weights' own dtype"
        );
        assert_eq!(model.descriptor().projection_out, reference.meta.dim);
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
        let reference = support::load_multi_vector_reference(ID);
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
        let reference = support::load_multi_vector_reference(ID);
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
        let reference = support::load_multi_vector_reference(ID);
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

      /// Cross-checks `multi_vector::late_interaction_score_for` end to end: candding's own forward-passed rows,
      /// reduced by this checkpoint's own registered `score_reduction`, against the reference's own
      /// `colbert_score` computed over its own rows — two independent forward passes feeding the identical
      /// formula, the test this milestone's own "make a test fail if [the reduction] is ignored" requirement
      /// asks for at the golden-suite level, not only in `multi_vector::reduction`'s own hand-built unit tests.
      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn late_interaction_scores_match_the_reference() {
        let model = model();
        let reference = support::load_multi_vector_reference(ID);
        check_scores!(model, &reference, tolerance());
      }
    }
  };
}
