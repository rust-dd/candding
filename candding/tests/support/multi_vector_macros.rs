//! `check_scores!` and `golden_multi_vector!`, the multi-vector counterpart of `sparse_macros.rs` — `golden_
//! multi_vector_dtype!` moved out to its own `multi_vector_dtype_macros.rs` once the redesigned `check_scores!`
//! (required row-count assertions for a divergent pair rather than a silent skip, and the doc comment explaining
//! why) pushed this file past the house 300-line cap, the same move `sparse_dtype_macros.rs` made out of
//! `sparse_macros.rs` for the identical reason.
//!
//! Every integration-test file under `tests/` compiles this module as its own crate and uses only a subset of
//! these macros; `#![allow(unused_macros)]` keeps the rest from being a hard error under `-D warnings`.
#![allow(unused_macros)]

/// Every one of the `n_inputs × n_inputs` pairs is visited, none silently skipped — a pair touching a row a
/// fixture's own `expected_row_count_divergence` names (`BAAI/bge-m3`'s own `whitespace` fixture tokenizes to a
/// different real length on each side, the published `tokenizer.json` candding replays against the reference's
/// own `AutoTokenizer`) does not fall out of this loop with nothing checked, because an excluded pair is not a
/// checked pair: it would read as a passing suite while quietly never having compared anything at all for it.
///
/// The first version of this macro tried asserting a *direction* instead — that a divergent pair's score must
/// disagree with the reference by more than `tol.score_max_abs`, the mirror image of the normal case. Measured
/// against two real pairs sharing the same divergent document (`whitespace`, index 4): query `multilingual`
/// against it disagreed by 2.5386e-3, comfortably past a 1e-3 ceiling, but query `short` against the identical
/// document disagreed by only 3.8549e-4, comfortably *under* it — a real, measured counterexample, not a
/// hypothetical one. A row-count mismatch does not translate into a predictable score-level one in either
/// direction: MaxSim's own `max` can land on the same winning row on both sides regardless of how many other rows
/// either side carries, so asserting "must disagree" is exactly the same mistake as asserting "must agree," just
/// with the sign flipped.
///
/// What is real and falsifiable for a divergent pair is not a claim about the *score*, but the *row count* the
/// divergence is itself defined by — the same fact `raw`/`query`/`passage_matches_reference` already require, and
/// this loop's own `embed`/`embed_query` calls reach it independently rather than assuming those other tests ran
/// first. So a divergent pair asserts that row count, exactly the recorded value, and does not assert anything
/// about the resulting score in either direction; a pair with no divergence asserts the score agrees within
/// `tol.score_max_abs`, as always. If the underlying tokenizers ever converge, the row-count assertion below goes
/// stale and fails, by name, well before any score-level claim could paper over it either way.
macro_rules! check_scores {
  ($model:expr, $reference:expr, $tol:expr) => {{
    let reference = $reference;
    let texts = support::load_inputs()
      .into_iter()
      .map(|item| item.text)
      .collect::<Vec<_>>();
    let queries = $model.embed_query(&texts, None).unwrap();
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

/// Six tests for one multi-vector registry model at its default dtype — the multi-vector counterpart of
/// `golden_sparse!`. `raw` and `passage` are both checked against plain `embed`, mirroring `golden_sparse!`'s own
/// reasoning: neither carries a template at this level; `query` is checked against `embed_query`.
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
          &model().embed_query(&texts(), None).unwrap(),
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
