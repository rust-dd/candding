//! `golden_rerank!`/`golden_rerank_dtype!`, the rerank counterpart of `multi_vector_macros.rs`/
//! `multi_vector_dtype_macros.rs`. Both stay in one file: unlike the multi-vector shape (raw/query/passage rows
//! plus a full late-interaction score cross-check), a reranker's own golden suite has one comparison — the score
//! matrix — so there is no `check_scores!`-sized body to push either macro past the house 300-line cap.
//!
//! Every integration-test file under `tests/` compiles this module as its own crate and uses only a subset of
//! these macros; `#![allow(unused_macros)]` keeps the rest from being a hard error under `-D warnings`.
#![allow(unused_macros)]

/// Every one of the `n_inputs x n_inputs` pairs is scored and compared, none silently skipped — the house rule
/// this milestone's own brief names by name after an earlier milestone silently dropped 17 of 81 checked pairs.
/// `$model` is looked up once per row (`rerank` takes the whole document list per query in one call, matching
/// `docs/superpowers/specs/2026-09-08-candding-design.md`'s own `TextCrossEncoder::rerank(query, &docs,
/// batch_size)` shape), so this is `n_inputs` calls, not `n_inputs^2` — the same batching a real caller would use.
/// At F32 each row must also rank its documents in the reference's order (`support::assert_ranking`); half
/// precision quantizes scores to its own step, which ties or swaps close documents in any implementation. Each row's
/// scores print to stderr before they are compared, and a passing run then prints its own worst pair (both visible
/// under `--nocapture`), so the figures a tolerance doc cites, and the ranking counts derived from a whole matrix,
/// are read off a real run rather than a separate diagnostic.
macro_rules! check_rerank_scores {
  ($model:expr, $reference:expr, $tol:expr) => {{
    let reference = $reference;
    let tol = $tol;
    let texts = support::load_inputs()
      .into_iter()
      .map(|item| item.text)
      .collect::<Vec<_>>();
    let mut worst = (0.0_f32, 0, 0);
    for (i, query) in texts.iter().enumerate() {
      let row = $model.rerank(query, &texts, None).unwrap();
      assert_eq!(row.len(), texts.len(), "{ID} row {i}: document count");
      let values: Vec<f32> = row.iter().map(RerankScore::value).collect();
      eprintln!("{ID}: scores[{i}] {values:?}");
      for (j, &value) in values.iter().enumerate() {
        let diff = support::assert_score(
          &format!("{ID} scores[{i}][{j}]"),
          value,
          reference.scores[i][j],
          &tol,
        );
        if diff > worst.0 {
          worst = (diff, i, j);
        }
      }
      if $model.dtype() == DType::F32 {
        support::assert_ranking(&format!("{ID} row {i}"), &values, &reference.scores[i]);
      }
    }
    eprintln!(
      "{ID}: worst pair scores[{}][{}] diff {:e} (max {:e})",
      worst.1, worst.2, worst.0, tol.max_abs
    );
  }};
}

/// Five tests for one rerank registry model at its default dtype — the rerank counterpart of
/// `golden_multi_vector!`.
macro_rules! golden_rerank {
  ($module:ident, $id:literal) => {
    mod $module {
      use super::*;

      const ID: &str = $id;
      static MODEL: std::sync::OnceLock<TextCrossEncoder> = std::sync::OnceLock::new();

      pub(crate) fn model() -> &'static TextCrossEncoder {
        MODEL.get_or_init(|| {
          TextCrossEncoder::builder(ID)
            .device(support::test_device())
            .build()
            .expect("model loads")
        })
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn scores_match_the_reference_for_every_pair() {
        let model = model();
        let reference = support::load_rerank_reference(ID);
        assert_eq!(
          model.weights_dtype(),
          model.dtype(),
          "{ID}: the loaded weights' own dtype"
        );
        let tol = support::rerank_tolerance_for_dtype(
          &support::test_device(),
          model.dtype(),
          &reference.meta,
        );
        check_rerank_scores!(model, &reference, tol);
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn deterministic() {
        let model = model();
        let texts = support::load_inputs()
          .into_iter()
          .map(|item| item.text)
          .collect::<Vec<_>>();
        let a: Vec<f32> = model
          .rerank(&texts[0], &texts, None)
          .unwrap()
          .iter()
          .map(RerankScore::value)
          .collect();
        let b: Vec<f32> = model
          .rerank(&texts[0], &texts, None)
          .unwrap()
          .iter()
          .map(RerankScore::value)
          .collect();
        assert_eq!(a, b);
      }

      /// Every pair's token count is the reference's, as its score was computed: each query against all nine
      /// documents through `pair_token_count`, compared with `rerank_meta.json`'s `pair_tokens`.
      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn token_counts_match_the_reference_for_every_pair() {
        let model = model();
        let reference = support::load_rerank_reference(ID);
        assert_eq!(model.max_length(), reference.meta.max_length);
        let texts = support::load_inputs()
          .into_iter()
          .map(|item| item.text)
          .collect::<Vec<_>>();
        for (i, query) in texts.iter().enumerate() {
          let counts = model.pair_token_count(query, &texts).unwrap();
          assert_eq!(counts, reference.meta.pair_tokens[i], "{ID}: query {i}");
          assert!(
            counts.iter().all(|&count| count <= model.max_length()),
            "{ID}: query {i}"
          );
        }
      }

      /// The sample pair's ids are the reference's, id for id, through the checkpoint's own published tokenizer:
      /// two different texts, so the order of the slots shows too. A prompt entry's tokenizer also measures the
      /// model card's prefix and suffix lengths.
      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn one_pair_encodes_to_the_references_ids() {
        let model = model();
        let reference = support::load_rerank_reference(ID);
        let texts = support::load_inputs()
          .into_iter()
          .map(|item| item.text)
          .collect::<Vec<_>>();
        let sample = &reference.meta.sample_pair;
        let ids = support::pair_ids(
          model.descriptor(),
          model.max_length(),
          &texts[sample.query],
          &texts[sample.document],
        );
        assert_eq!(ids.ids, sample.ids, "{ID}");
        let layout = reference
          .meta
          .prompt
          .as_ref()
          .map(|prompt| (prompt.prefix_tokens, prompt.suffix_tokens));
        assert_eq!(ids.prompt_layout, layout, "{ID}");
      }

      /// `RerankScore: Ord` is what a caller reranking a list actually uses; this proves sorting a real row from
      /// this checkpoint behaves as a total order end to end, not only against the hand-built values
      /// `rerank::tests::sorting_descending_ranks_the_best_match_first` already covers.
      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn sorting_a_row_is_a_total_order() {
        let model = model();
        let texts = support::load_inputs()
          .into_iter()
          .map(|item| item.text)
          .collect::<Vec<_>>();
        let mut row = model.rerank(&texts[0], &texts, None).unwrap();
        row.sort();
        assert!(row.windows(2).all(|w| w[0] <= w[1]));
      }
    }
  };
}

/// One test for one rerank registry model at an explicit dtype — the rerank counterpart of
/// `golden_multi_vector_dtype!`. `$accel_only` modules run on the accelerator only, where the processor runs the same
/// dtype through the default-dtype module already; they fail loudly without `CANDDING_TEST_DEVICE=auto`.
macro_rules! golden_rerank_dtype_impl {
  ($module:ident, $id:literal, $dtype:expr, $accel_only:expr, #[$gate:meta]) => {
    mod $module {
      use super::*;

      const ID: &str = $id;
      const DTYPE: DType = $dtype;
      const ACCEL_ONLY: bool = $accel_only;
      static MODEL: std::sync::OnceLock<TextCrossEncoder> = std::sync::OnceLock::new();

      fn model() -> Option<&'static TextCrossEncoder> {
        let device = support::test_device();
        if ACCEL_ONLY {
          assert!(
            !device.is_cpu(),
            "{ID} in {DTYPE:?} needs an accelerator: run with CANDDING_TEST_DEVICE=auto"
          );
        }
        if !support::rerank_dtype_runs_on(ID, &device, DTYPE) {
          let err = TextCrossEncoder::builder(ID)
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
          TextCrossEncoder::builder(ID)
            .device(device)
            .dtype(DTYPE)
            .build()
            .expect("model loads")
        }))
      }

      #[test]
      #[$gate]
      fn scores_match_the_reference_for_every_pair() {
        let Some(model) = model() else { return };
        assert_eq!(model.dtype(), DTYPE);
        assert_eq!(
          model.weights_dtype(),
          DTYPE,
          "{ID}: the loaded weights' own dtype"
        );
        let reference = support::load_rerank_reference(ID);
        let tol =
          support::rerank_tolerance_for_dtype(&support::test_device(), DTYPE, &reference.meta);
        check_rerank_scores!(model, &reference, tol);
      }
    }
  };
}

macro_rules! golden_rerank_dtype {
  ($module:ident, $id:literal, $dtype:expr) => {
    golden_rerank_dtype_impl!($module, $id, $dtype, false, #[cfg_attr(not(feature = "model-tests"), ignore)]);
  };
}

macro_rules! golden_rerank_dtype_accel {
  ($module:ident, $id:literal, $dtype:expr) => {
    golden_rerank_dtype_impl!(
      $module,
      $id,
      $dtype,
      true,
      #[cfg_attr(not(all(feature = "model-tests", any(feature = "metal", feature = "cuda"))), ignore)]
    );
  };
}
