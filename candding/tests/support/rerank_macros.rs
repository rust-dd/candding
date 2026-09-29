//! `check_rerank_scores!`, `golden_rerank!` and its accelerator-only sibling `golden_rerank_accel!`, the rerank
//! counterpart of `multi_vector_macros.rs`; the dtype modules' macros are in `rerank_dtype_macros.rs`, as each
//! other catalog keeps its dtype macros in a file of its own.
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
    golden_rerank_impl!(
      $module,
      $id,
      false,
      #[cfg_attr(not(feature = "model-tests"), ignore)]
    );
  };
}

/// `golden_rerank!` for an entry whose default dtype cannot load on the processor: `Qwen/Qwen3-Reranker-8B`'s BF16
/// default turns into F32 there, 32.75 GB of weights its registry entry leaves untested. Its five tests run only in
/// a build with an accelerator feature, as `golden_dense_dtype_accel!` does for its dense sibling, and fail loudly
/// on the processor rather than start that load.
macro_rules! golden_rerank_accel {
  ($module:ident, $id:literal) => {
    golden_rerank_impl!(
      $module,
      $id,
      true,
      #[cfg_attr(not(all(feature = "model-tests", any(feature = "metal", feature = "cuda"))), ignore)]
    );
  };
}

/// The five tests `golden_rerank!` and `golden_rerank_accel!` expand to, each gated by `$gate`; an `$accel_only`
/// module fails loudly on the processor before it loads anything.
macro_rules! golden_rerank_impl {
  ($module:ident, $id:literal, $accel_only:expr, #[$gate:meta]) => {
    mod $module {
      use super::*;

      const ID: &str = $id;
      const ACCEL_ONLY: bool = $accel_only;
      static MODEL: std::sync::OnceLock<TextCrossEncoder> = std::sync::OnceLock::new();

      pub(crate) fn model() -> &'static TextCrossEncoder {
        let device = support::test_device();
        if ACCEL_ONLY {
          assert!(
            !device.is_cpu(),
            "{ID} at its default dtype needs an accelerator: run with CANDDING_TEST_DEVICE=auto"
          );
        }
        MODEL.get_or_init(|| {
          TextCrossEncoder::builder(ID)
            .device(device)
            .build()
            .expect("model loads")
        })
      }

      #[test]
      #[$gate]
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
      #[$gate]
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
      /// documents through `pair_token_count`, compared with `rerank_meta.json`'s `pair_tokens`. A windowed entry's
      /// counts are totals over its windows, so its window counts are compared with `window_tokens` instead of each
      /// count being held to the maximum length, which every window is (`counts::every_committed_rerank_fixture_
      /// counts_every_pair`).
      #[test]
      #[$gate]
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
          match &reference.meta.window_tokens {
            Some(window_tokens) => {
              let expected: Vec<usize> = window_tokens[i].iter().map(Vec::len).collect();
              let windows = model.pair_window_count(query, &texts).unwrap();
              assert_eq!(windows, expected, "{ID}: query {i} window counts");
            }
            None => assert!(
              counts.iter().all(|&count| count <= model.max_length()),
              "{ID}: query {i}"
            ),
          }
        }
      }

      /// The sample pair's ids are the reference's, id for id, through the checkpoint's own published tokenizer:
      /// two different texts, so the order of the slots shows too. A prompt entry's tokenizer also measures the
      /// model card's prefix and suffix lengths, and a windowed entry's cuts the recorded pair of several windows
      /// into the reference's windows, id for id.
      #[test]
      #[$gate]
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
        if let Some(pair) = &reference.meta.windowed_pair {
          let ids = support::pair_ids(
            model.descriptor(),
            model.max_length(),
            &texts[pair.query],
            &texts[pair.document],
          );
          assert_eq!(ids.windows.as_ref(), Some(&pair.windows), "{ID}: windows");
        }
      }

      /// `RerankScore: Ord` is what a caller reranking a list actually uses; this proves sorting a real row from
      /// this checkpoint behaves as a total order end to end, not only against the hand-built values
      /// `rerank::tests::sorting_descending_ranks_the_best_match_first` already covers.
      #[test]
      #[$gate]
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
