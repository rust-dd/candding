//! The `golden_dense!` test-module generator: one module per registry model at its default dtype.
//!
//! Every integration-test file under `tests/` compiles this module as its own crate and uses only a subset of these macros; `#![allow(unused_macros)]` keeps the rest from being a hard error under `-D warnings`.

#![allow(unused_macros)]

/// Eleven golden tests for one registry model at its default dtype; the model is loaded once per module.
macro_rules! golden_dense {
  ($module:ident, $id:literal) => {
    mod $module {
      use super::*;

      const ID: &str = $id;
      /// Lives for the whole test **process**, not for this module's own tests: the mechanism the justfile's
      /// own `SPARSE_MODULES` comment calls "a symptom fix, not a cause fix" for peak residency growing with
      /// every module a file runs. Measured rather than left an accident: dropping this cache (building fresh
      /// and dropping per test) would bound peak residency to one model's own weights at a time instead of the
      /// sum of every model loaded so far, at a real wall-clock cost — ten extra loads of
      /// `BAAI/bge-small-en-v1.5` (0.47 GB) cost 482.6ms total (48.3ms average) and ten of
      /// `BAAI/bge-large-en-v1.5` (1.34 GB) cost 1.992s total (199.2ms average), both measured 2026-09-18 on this
      /// machine by building and dropping the model in a loop outside any test macro; `SparseHead::MiniCoil`'s
      /// own build, which also parses a 19124-word JSON vocabulary and a 156 MB `.npy` matrix rather than only
      /// mmapping a `safetensors` file, cost far more per load — 7.53s total across four extra loads (1.88s
      /// average) — so the price is not uniform across heads. Decision: **keep the cache and the split**, one
      /// module per process. The measured cost is real but small against a single module's own runtime, and it
      /// would be paid on every run forever, growing with the catalog; the split is unclean but already working
      /// and tested, and the alternative touches every one of these four macro files (this one,
      /// `dtype_macros.rs`, `sparse_macros.rs`, `sparse_dtype_macros.rs`), `splade_code_batch_tolerance`'s own
      /// deliberate cache-sharing with `splade_code`, both CI workflows and every `justfile` recipe that assumes
      /// one module per process — undertaking all of that was not justified by this measurement, which found
      /// the cost small rather than found the split unnecessary. Reversible if a future module's own weight or
      /// the catalog's own growth ever makes the split itself the more expensive side of this trade.
      static MODEL: std::sync::OnceLock<TextEmbedding> = std::sync::OnceLock::new();

      fn model() -> &'static TextEmbedding {
        MODEL.get_or_init(|| {
          TextEmbedding::builder(ID)
            .device(support::test_device())
            .build()
            .expect("model loads")
        })
      }

      /// Follows the dtype the builder resolved (a BF16 default becomes F32 on CPU) and the reference's dtype.
      fn tolerance(reference: &support::Reference) -> Tolerance {
        support::tolerance_for_dtype(
          &support::test_device(),
          model().dtype(),
          &reference.meta.dtype,
        )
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
          support::assert_close(&format!("{ID} {label}[{i}]"), a, e, tol);
        }
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn raw_matches_reference() {
        let model = model();
        let reference = support::load_reference(ID);
        assert_eq!(
          model.weights_dtype(),
          model.dtype(),
          "{ID}: the loaded weights' own dtype"
        );
        assert_eq!(model.dim(), reference.meta.dim);
        if let Some(flag) = reference.meta.layer_norm_after_pooling {
          assert_eq!(
            flag,
            model.descriptor().layer_norm_after_pooling,
            "{ID}: meta.json's layer_norm_after_pooling is {flag} but the descriptor's is {}",
            model.descriptor().layer_norm_after_pooling
          );
        }
        check_rows(
          "raw",
          &model.embed(&texts(), None).unwrap(),
          &reference.raw,
          &tolerance(&reference),
        );
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn query_matches_reference() {
        let reference = support::load_reference(ID);
        check_rows(
          "query",
          &model().query_embed(&texts(), None).unwrap(),
          &reference.query,
          &tolerance(&reference),
        );
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn passage_matches_reference() {
        let reference = support::load_reference(ID);
        check_rows(
          "passage",
          &model().passage_embed(&texts(), None).unwrap(),
          &reference.passage,
          &tolerance(&reference),
        );
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn single_matches_batch() {
        let model = model();
        let texts = texts();
        let batched = model.embed(&texts, Some(4)).unwrap();
        let tol = tolerance(&support::load_reference(ID));
        for (i, text) in texts.iter().enumerate() {
          let alone = model.embed(&[text], None).unwrap();
          let diff = support::max_abs_diff(&alone[0], &batched[i]);
          assert!(
            diff <= tol.single_vs_batch,
            "{ID} input {i}: single vs batch max_abs {diff:.2e}"
          );
        }
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn unit_norm_when_normalized() {
        let model = model();
        if !model.descriptor().normalize {
          return;
        }
        let tol = tolerance(&support::load_reference(ID));
        for (i, row) in model.embed(&texts(), None).unwrap().iter().enumerate() {
          let n = support::norm(row);
          assert!((n - 1.0).abs() <= tol.norm, "{ID} input {i}: norm {n}");
        }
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

      /// Models whose limit is below the long fixture truncate to it; the others count it exactly as the reference tokenizer did.
      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn long_and_empty_inputs_count_like_the_reference() {
        let model = model();
        let reference = support::load_reference(ID);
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

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn matryoshka_is_rejected_without_support() {
        let model = model();
        if model.descriptor().mrl {
          return;
        }
        assert!(matches!(
          model.embed_dim(&["x"], 64, None).unwrap_err(),
          CanddingError::MrlUnsupported(_)
        ));
      }

      /// A truncated vector is the re-normalized prefix of the full one; both come from the same F32 pooled tensor.
      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn matryoshka_prefix_is_renormalized() {
        let model = model();
        if !model.descriptor().mrl {
          return;
        }
        let texts = texts();
        let full = model.embed(&texts[..2], None).unwrap();
        let cut = model.embed_dim(&texts[..2], 64, None).unwrap();
        for (f, c) in full.iter().zip(&cut) {
          assert_eq!(c.len(), 64);
          let expected = support::normalized(&f[..64]);
          let diff = support::max_abs_diff(c, &expected);
          assert!(diff <= 1e-5, "{ID}: matryoshka prefix max_abs {diff:.2e}");
        }
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn sts_smoke() {
        let model = model();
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
          "{ID}: sts spearman {rho:.4} below {floor:.4} (reference {:.4})",
          reference.meta.sts_spearman
        );
      }

      #[test]
      #[cfg_attr(not(feature = "model-tests"), ignore)]
      fn snapshot_head_on_cpu() {
        if !support::test_device().is_cpu() {
          return;
        }
        let rows = model().embed(&texts()[..1], None).unwrap();
        support::assert_snapshot_close(&format!("{}_raw_head", stringify!($module)), &rows[0][..8]);
      }
    }
  };
}
