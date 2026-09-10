//! Test-module generators for the golden suites; each expands to one module per model and dtype.
//!
//! Each integration test file under `tests/` compiles this module as its own crate, and not every
//! file invokes every macro; `#![allow(unused_macros)]` keeps the ones it skips from being a hard
//! error under `-D warnings`.

#![allow(unused_macros)]

/// Eleven golden tests for one registry model at its default dtype; the model is loaded once per module.
macro_rules! golden_dense {
  ($module:ident, $id:literal) => {
    mod $module {
      use super::*;

      const ID: &str = $id;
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
        assert_eq!(model.dim(), reference.meta.dim);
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

/// Six golden tests for one model at an explicit dtype. `$accel_only` models never fit a CPU run and fail loudly
/// without `CANDDING_TEST_DEVICE=auto`; a dtype the device cannot run makes every test assert the builder's refusal.
macro_rules! golden_dense_dtype_impl {
  ($module:ident, $id:literal, $dtype:expr, $accel_only:expr, #[$gate:meta]) => {
    mod $module {
      use super::*;

      const ID: &str = $id;
      const DTYPE: DType = $dtype;
      const ACCEL_ONLY: bool = $accel_only;
      static MODEL: std::sync::OnceLock<TextEmbedding> = std::sync::OnceLock::new();

      fn model() -> Option<&'static TextEmbedding> {
        let device = support::test_device();
        if ACCEL_ONLY {
          assert!(
            !device.is_cpu(),
            "{ID} in {DTYPE:?} needs an accelerator: run with CANDDING_TEST_DEVICE=auto"
          );
        }
        if !support::dtype_runs_on(&device, DTYPE) {
          let err = TextEmbedding::builder(ID)
            .device(device)
            .dtype(DTYPE)
            .build()
            .err()
            .expect("an unsupported dtype is refused before loading");
          assert!(
            matches!(err, CanddingError::UnsupportedOnDevice { .. }),
            "{err}"
          );
          return None;
        }
        Some(MODEL.get_or_init(|| {
          TextEmbedding::builder(ID)
            .device(device)
            .dtype(DTYPE)
            .build()
            .expect("model loads")
        }))
      }

      fn tolerance(reference: &support::Reference) -> Tolerance {
        support::tolerance_for_dtype(&support::test_device(), DTYPE, &reference.meta.dtype)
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
          support::assert_close(&format!("{ID} {DTYPE:?} {label}[{i}]"), a, e, tol);
        }
      }

      #[test]
      #[$gate]
      fn raw_matches_reference() {
        let Some(model) = model() else { return };
        assert_eq!(model.dtype(), DTYPE);
        let reference = support::load_reference(ID);
        check_rows(
          "raw",
          &model.embed(&texts(), None).unwrap(),
          &reference.raw,
          &tolerance(&reference),
        );
      }

      #[test]
      #[$gate]
      fn query_matches_reference() {
        let Some(model) = model() else { return };
        let reference = support::load_reference(ID);
        check_rows(
          "query",
          &model.query_embed(&texts(), None).unwrap(),
          &reference.query,
          &tolerance(&reference),
        );
      }

      #[test]
      #[$gate]
      fn passage_matches_reference() {
        let Some(model) = model() else { return };
        let reference = support::load_reference(ID);
        check_rows(
          "passage",
          &model.passage_embed(&texts(), None).unwrap(),
          &reference.passage,
          &tolerance(&reference),
        );
      }

      #[test]
      #[$gate]
      fn single_matches_batch() {
        let Some(model) = model() else { return };
        let texts = texts();
        let batched = model.embed(&texts, Some(4)).unwrap();
        let tol = tolerance(&support::load_reference(ID));
        for (i, text) in texts.iter().enumerate() {
          let alone = model.embed(&[text], None).unwrap();
          let diff = support::max_abs_diff(&alone[0], &batched[i]);
          assert!(
            diff <= tol.single_vs_batch,
            "{ID} {DTYPE:?} input {i}: single vs batch max_abs {diff:.2e}"
          );
        }
      }

      #[test]
      #[$gate]
      fn unit_norm_when_normalized() {
        let Some(model) = model() else { return };
        if !model.descriptor().normalize {
          return;
        }
        let tol = tolerance(&support::load_reference(ID));
        for (i, row) in model.embed(&texts(), None).unwrap().iter().enumerate() {
          let n = support::norm(row);
          assert!(
            (n - 1.0).abs() <= tol.norm,
            "{ID} {DTYPE:?} input {i}: norm {n}"
          );
        }
      }

      #[test]
      #[$gate]
      fn sts_smoke() {
        let Some(model) = model() else { return };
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
          "{ID} {DTYPE:?}: sts spearman {rho:.4} below {floor:.4}"
        );
      }
    }
  };
}

macro_rules! golden_dense_dtype {
  ($module:ident, $id:literal, $dtype:expr) => {
    golden_dense_dtype_impl!($module, $id, $dtype, false, #[cfg_attr(not(feature = "model-tests"), ignore)]);
  };
}

macro_rules! golden_dense_dtype_accel {
  ($module:ident, $id:literal, $dtype:expr) => {
    golden_dense_dtype_impl!(
      $module,
      $id,
      $dtype,
      true,
      #[cfg_attr(not(all(feature = "model-tests", any(feature = "metal", feature = "cuda"))), ignore)]
    );
  };
}
