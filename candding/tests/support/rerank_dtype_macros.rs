//! Uses `check_rerank_scores!` from `rerank_macros.rs`, which `mod.rs` declares first.
#![allow(unused_macros)]

/// `$accel_only` modules run on the accelerator only and fail loudly without `CANDDING_TEST_DEVICE=auto`.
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
