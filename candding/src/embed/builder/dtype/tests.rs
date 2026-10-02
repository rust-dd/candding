use candle_core::Device;

use super::*;
use crate::registry::BackendSupport;
use crate::registry::DtypeBackendSupport;

#[test]
fn explicit_bf16_on_cpu_is_rejected() {
  let err = resolve_dtype("m", Some(DType::BF16), DType::F32, &Device::Cpu).unwrap_err();
  assert!(
    matches!(&err, CanddingError::UnsupportedOnDevice { model, backend: Backend::Cpu, dtype: DType::BF16 } if model == "m"),
    "{err:?}"
  );
  assert!(err.to_string().contains("bf16 matmul"), "{err}");
}

#[test]
fn default_bf16_on_cpu_falls_back_to_f32() {
  assert_eq!(
    resolve_dtype("m", None, DType::BF16, &Device::Cpu).unwrap(),
    DType::F32
  );
}

/// The processor cell every registered bf16 row carries: candle has no CPU BF16 matmul for any model.
const BF16_ROW: BackendSupport = BackendSupport {
  cpu: Support::Unsupported,
  metal: Support::Verified,
  cuda: Support::Untested,
};

/// Verified on every device: the shape a flatly `Unsupported` dtype takes once `dtype_backends` narrows it, not
/// merely CPU alone the way an accelerator-only miss narrows. The builder never hands this function a CPU BF16
/// request (`resolve_dtype` refuses it first), so the bf16 row's own processor refusal is checked by variant
/// only.
#[test]
fn a_dtype_the_catalog_marks_unsupported_is_rejected() {
  let unsupported_everywhere = BackendSupport {
    cpu: Support::Unsupported,
    metal: Support::Unsupported,
    cuda: Support::Unsupported,
  };
  let dtype_backends = DtypeBackendSupport {
    f32: BackendSupport {
      cpu: Support::Verified,
      metal: Support::Verified,
      cuda: Support::Untested,
    },
    f16: unsupported_everywhere,
    bf16: BF16_ROW,
  };
  let err = reject_unsupported_dtype("m", DType::F16, dtype_backends, &Device::Cpu).unwrap_err();
  assert!(
    matches!(&err, CanddingError::UnsupportedDtype { model, dtype: DType::F16 } if model == "m"),
    "{err}"
  );
  assert!(err.to_string().contains("f16"), "{err}");
  assert!(reject_unsupported_dtype("m", DType::F32, dtype_backends, &Device::Cpu).is_ok());
  assert!(matches!(
    reject_unsupported_dtype("m", DType::BF16, dtype_backends, &Device::Cpu),
    Err(CanddingError::UnsupportedOnDevice {
      backend: Backend::Cpu,
      dtype: DType::BF16,
      ..
    })
  ));
}

/// An accelerator-only f16 is refused on the CPU and allowed everywhere else, which the old flat `DtypeSupport`
/// could not express: the flat status said yes and only the device made it wrong. The refusal names the dtype as
/// accelerator-only and claims no NaN, since only two of the entries it serves return one.
#[test]
fn an_accelerator_only_dtype_is_refused_on_the_cpu_and_nowhere_else() {
  let accel_only_f16 = DtypeBackendSupport {
    f32: BackendSupport {
      cpu: Support::Verified,
      metal: Support::Verified,
      cuda: Support::Untested,
    },
    f16: BackendSupport {
      cpu: Support::Unsupported,
      metal: Support::Verified,
      cuda: Support::Untested,
    },
    bf16: BF16_ROW,
  };
  let err = reject_unsupported_dtype("jina", DType::F16, accel_only_f16, &Device::Cpu).unwrap_err();
  assert!(
    matches!(&err, CanddingError::UnsupportedOnDevice { model, backend: Backend::Cpu, dtype: DType::F16 } if model == "jina"),
    "{err}"
  );
  assert!(err.to_string().contains("accelerator-only"), "{err}");
  assert!(!err.to_string().contains("NaN"), "{err}");
  assert!(
    reject_unsupported_dtype("jina", DType::F32, accel_only_f16, &Device::Cpu).is_ok(),
    "only f16 is refused"
  );

  let verified_everywhere = DtypeBackendSupport {
    f32: BackendSupport {
      cpu: Support::Verified,
      metal: Support::Verified,
      cuda: Support::Untested,
    },
    f16: BackendSupport {
      cpu: Support::Verified,
      metal: Support::Verified,
      cuda: Support::Untested,
    },
    bf16: BF16_ROW,
  };
  assert!(
    reject_unsupported_dtype("jina-es", DType::F16, verified_everywhere, &Device::Cpu).is_ok(),
    "a checkpoint with no accelerator-only dtype computes f16 on the cpu"
  );
}

/// The same refusal, exercised through the real registry rather than a hand-built row: the worked example this
/// milestone's own brief asks for. `jinaai/jina-embeddings-v2-base-de`'s own entry states its f16 accelerator-only
/// through `accel_only_dtypes` alone; `DtypeBackendSupport::derive` turns that into `cpu: Unsupported, metal:
/// Verified, cuda: Untested` directly. `row.metal == Verified` is what `reject_unsupported_dtype` reads for any device that
/// is not the CPU, so this same row is also the proof that a Metal or CUDA caller is never refused, without
/// constructing an actual accelerator `Device` to call the function with one — the plain-CPU refusal below is
/// checked directly, the non-CPU allowance is checked through the row it reads.
#[test]
fn the_real_jina_base_de_entry_states_cpu_refused_metal_verified_cuda_untested() {
  let descriptor =
    crate::registry::dense::lookup("jinaai/jina-embeddings-v2-base-de").expect("registered");
  let row = descriptor.dtype_backends.row(DType::F16);
  assert_eq!(
    row,
    BackendSupport {
      cpu: Support::Unsupported,
      metal: Support::Verified,
      cuda: Support::Untested,
    },
    "the per-device row states the accelerator-only fact directly, no accel_only_dtypes lookup needed to read it"
  );
  let err = reject_unsupported_dtype(
    "jinaai/jina-embeddings-v2-base-de",
    DType::F16,
    descriptor.dtype_backends,
    &Device::Cpu,
  )
  .unwrap_err();
  assert!(matches!(
    err,
    CanddingError::UnsupportedOnDevice {
      backend: Backend::Cpu,
      dtype: DType::F16,
      ..
    }
  ));
  assert!(err.to_string().contains("accelerator-only"), "{err}");
}

/// `Qwen/Qwen3-Embedding-0.6B` and `-4B` refuse F16 on the CPU through their registered rows, in the same neutral
/// wording: their vectors drift below the F16 column there rather than turning into NaN.
#[test]
fn the_qwen3_0_6b_and_4b_entries_refuse_cpu_f16_as_accelerator_only() {
  for id in ["Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-Embedding-4B"] {
    let descriptor = crate::registry::dense::lookup(id).expect("registered");
    let err = reject_unsupported_dtype(id, DType::F16, descriptor.dtype_backends, &Device::Cpu)
      .unwrap_err();
    assert!(
      matches!(
        err,
        CanddingError::UnsupportedOnDevice {
          backend: Backend::Cpu,
          dtype: DType::F16,
          ..
        }
      ),
      "{id}: {err}"
    );
    let message = err.to_string();
    assert!(message.contains("accelerator-only"), "{message}");
    assert!(!message.contains("NaN"), "{message}");
  }
}

#[test]
fn other_dtypes_resolve_as_given() {
  assert_eq!(
    resolve_dtype("m", Some(DType::F16), DType::F32, &Device::Cpu).unwrap(),
    DType::F16
  );
  assert_eq!(
    resolve_dtype("m", None, DType::F32, &Device::Cpu).unwrap(),
    DType::F32
  );
}
