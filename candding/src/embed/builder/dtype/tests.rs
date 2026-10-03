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

const BF16_ROW: BackendSupport = BackendSupport {
  cpu: Support::Unsupported,
  metal: Support::Verified,
  cuda: Support::Untested,
};

/// The builder never hands this function a CPU BF16 request, so the bf16 processor refusal is checked by variant only.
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

/// The refusal claims no NaN, since only two of the entries it serves return one.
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

/// The registered row refuses F16 on the CPU, which the CPU refuses as accelerator-only, and on the T4's CUDA.
#[test]
fn the_real_jina_base_de_entry_states_cpu_refused_metal_verified_cuda_refused() {
  let descriptor =
    crate::registry::dense::lookup("jinaai/jina-embeddings-v2-base-de").expect("registered");
  let row = descriptor.dtype_backends.row(DType::F16);
  assert_eq!(
    row,
    BackendSupport {
      cpu: Support::Unsupported,
      metal: Support::Verified,
      cuda: Support::Unsupported,
    },
    "the per-device row states each device's fact directly"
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

/// Their vectors drift below the F16 column on the CPU rather than turning into NaN, hence the neutral wording.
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

fn row(cpu: Support, metal: Support, cuda: Support) -> BackendSupport {
  BackendSupport { cpu, metal, cuda }
}

#[test]
fn a_cell_refused_on_one_accelerator_alone_is_refused_there_and_nowhere_else() {
  let f32 = row(Support::Pending, Support::Unsupported, Support::Untested);
  assert!(refuse_on("m", DType::F32, f32, Backend::Cpu).is_ok());
  assert!(refuse_on("m", DType::F32, f32, Backend::Cuda).is_ok());
  match refuse_on("m", DType::F32, f32, Backend::Metal) {
    Err(err @ CanddingError::UnsupportedOnDevice { .. }) => {
      let message = err.to_string();
      assert!(message.contains("f32 for this checkpoint"), "{message}");
      assert!(message.contains("unsupported there"), "{message}");
      let CanddingError::UnsupportedOnDevice {
        model,
        backend,
        dtype,
      } = err
      else {
        unreachable!()
      };
      assert_eq!(
        (model.as_str(), backend, dtype),
        ("m", Backend::Metal, DType::F32)
      );
    }
    other => panic!("a Metal-only refusal must refuse Metal: {other:?}"),
  }
}

#[test]
fn each_backend_reads_its_own_cell() {
  let (v, u, t) = (Support::Verified, Support::Unsupported, Support::Untested);
  for backend in [Backend::Cpu, Backend::Metal, Backend::Cuda] {
    let refused = refuse_on("m", DType::BF16, row(u, u, u), backend);
    assert!(
      matches!(
        refused,
        Err(CanddingError::UnsupportedDtype {
          dtype: DType::BF16,
          ..
        })
      ),
      "{backend:?}: {refused:?}"
    );
  }
  for (refused_on, row) in [
    (Backend::Cpu, row(u, v, t)),
    (Backend::Metal, row(v, u, t)),
    (Backend::Cuda, row(v, t, u)),
  ] {
    for backend in [Backend::Cpu, Backend::Metal, Backend::Cuda] {
      let refused = refuse_on("m", DType::F16, row, backend);
      if backend == refused_on {
        assert!(
          matches!(refused, Err(CanddingError::UnsupportedOnDevice { backend: b, dtype: DType::F16, .. }) if b == backend),
          "{backend:?}: {refused:?}"
        );
      } else {
        assert!(
          refused.is_ok(),
          "{refused_on:?} alone refuses, not {backend:?}"
        );
      }
    }
  }
}

/// The CUDA F16 cells `cuda.yml` run 37127370028 measured failing, each refused on CUDA alone of the accelerators.
#[test]
fn the_cuda_f16_cells_the_t4_sweep_failed_are_refused_on_cuda() {
  let rows = [
    crate::registry::dense::lookup("jinaai/jina-embeddings-v2-base-de")
      .map(|d| (d.id, d.dtype_backends)),
    crate::registry::dense::lookup("jinaai/jina-embeddings-v2-base-zh")
      .map(|d| (d.id, d.dtype_backends)),
    crate::registry::rerank::lookup("Qwen/Qwen3-Reranker-0.6B").map(|d| (d.id, d.dtype_backends)),
  ];
  for (id, rows) in rows.into_iter().map(|row| row.expect("registered")) {
    for (backend, refused) in [
      (Backend::Cpu, true),
      (Backend::Metal, false),
      (Backend::Cuda, true),
    ] {
      let decision = refuse_on(&id, DType::F16, rows.row(DType::F16), backend);
      match (refused, decision) {
        (
          true,
          Err(CanddingError::UnsupportedOnDevice {
            backend: on,
            dtype: DType::F16,
            ..
          }),
        ) => {
          assert_eq!(on, backend, "{id}")
        }
        (false, Ok(())) => {}
        (_, decision) => panic!("{id} F16 on {backend:?}: {decision:?}"),
      }
    }
  }
}
