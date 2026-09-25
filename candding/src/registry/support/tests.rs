use candle_core::DType;

use super::*;

const V: Support = Support::Verified;
const U: Support = Support::Unsupported;
const T: Support = Support::Untested;

fn row(cpu: Support, metal: Support, cuda: Support) -> BackendSupport {
  BackendSupport { cpu, metal, cuda }
}

/// CUDA is `Verified` at the model level here, unlike every real entry, so the row shows the accelerator-only
/// rule narrowing the processor and nothing else: both accelerators keep the flat status, and F32, which the list
/// does not name, is untouched.
#[test]
fn an_accelerator_only_dtype_is_unsupported_on_the_processor_and_keeps_its_flat_status_elsewhere() {
  let derived = DtypeBackendSupport::derive(row(V, V, V), DtypeSupport::verified(), &[DType::F16]);
  assert_eq!(derived.f16, row(U, V, V));
  assert_eq!(derived.f32, row(V, V, V));

  let pending = DtypeSupport {
    f16: Support::Pending,
    ..DtypeSupport::verified()
  };
  let derived = DtypeBackendSupport::derive(row(V, V, T), pending, &[DType::F16]);
  assert_eq!(
    derived.f16,
    row(U, Support::Pending, T),
    "metal carries the flat status, whatever it is"
  );
}

/// The first rule wins over the other two: a flat `Unsupported` reaches the device whose model-wide status is
/// `Untested` as well, rather than reading as untried there.
#[test]
fn a_flatly_unsupported_dtype_is_unsupported_on_every_device() {
  let dtypes = DtypeSupport {
    f16: U,
    ..DtypeSupport::verified()
  };
  let derived = DtypeBackendSupport::derive(row(V, V, T), dtypes, &[]);
  assert_eq!(derived.f16, row(U, U, U));
  assert_eq!(derived.f32, row(V, V, T));
}

/// `Qwen/Qwen3-Embedding-8B`'s shape: nothing ran on its processor at any dtype, so no dtype-specific status
/// comes from there, except BF16, which the processor refuses for every model regardless.
#[test]
fn a_device_untested_at_the_model_level_is_untested_for_every_dtype_it_can_run() {
  let derived = DtypeBackendSupport::derive(row(T, V, T), DtypeSupport::verified(), &[]);
  assert_eq!(derived.f32, row(T, V, T));
  assert_eq!(derived.f16, row(T, V, T));
  assert_eq!(derived.bf16, row(U, V, T));
}

/// `Qwen/Qwen3-Reranker-4B`'s shape: its processor's F32 run had not landed when it was registered, so the
/// processor reads `Pending` for the dtype it runs, while the dtypes it refuses stay refused and Metal keeps the
/// flat status its own runs set.
#[test]
fn a_device_pending_at_the_model_level_is_pending_for_every_dtype_it_does_not_refuse() {
  let pending = Support::Pending;
  let derived =
    DtypeBackendSupport::derive(row(pending, V, T), DtypeSupport::verified(), &[DType::F16]);
  assert_eq!(derived.f32, row(pending, V, T));
  assert_eq!(derived.f16, row(U, V, T));
  assert_eq!(derived.bf16, row(U, V, T));
}

/// candle has no CPU BF16 matmul, so a flat `Verified` BF16 on a model verified on the processor still reads
/// `Unsupported` there, and only there.
#[test]
fn bf16_is_unsupported_on_the_processor_even_when_the_flat_and_model_wide_statuses_are_verified() {
  let derived = DtypeBackendSupport::derive(row(V, V, V), DtypeSupport::verified(), &[]);
  assert_eq!(derived.bf16, row(U, V, V));
  assert_eq!(derived.f32, row(V, V, V));
  assert_eq!(derived.f16, row(V, V, V));
}

/// `Qdrant/bm25`'s shape: no device and no numeric format anywhere in the computation, BF16 included. A
/// derivation that folded every status other than `Verified` into `Untested` would still pass every other test
/// here and every dense registry test, and turn this entry into one that reads as merely unmeasured.
#[test]
fn not_applicable_survives_in_all_nine_cells() {
  let derived = DtypeBackendSupport::derive(
    BackendSupport::not_applicable(),
    DtypeSupport::not_applicable(),
    &[],
  );
  let everywhere = BackendSupport::not_applicable();
  assert_eq!(
    derived,
    DtypeBackendSupport {
      f32: everywhere,
      f16: everywhere,
      bf16: everywhere,
    }
  );
}
