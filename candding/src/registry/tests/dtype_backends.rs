//! Meaning-preservation for the dense registry's per-device dtype axis. `DtypeBackendSupport::derive` builds a
//! richer shape from the same two facts every entry already carried before this axis existed (`dtypes`,
//! `accel_only_dtypes`), rather than 35 new hand-written rows, and this file is what makes that derivation
//! accountable to all 35: it pins the exact shape every one of them carries today, reading only the registry's
//! own public `all()`/`lookup`, never the derivation's own code reading itself back.

use super::*;

/// The shape every dense entry but six carries on f32 and f16: `Verified` on the processor and on Metal,
/// `Untested` on CUDA. `Verified` here is exactly what the flat, pre-axis `DtypeSupport::verified()` already
/// claimed for the dtype as a whole; CUDA was never part of that claim at all; no workflow in this repository has
/// ever built the cuda feature, so nothing has ever been measured there for any dense entry, and the per-dtype
/// cell says so directly instead of inheriting a flat claim that was never about CUDA in the first place.
const UNIFORM: BackendSupport = BackendSupport {
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
};

/// The same shape for bf16, except the processor: candle has no CPU BF16 matmul and `resolve_dtype` refuses an
/// explicit BF16 there for every model, so no dense entry's bf16 processor cell reads anything but `Unsupported`.
const UNIFORM_BF16: BackendSupport = BackendSupport {
  cpu: Support::Unsupported,
  metal: Support::Verified,
  cuda: Support::Untested,
};

/// The uniform shape each dtype's row takes.
fn uniform(dtype: &str) -> BackendSupport {
  if dtype == "bf16" {
    UNIFORM_BF16
  } else {
    UNIFORM
  }
}

/// The six ids whose per-device row is not `uniform` for at least one dtype, checked explicitly below rather
/// than through the loop that covers the other 29.
const EXCEPTIONS: &[&str] = &[
  "google/embeddinggemma-300m",
  "Qwen/Qwen3-Embedding-0.6B",
  "Qwen/Qwen3-Embedding-4B",
  "Qwen/Qwen3-Embedding-8B",
  "jinaai/jina-embeddings-v2-base-de",
  "jinaai/jina-embeddings-v2-base-zh",
];

/// The one fact the rest of this file leans on: every dense entry's own model-wide Metal status is `Verified`, so
/// `dtype_backends`'s own `metal` cell can never be narrower than the old flat status was (the derivation only
/// narrows a device's cell to `Untested` when that device's own model-wide status already reads `Untested`) and
/// `row.metal == descriptor.dtype_backends` (any dtype) equals exactly what the pre-axis `DtypeSupport::status`
/// would have returned. Established by reading all nine family files' own `Entry` literals, not merely asserted:
/// this test is what keeps that reading true as the registry grows.
#[test]
fn every_dense_entry_is_verified_on_metal_at_the_model_level() {
  let entries = all();
  assert_eq!(entries.len(), 35, "the catalog's own stated dense count");
  for descriptor in &entries {
    assert_eq!(
      descriptor.backends.metal,
      Support::Verified,
      "{}",
      descriptor.id
    );
  }
}

/// Every dense entry outside `EXCEPTIONS` carries the `uniform` row on all three dtypes. Established by reading every one
/// of the nine family files' own `Entry` literals: `bert.rs`'s 14 (13 phase-0 plus `multilingual-e5-small`),
/// `xlm_roberta.rs`'s four, `mpnet.rs`'s one, `jina_bert.rs`'s four non-exception entries, `nomic_bert.rs`'s
/// three, `modernbert.rs`'s one and `gte_new.rs`'s two — 14+4+1+4+3+1+2 = 29, plus the six `EXCEPTIONS` below
/// account for all 35 — every one of which states `DtypeSupport::verified()` (or, for the three NomicBERT
/// entries, the `nomic()` constructor's own `Support::Verified` branch, which resolves to the same three-way
/// `Verified`) with an empty `accel_only_dtypes`, `cpu: Verified`, `metal: Verified` and `cuda: Untested`.
#[test]
fn every_entry_outside_the_six_exceptions_is_uniform() {
  let mut checked = 0;
  for descriptor in all() {
    if EXCEPTIONS.contains(&descriptor.id.as_str()) {
      continue;
    }
    for (name, row) in [
      ("f32", descriptor.dtype_backends.f32),
      ("f16", descriptor.dtype_backends.f16),
      ("bf16", descriptor.dtype_backends.bf16),
    ] {
      assert_eq!(row, uniform(name), "{} {name}", descriptor.id);
    }
    checked += 1;
  }
  assert_eq!(
    checked, 29,
    "29 of the 35 dense entries fall outside the six named exceptions"
  );
}

/// `Qwen/Qwen3-Embedding-0.6B` and `-4B` are verified in F16 on Metal and refused on the CPU: the 0.6B's CPU F16
/// measured cosine 0.9971 on its one-token fixture, under the F16 column's 0.998 floor, and the 4B takes the same
/// refusal without a CPU F16 run of its own. Before `accel_only_dtypes` named F16 for both, the flat `Verified`
/// earned on Metal read `verified` on the CPU too, a cell nothing had measured.
#[test]
fn qwen3_0_6b_and_4b_f16_is_verified_on_metal_and_refused_on_the_cpu() {
  for id in ["Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-Embedding-4B"] {
    let d = lookup(id).unwrap_or_else(|| panic!("{id} registered"));
    assert_eq!(
      d.dtype_backends.f16,
      BackendSupport {
        cpu: Support::Unsupported,
        metal: Support::Verified,
        cuda: Support::Untested,
      },
      "{id}"
    );
    assert_eq!(d.dtype_backends.f32, UNIFORM, "{id}");
    assert_eq!(d.dtype_backends.bf16, UNIFORM_BF16, "{id}");
  }
}

/// `google/embeddinggemma-300m`'s own f16 is flatly `Unsupported` (the residual stream overflows the format
/// regardless of which device computes the matmul), not accelerator-only: the old shape already refused it on
/// every device, and the per-device row must keep refusing it on every device rather than letting a device this
/// entry never distinguished from any other suddenly read as untried.
#[test]
fn embeddinggemma_f16_is_unsupported_on_every_device_not_narrowed_to_one() {
  let d = lookup("google/embeddinggemma-300m").expect("registered");
  assert_eq!(
    d.dtype_backends.f16,
    BackendSupport {
      cpu: Support::Unsupported,
      metal: Support::Unsupported,
      cuda: Support::Unsupported,
    }
  );
  assert_eq!(d.dtype_backends.f32, UNIFORM);
  assert_eq!(d.dtype_backends.bf16, UNIFORM_BF16);
}

/// `Qwen/Qwen3-Embedding-8B` is the one entry whose model-wide `cpu` status is itself `Untested` (its 32 GB
/// weights have never been run there at all), so f32 and f16 read `Untested` on the processor regardless of what
/// the flat status claimed — f32 was already flatly `Untested` (its weights never run on any device), and f16 was
/// flatly `Verified` on evidence that, per the entry's own doc, is Metal alone. bf16 reads `Unsupported` there, the
/// processor refusal every model gets. A conversion that let f16 or bf16 read `Verified` on the CPU here would
/// claim a run that never happened; one that left f32 `Verified` on Metal would claim a run this entry's own doc
/// says never happened either.
#[test]
fn qwen3_8b_is_untested_on_cpu_where_it_can_run_and_f32_is_untested_everywhere() {
  let d = lookup("Qwen/Qwen3-Embedding-8B").expect("registered");
  assert_eq!(
    d.dtype_backends.f32,
    BackendSupport {
      cpu: Support::Untested,
      metal: Support::Untested,
      cuda: Support::Untested,
    },
    "32 GB weights never run on any device"
  );
  assert_eq!(
    d.dtype_backends.f16,
    BackendSupport {
      cpu: Support::Untested,
      metal: Support::Verified,
      cuda: Support::Untested,
    }
  );
  assert_eq!(d.dtype_backends.bf16, UNIFORM_BF16);
}

/// The worked example: `jinaai/jina-embeddings-v2-base-de`'s and `-base-zh`'s own f16 was, before this axis
/// existed, stated two ways at once — `dtypes.f16: Verified` (flat, device-blind) and `accel_only_dtypes: &[F16]`
/// (a separate escape hatch, readable only by a caller that also checks `dtype_needs_accelerator`) — because
/// candle's CPU f16 matmul accumulates in f16 where the Metal path does not, and both checkpoints return NaN
/// under it while passing on Metal. `dtype_backends.f16` now states the same fact directly, as one row instead of
/// two separately-read fields: `Unsupported` on the CPU (measured, NaN), `Verified` on Metal (measured, correct)
/// and `Untested` on CUDA (never run, for this entry or any other). Their f32 and bf16 carry no split of their own
/// and stay `uniform`, the same as the 29 entries with no per-device story to tell at all.
#[test]
fn jina_base_de_and_base_zh_state_their_accelerator_only_f16_directly() {
  for id in [
    "jinaai/jina-embeddings-v2-base-de",
    "jinaai/jina-embeddings-v2-base-zh",
  ] {
    let d = lookup(id).unwrap_or_else(|| panic!("{id} registered"));
    assert_eq!(
      d.dtype_backends.f16,
      BackendSupport {
        cpu: Support::Unsupported,
        metal: Support::Verified,
        cuda: Support::Untested,
      },
      "{id}"
    );
    assert_eq!(d.dtype_backends.f32, UNIFORM, "{id}");
    assert_eq!(d.dtype_backends.bf16, UNIFORM_BF16, "{id}");
  }
}

/// The six exceptions above account for every dense entry whose own `accel_only_dtypes` is non-empty or whose
/// own `dtypes` is not `DtypeSupport::verified()` — the two facts a conversion could get wrong. A seventh entry
/// developing either fact without a matching test here is exactly the silent drift this file exists to catch;
/// this assertion is the tripwire for that: every id in `EXCEPTIONS` must actually diverge from `uniform`
/// somewhere, or it does not belong on the list, and every other id must not.
#[test]
fn exceptions_and_only_exceptions_diverge_from_uniform() {
  for descriptor in all() {
    let diverges = [
      ("f32", descriptor.dtype_backends.f32),
      ("f16", descriptor.dtype_backends.f16),
      ("bf16", descriptor.dtype_backends.bf16),
    ]
    .into_iter()
    .any(|(name, row)| row != uniform(name));
    assert_eq!(
      diverges,
      EXCEPTIONS.contains(&descriptor.id.as_str()),
      "{}",
      descriptor.id
    );
  }
}
