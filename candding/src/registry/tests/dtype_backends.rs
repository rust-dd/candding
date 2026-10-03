use super::cuda::T4_RUN;
use super::*;

const UNIFORM: BackendSupport = BackendSupport {
  cpu: Support::Verified,
  metal: Support::Verified,
  cuda: Support::Untested,
};

/// candle has no CPU BF16 matmul, so no dense entry's bf16 processor cell reads anything but `Unsupported`.
const UNIFORM_BF16: BackendSupport = BackendSupport {
  cpu: Support::Unsupported,
  metal: Support::Verified,
  cuda: Support::Untested,
};

/// The uniform shape each dtype's row takes; BF16 stays untested on CUDA for the T4 run's entries too.
fn uniform(id: &str, dtype: &str) -> BackendSupport {
  match (dtype, T4_RUN.contains(&("dense", id))) {
    ("bf16", _) => UNIFORM_BF16,
    (_, true) => BackendSupport {
      cuda: Support::Verified,
      ..UNIFORM
    },
    (_, false) => UNIFORM,
  }
}

const EXCEPTIONS: &[&str] = &[
  "google/embeddinggemma-300m",
  "Qwen/Qwen3-Embedding-0.6B",
  "Qwen/Qwen3-Embedding-4B",
  "Qwen/Qwen3-Embedding-8B",
  "jinaai/jina-embeddings-v2-base-de",
  "jinaai/jina-embeddings-v2-base-zh",
];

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
      assert_eq!(
        row,
        uniform(&descriptor.id, name),
        "{} {name}",
        descriptor.id
      );
    }
    checked += 1;
  }
  assert_eq!(
    checked, 29,
    "29 of the 35 dense entries fall outside the six named exceptions"
  );
}

#[test]
fn qwen3_0_6b_and_4b_f16_is_verified_on_metal_and_refused_on_the_cpu() {
  for (id, cuda) in [
    ("Qwen/Qwen3-Embedding-0.6B", Support::Verified),
    ("Qwen/Qwen3-Embedding-4B", Support::Untested),
  ] {
    let d = lookup(id).unwrap_or_else(|| panic!("{id} registered"));
    assert_eq!(
      d.dtype_backends.f16,
      BackendSupport {
        cpu: Support::Unsupported,
        metal: Support::Verified,
        cuda,
      },
      "{id}"
    );
    assert_eq!(d.dtype_backends.f32, uniform(id, "f32"), "{id}");
    assert_eq!(d.dtype_backends.bf16, UNIFORM_BF16, "{id}");
  }
}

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

#[test]
fn exceptions_and_only_exceptions_diverge_from_uniform() {
  for descriptor in all() {
    let diverges = [
      ("f32", descriptor.dtype_backends.f32),
      ("f16", descriptor.dtype_backends.f16),
      ("bf16", descriptor.dtype_backends.bf16),
    ]
    .into_iter()
    .any(|(name, row)| row != uniform(&descriptor.id, name));
    assert_eq!(
      diverges,
      EXCEPTIONS.contains(&descriptor.id.as_str()),
      "{}",
      descriptor.id
    );
  }
}
