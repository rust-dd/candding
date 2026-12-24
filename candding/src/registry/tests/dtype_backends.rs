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

/// The uniform shape each dtype's row takes: F32 and F16 passed on the T4 too, and BF16 stays untested there.
fn uniform(dtype: &str) -> BackendSupport {
  match dtype {
    "bf16" => UNIFORM_BF16,
    _ => BackendSupport {
      cuda: Support::Verified,
      ..UNIFORM
    },
  }
}

const EXCEPTIONS: &[&str] = &[
  "jinaai/jina-embeddings-v3",
  "Qwen/Qwen3-Embedding-0.6B-GGUF",
  "jinaai/jina-clip-v1",
  "openai/clip-vit-base-patch32",
  "sentence-transformers/sentence-t5-base",
  "sentence-transformers/gtr-t5-base",
  "google/embeddinggemma-300m",
  "Qwen/Qwen3-Embedding-0.6B",
  "Qwen/Qwen3-Embedding-4B",
  "Qwen/Qwen3-Embedding-8B",
  "jinaai/jina-embeddings-v2-base-de",
  "jinaai/jina-embeddings-v2-base-zh",
];

#[test]
fn dense_models_from_the_first_three_phases_are_verified_on_metal() {
  let entries: Vec<_> = all().into_iter().filter(|d| d.phase <= 2).collect();
  assert_eq!(entries.len(), 35);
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
fn clip_models_report_their_measured_device_and_dtype_cells() {
  let measured = BackendSupport {
    cpu: Support::Verified,
    metal: Support::Verified,
    cuda: Support::Untested,
  };
  for (id, family, dim, pooling, length) in [
    (
      "openai/clip-vit-base-patch32",
      Family::Clip,
      512,
      Pooling::Eos,
      77,
    ),
    (
      "jinaai/jina-clip-v1",
      Family::JinaClip,
      768,
      Pooling::Mean,
      512,
    ),
  ] {
    let d = lookup(id).unwrap();
    assert_eq!((d.family, d.phase, d.dim), (family, 6, dim));
    assert_eq!((d.pooling, d.default_max_length), (pooling, length));
    assert_eq!(d.backends, measured);
    assert_eq!(d.dtype_backends.f32, measured);
    assert_eq!(d.dtype_backends.f16, measured);
    assert_eq!(
      d.dtype_backends.bf16,
      BackendSupport {
        cpu: Support::Unsupported,
        ..measured
      }
    );
  }
}

#[test]
fn t5_models_report_their_measured_device_and_dtype_cells() {
  for id in [
    "sentence-transformers/sentence-t5-base",
    "sentence-transformers/gtr-t5-base",
  ] {
    let d = lookup(id).unwrap();
    assert_eq!(d.backends, UNIFORM);
    assert_eq!(d.dtype_backends.f32, UNIFORM);
    assert_eq!(d.dtype_backends.f16, UNIFORM);
    assert_eq!(d.dtype_backends.bf16, UNIFORM_BF16);
  }
}

#[test]
fn every_entry_outside_the_named_exceptions_is_uniform() {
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
    "29 dense entries have the same measured device and dtype coverage"
  );
}

/// The sweep skipped the 4B's F32, 16 GB of weights on the 16 GB T4.
#[test]
fn qwen3_0_6b_and_4b_f16_is_verified_on_metal_and_refused_on_the_cpu() {
  for (id, f32) in [
    ("Qwen/Qwen3-Embedding-0.6B", uniform("f32")),
    ("Qwen/Qwen3-Embedding-4B", UNIFORM),
  ] {
    let d = lookup(id).unwrap_or_else(|| panic!("{id} registered"));
    assert_eq!(
      d.dtype_backends.f16,
      BackendSupport {
        cpu: Support::Unsupported,
        metal: Support::Verified,
        cuda: Support::Verified,
      },
      "{id}"
    );
    assert_eq!(d.dtype_backends.f32, f32, "{id}");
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
fn jina_base_de_and_base_zh_run_f16_on_metal_alone() {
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
        cuda: Support::Unsupported,
      },
      "{id}"
    );
    assert_eq!(d.dtype_backends.f32, uniform("f32"), "{id}");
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
    .any(|(name, row)| row != uniform(name));
    assert_eq!(
      diverges,
      EXCEPTIONS.contains(&descriptor.id.as_str()),
      "{}",
      descriptor.id
    );
  }
}
