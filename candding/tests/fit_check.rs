//! A budget below a small model's weights refuses its build before any of them loads. The budget comes from the
//! test hook's variable, set in a child process so that it stays out of this one.

mod support;

use std::env;
use std::process::Command;

use candding::CanddingError;
use candding::Device;
use candding::ImageEmbedding;
use candding::MultiVectorImageEmbedding;
use candding::MultiVectorTextEmbedding;
use candding::SparseTextEmbedding;
use candding::TextCrossEncoder;
use candding::TextEmbedding;

const CHILD: &str = "CANDDING_FIT_CHECK_CHILD";
const BUDGET: u64 = 1_000_000;

#[test]
#[cfg_attr(not(feature = "model-tests"), ignore)]
fn a_budget_below_the_weights_refuses_every_builder_before_they_load() {
  let output = Command::new(env::current_exe().unwrap())
    .args([
      "child_builds_under_the_budget",
      "--exact",
      "--ignored",
      "--nocapture",
    ])
    .env(CHILD, "1")
    .env("CANDDING_TEST_MEMORY_BUDGET", BUDGET.to_string())
    .output()
    .unwrap();
  let stdout = String::from_utf8_lossy(&output.stdout);
  let stderr = String::from_utf8_lossy(&output.stderr);
  assert!(output.status.success(), "{stdout}\n{stderr}");
  assert!(stdout.contains("1 passed"), "{stdout}");
}

/// A model missing from the cache is refused from its registry size instead, so nothing is downloaded either way.
#[test]
#[ignore = "run in a child process by a_budget_below_the_weights_refuses_every_builder_before_they_load"]
fn child_builds_under_the_budget() {
  if env::var_os(CHILD).is_none() {
    return;
  }
  let device = support::test_device();
  let held = allocated(&device);
  let refusals = [
    TextEmbedding::builder("BAAI/bge-small-en-v1.5")
      .device(device.clone())
      .build()
      .err(),
    SparseTextEmbedding::builder("prithivida/Splade_PP_en_v1")
      .device(device.clone())
      .build()
      .err(),
    MultiVectorTextEmbedding::builder("answerdotai/answerai-colbert-small-v1")
      .device(device.clone())
      .build()
      .err(),
    ImageEmbedding::builder("jinaai/jina-clip-v1")
      .device(device.clone())
      .build()
      .err(),
    MultiVectorImageEmbedding::builder("vidore/colpali-v1.3")
      .device(device.clone())
      .build()
      .err(),
    TextCrossEncoder::builder("cross-encoder/ms-marco-MiniLM-L6-v2")
      .device(device.clone())
      .build()
      .err(),
  ];
  for refusal in refusals {
    match refusal {
      Some(CanddingError::InsufficientMemory {
        needed_bytes,
        available_bytes,
        ..
      }) => {
        assert_eq!(available_bytes, BUDGET);
        assert!(needed_bytes > BUDGET, "{needed_bytes}");
      }
      other => panic!("{other:?}"),
    }
  }
  assert_eq!(
    allocated(&device),
    held,
    "a refused build left buffers on the device"
  );
}

/// What Metal holds for this process; the CPU has no such figure and reads zero.
fn allocated(device: &Device) -> usize {
  #[cfg(feature = "metal")]
  if let Ok(metal) = device.as_metal_device() {
    return metal.metal_device().current_allocated_size();
  }
  let _ = device;
  0
}
