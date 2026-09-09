mod support;

use candding::TextEmbedding;
use candding::device;
use candding::registry;

/// Every Phase 0 model is embedded on CPU and on the compiled accelerator; vectors must agree.
#[test]
#[cfg_attr(
  not(all(feature = "model-tests", any(feature = "metal", feature = "cuda"))),
  ignore
)]
fn accelerator_matches_cpu() {
  let accelerator = device::auto().expect("accelerator");
  assert!(
    !accelerator.is_cpu(),
    "parity needs the metal or cuda feature"
  );
  let texts: Vec<String> = support::load_inputs()
    .into_iter()
    .map(|item| item.text)
    .collect();
  for descriptor in registry::by_phase(0) {
    let id = descriptor.id.as_str();
    let cpu = TextEmbedding::builder(id)
      .device(device::cpu())
      .build()
      .unwrap()
      .embed(&texts, None)
      .unwrap();
    let fast = TextEmbedding::builder(id)
      .device(accelerator.clone())
      .build()
      .unwrap()
      .embed(&texts, None)
      .unwrap();
    for (i, (a, b)) in cpu.iter().zip(&fast).enumerate() {
      let cos = support::cosine(a, b);
      assert!(
        cos >= 0.999,
        "{id} input {i}: cpu vs {} cosine {cos:.6}",
        device::describe(&accelerator)
      );
    }
  }
}
