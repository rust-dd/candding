mod support;

use candding::CanddingError;
use candding::TextEmbedding;
use candding::device;
use candding::registry;

const PARITY_MAX_SIZE_GB: f32 = 4.0;

/// Every model whose F32 weights fit twice in memory is embedded on CPU and on the accelerator; larger models
/// get their Metal status from the golden suite run with `CANDDING_TEST_DEVICE=auto`. A gated entry is part of the
/// set for anyone who has accepted its license and is skipped with a note for anyone who has not.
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
  for descriptor in registry::dense::all()
    .into_iter()
    .filter(|d| d.size_gb <= PARITY_MAX_SIZE_GB)
  {
    let id = descriptor.id.as_str();
    let cpu = match TextEmbedding::builder(id).device(device::cpu()).build() {
      Ok(model) => model,
      Err(CanddingError::GatedModel { .. }) if descriptor.gated => {
        eprintln!("skipping {id}: gated, and this machine has no accepted license");
        continue;
      }
      Err(err) => panic!("{id}: {err}"),
    }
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
