//! Every cached checkpoint's `config.json` still dispatches to the family its catalog row claims.
//! Reads the cache only and never downloads, so a partial cache skips.

use candding::hub::cache;
use candding::loader;
use candding::registry;

#[test]
#[cfg_attr(not(feature = "model-tests"), ignore)]
fn every_entry_resolves_to_the_family_its_row_claims() {
  let mut checked = 0;
  let mut skipped: Vec<String> = Vec::new();
  for descriptor in registry::dense::all() {
    let Some(dir) = cache::snapshot_dir(&cache::cache_dir(), &descriptor.id, "main") else {
      skipped.push(descriptor.id.clone());
      continue;
    };
    let config = dir.join("config.json");
    if !config.is_file() {
      continue;
    }
    let architecture =
      loader::read_architecture(&config).unwrap_or_else(|e| panic!("{}: {e}", descriptor.id));
    let family = registry::Family::from_model_type(&architecture).unwrap_or_else(|| {
      panic!(
        "{}: no family for architecture `{architecture}`",
        descriptor.id
      )
    });
    assert_eq!(
      family, descriptor.family,
      "{} resolves to {family:?} through its own config.json",
      descriptor.id
    );
    checked += 1;
  }
  assert!(
    checked >= 20,
    "only {checked} entries were cached to check; missing {skipped:?}"
  );
}
