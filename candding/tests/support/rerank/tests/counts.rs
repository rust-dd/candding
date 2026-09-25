//! Every committed rerank fixture's token counts and sample ids, checked in the default run: the golden token-count
//! and ids tests compare the model against these, so a fixture that cannot answer them fails here first.

use super::*;

/// `pair_tokens` holds one count per pair, the `empty` and `long` self-pairs agree with the fields that name them,
/// the sample pair is two different texts whose ids are as long as its count, and a prompt layout is present
/// exactly for a prompt entry.
#[test]
fn every_committed_rerank_fixture_counts_every_pair() {
  let names: Vec<String> = super::super::super::load_inputs()
    .into_iter()
    .map(|item| item.name)
    .collect();
  let (empty, long) = (
    names.iter().position(|n| n == "empty").unwrap(),
    names.iter().position(|n| n == "long").unwrap(),
  );
  for descriptor in candding::registry::rerank::all() {
    let path = fixture_dir(&descriptor.id).join("rerank_meta.json");
    let meta = parse_rerank_meta(
      &path.display().to_string(),
      &fs::read_to_string(&path).expect("rerank_meta.json"),
    );
    let id = &descriptor.id;
    assert_eq!(meta.pair_tokens.len(), meta.n_inputs, "{id}");
    for row in &meta.pair_tokens {
      assert_eq!(row.len(), meta.n_inputs, "{id}");
      assert!(row.iter().all(|&count| count <= meta.max_length), "{id}");
    }
    assert_eq!(meta.pair_tokens[empty][empty], meta.empty_tokens, "{id}");
    assert_eq!(meta.pair_tokens[long][long], meta.long_tokens, "{id}");
    let sample = &meta.sample_pair;
    assert_ne!(
      sample.query, sample.document,
      "{id}: a text paired with itself"
    );
    assert_eq!(
      sample.ids.len(),
      meta.pair_tokens[sample.query][sample.document],
      "{id}"
    );
    assert_eq!(
      meta.prompt.is_some(),
      descriptor.input.template().is_some(),
      "{id}"
    );
  }
}

/// A fixture without the per-pair counts or the sample pair fails to load and names itself.
#[test]
fn a_meta_without_pair_tokens_or_a_sample_pair_fails_naming_the_fixture() {
  let full: serde_json::Value = serde_json::from_str(&meta_json(Some(HALF))).unwrap();
  for field in ["pair_tokens", "sample_pair"] {
    let mut meta = full.clone();
    meta.as_object_mut().unwrap().remove(field).expect(field);
    let text = meta.to_string();
    let message = panic_message(|| parse_rerank_meta(FIXTURE, &text));
    assert!(message.contains(FIXTURE), "{message}");
    assert!(
      message.contains(&format!("missing field `{field}`")),
      "{message}"
    );
  }
}
