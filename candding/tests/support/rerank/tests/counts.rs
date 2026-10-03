use super::*;

/// Includes fixtures whose entry is not registered yet: a fixture lands before the golden run that registers it.
fn committed_fixtures() -> Vec<(String, candding::registry::rerank::RerankInput, RerankMeta)> {
  let mut fixtures = Vec::new();
  for file in fs::read_dir(super::descriptors::descriptors_dir()).expect("scripts/rerank") {
    let descriptor = super::descriptors::read_descriptor(&file.expect("a directory entry").path());
    let id = descriptor["id"].as_str().expect("a string id").to_string();
    let path = fixture_dir(&id).join("rerank_meta.json");
    let Ok(text) = fs::read_to_string(&path) else {
      continue;
    };
    let meta = parse_rerank_meta(&path.display().to_string(), &text);
    let input = serde_json::from_value(descriptor["input"].clone()).expect("a rerank input");
    fixtures.push((id, input, meta));
  }
  fixtures
}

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
  let fixtures = committed_fixtures();
  assert!(fixtures.len() >= candding::registry::rerank::all().len());
  for (id, input, meta) in &fixtures {
    assert_eq!(meta.pair_tokens.len(), meta.n_inputs, "{id}");
    for row in &meta.pair_tokens {
      assert_eq!(row.len(), meta.n_inputs, "{id}");
    }
    match (&meta.window_tokens, input.windows()) {
      (Some(windows), Some(_)) => assert_windows(id, meta, windows),
      (None, None) => {
        assert!(meta.windowed_pair.is_none(), "{id}");
        for row in &meta.pair_tokens {
          assert!(row.iter().all(|&count| count <= meta.max_length), "{id}");
        }
      }
      _ => panic!(
        "{id}: window_tokens recorded for a non-windowed input, or missing for a windowed one"
      ),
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
    assert_eq!(meta.prompt.is_some(), input.template().is_some(), "{id}");
  }
}

fn assert_windows(id: &str, meta: &RerankMeta, windows: &[Vec<Vec<usize>>]) {
  assert_eq!(windows.len(), meta.n_inputs, "{id}");
  for (i, row) in windows.iter().enumerate() {
    assert_eq!(row.len(), meta.n_inputs, "{id}");
    for (j, lengths) in row.iter().enumerate() {
      assert!(!lengths.is_empty(), "{id} [{i}][{j}]: no window");
      assert!(
        lengths.iter().all(|&length| length <= meta.max_length),
        "{id} [{i}][{j}]: {lengths:?}"
      );
      assert_eq!(
        lengths.iter().sum::<usize>(),
        meta.pair_tokens[i][j],
        "{id} [{i}][{j}]"
      );
    }
  }
  let pair = meta
    .windowed_pair
    .as_ref()
    .expect("a windowed fixture's windowed pair");
  let lengths: Vec<usize> = pair.windows.iter().map(Vec::len).collect();
  assert_eq!(lengths, windows[pair.query][pair.document], "{id}");
  assert!(
    pair.windows.len() > 1,
    "{id}: the recorded pair has one window"
  );
}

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
