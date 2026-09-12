use super::*;

/// `"model_type": "nomic_bert"` reaches this family with no discriminator needed, unlike jina's shared `bert` key.
/// All three checkpoints carry the same shape, so one loop covers the fields common to every entry.
#[test]
fn every_nomic_bert_entry_holds_the_nomic_bert_family_and_the_common_fields() {
  let nomic: Vec<_> = all()
    .into_iter()
    .filter(|d| d.family == Family::NomicBert)
    .collect();
  assert_eq!(
    nomic.len(),
    3,
    "v1, v1.5 and the Snowflake arctic-embed-m-long checkpoint"
  );
  for d in &nomic {
    assert_eq!(d.dim, 768, "{}", d.id);
    assert_eq!(d.default_max_length, 8192, "{}", d.id);
    assert_eq!(d.default_dtype, DType::F32, "{}", d.id);
    assert_eq!(d.license, "Apache-2.0", "{}", d.id);
    assert_eq!(d.backends.cuda, Support::Untested, "{}", d.id);
    assert!(!d.gated, "{}", d.id);
    assert!(d.dense_dirs.is_empty(), "{}", d.id);
    assert_eq!(d.size_gb, 0.55, "{}", d.id);
    assert_eq!(
      weights_format(&d.id),
      WeightsFormat::Safetensors,
      "{}",
      d.id
    );
  }
}

/// `v1` and `v1.5` share the same two card prefixes; Snowflake's own card carries neither and its query prompt
/// comes from `config_sentence_transformers.json` instead, asserted separately below.
#[test]
fn v1_and_v1_5_are_mean_pooled_with_the_nomic_card_prefixes() {
  for id in [
    "nomic-ai/nomic-embed-text-v1",
    "nomic-ai/nomic-embed-text-v1.5",
  ] {
    let d = lookup(id).unwrap();
    assert_eq!(d.pooling, Pooling::Mean, "{id}");
    assert_eq!(
      d.query_template.as_deref(),
      Some("search_query: {text}"),
      "{id}"
    );
    assert_eq!(
      d.passage_template.as_deref(),
      Some("search_document: {text}"),
      "{id}"
    );
  }
}

#[test]
fn snowflake_is_cls_pooled_with_a_query_only_prompt() {
  let d = lookup("Snowflake/snowflake-arctic-embed-m-long").unwrap();
  assert_eq!(d.pooling, Pooling::Cls);
  assert_eq!(
    d.query_template.as_deref(),
    Some("Represent this sentence for searching relevant passages: {text}")
  );
  assert!(d.passage_template.is_none());
}

/// `v1.5`'s model card applies a LayerNorm with no affine parameters to the pooled vector before the Matryoshka
/// slice, a step this family's config cannot express on its own; an entry that left the flag false would return
/// vectors that never match the reference no matter how correct the rest of the load is.
#[test]
fn only_v1_5_has_mrl_and_layer_norm_after_pooling() {
  let d = lookup("nomic-ai/nomic-embed-text-v1.5").unwrap();
  assert!(d.mrl && d.layer_norm_after_pooling);
  for other in [
    "nomic-ai/nomic-embed-text-v1",
    "Snowflake/snowflake-arctic-embed-m-long",
  ] {
    let d = lookup(other).unwrap();
    assert!(!d.mrl && !d.layer_norm_after_pooling, "{other}");
  }
}

/// The flag lives on `ModelDescriptor` because the reference generator has to apply the same step; a leak into
/// any other catalog entry would layer-normalize a pooled vector that model's own pipeline never does, silently.
/// A leak onto `v1` or the Snowflake checkpoint also fails `only_v1_5_has_mrl_and_layer_norm_after_pooling` above;
/// this is the one that would catch a leak onto any of the other 29 catalog entries, which that test never looks
/// at.
#[test]
fn no_other_catalog_entry_has_layer_norm_after_pooling() {
  let leaked: Vec<_> = all()
    .into_iter()
    .filter(|d| d.id != "nomic-ai/nomic-embed-text-v1.5" && d.layer_norm_after_pooling)
    .map(|d| d.id)
    .collect();
  assert!(leaked.is_empty(), "{leaked:?}");
}
