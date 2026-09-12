use super::*;

/// The six `jinaai/jina-embeddings-v2-*` repositories all declare `"model_type": "bert"` and reach this family
/// only because `loader::read_architecture` resolves `"position_embedding_type": "alibi"` to the architecture key
/// `jina_bert`. An entry that said `Family::Bert` would load through the right code path once `load_encoder` had
/// the arm and still put the wrong family in the model table, in `models.json` and on the family page, with every
/// test green; this assertion is the only thing that catches that.
#[test]
fn every_jina_entry_holds_the_jina_bert_family_and_the_common_fields() {
  let jina: Vec<_> = all()
    .into_iter()
    .filter(|d| d.family == Family::JinaBert)
    .collect();
  assert_eq!(
    jina.len(),
    6,
    "all three block shapes are registered: four base, one QK-norm, one split-norm"
  );
  for d in &jina {
    assert!(d.id.starts_with("jinaai/jina-embeddings-v2-"), "{}", d.id);
    assert_eq!(d.pooling, Pooling::Mean, "{}", d.id);
    assert_eq!(
      d.default_max_length, 8192,
      "{}: the repository's own sentence_bert_config.json value",
      d.id
    );
    assert_eq!(d.default_dtype, DType::F32, "{}", d.id);
    assert_eq!(d.license, "Apache-2.0", "{}", d.id);
    assert_eq!(d.backends.cuda, Support::Untested, "{}", d.id);
    assert!(
      d.query_template.is_none() && d.passage_template.is_none(),
      "{}",
      d.id
    );
    assert!(
      d.default_instruction.is_none() && !d.mrl && !d.gated,
      "{}",
      d.id
    );
    assert!(d.dense_dirs.is_empty(), "{}", d.id);
    assert_eq!(
      weights_format(&d.id),
      WeightsFormat::Safetensors,
      "{}",
      d.id
    );
  }
}

/// `small-en` is the only one of the six that is not 768 wide: four layers, 512 hidden, eight heads, a 2048
/// intermediate, and the power-of-two ALiBi slope branch that the other five do not take. Its `model.safetensors`
/// is 65 388 544 bytes against `base-en`'s 274 757 256 and the four multilingual models' roughly 321.7 M.
#[test]
fn the_small_english_model_is_the_only_512_wide_one() {
  assert_eq!(
    lookup("jinaai/jina-embeddings-v2-small-en").unwrap().dim,
    512
  );
  for id in [
    "jinaai/jina-embeddings-v2-base-en",
    "jinaai/jina-embeddings-v2-base-de",
    "jinaai/jina-embeddings-v2-base-zh",
    "jinaai/jina-embeddings-v2-base-es",
    "jinaai/jina-embeddings-v2-base-code",
  ] {
    assert_eq!(lookup(id).unwrap().dim, 768, "{id}");
  }
}

/// `jinaai/jina-embeddings-v2-small-en` and `jinaai/jina-embeddings-v2-base-code` are the two of the six that
/// publish a `modules.json` of `[Transformer, Pooling]` with **no `Normalize` module**, and `Entry::descriptor()`
/// hardcodes `normalize: true` for every catalog model. The behaviour is right end to end — `gen_reference.py`
/// encodes with the descriptor's value, so the reference and candding agree — and the observable consequence is
/// that candding returns unit vectors where a bare `SentenceTransformer.encode()` of those repositories returns
/// unnormalized ones: every cosine is identical and the magnitudes are not. Changing the hardcoding is its own
/// slice.
#[test]
fn a_repository_without_a_normalize_module_is_still_described_as_normalizing() {
  for id in [
    "jinaai/jina-embeddings-v2-small-en",
    "jinaai/jina-embeddings-v2-base-code",
  ] {
    assert!(lookup(id).unwrap().normalize, "{id}");
  }
}
