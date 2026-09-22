use super::*;

/// `load_rerank`'s match is exhaustive over `RerankHead`; this proves both of today's variants take the refusal
/// path rather than one silently falling through to a different arm. When a real head replaces one of these
/// arms, this test's own match on `Err(..)` starts failing to compile against the `Ok(_)` it returns instead —
/// the same forcing function `models::multi_vector::tests::every_head_variant_refuses_with_its_own_name` already
/// gives that trait's own temporary refusal, applied here to this one.
#[test]
fn every_head_variant_refuses_with_its_own_name() {
  for (head, name) in [
    (RerankHead::BertPooler, "bert_pooler"),
    (
      RerankHead::RobertaClassificationHead,
      "roberta_classification_head",
    ),
  ] {
    match load_rerank(head) {
      Err(CanddingError::RerankHeadUnimplemented(got)) => assert_eq!(got, name, "{head:?}"),
      Ok(_) => panic!("{head:?} must be refused, not built"),
      Err(other) => panic!("unexpected error for {head:?}: {other}"),
    }
  }
}

/// `RerankHead` derives the same `Serialize`/`Deserialize` shape `MultiVectorHead`/`SparseHead` both do, since a
/// future `RerankDescriptor` needs the identical round trip `MultiVectorDescriptor::head` already proves.
#[test]
fn head_serializes_snake_case() {
  assert_eq!(
    serde_json::to_string(&RerankHead::RobertaClassificationHead).unwrap(),
    "\"roberta_classification_head\""
  );
  assert_eq!(
    serde_json::from_str::<RerankHead>("\"bert_pooler\"").unwrap(),
    RerankHead::BertPooler
  );
}
