use super::*;

/// `load_multi_vector`'s match is exhaustive over `MultiVectorHead`; this proves both of today's variants take
/// the refusal path rather than one silently falling through to a different arm. When a real head replaces one
/// of these arms, this test's own match on `Err(..)` starts failing to compile against the `Ok(_)` it returns
/// instead — the same forcing function `models::tests::load_sparse_refuses_bm25_by_name_with_no_encoder_to_build`
/// gives `SparseHead::Bm25`'s own permanent refusal, applied here to a temporary one.
#[test]
fn every_head_variant_refuses_with_its_own_name() {
  for (head, name) in [
    (MultiVectorHead::M3Colbert, "m3_colbert"),
    (MultiVectorHead::StanfordColbert, "stanford_colbert"),
  ] {
    match load_multi_vector(head) {
      Err(CanddingError::MultiVectorHeadUnimplemented(got)) => assert_eq!(got, name, "{head:?}"),
      Ok(_) => panic!("{head:?} must be refused, not built"),
      Err(other) => panic!("unexpected error for {head:?}: {other}"),
    }
  }
}

/// `MultiVectorHead` derives the same `Serialize`/`Deserialize` shape `SparseHead` does, since a future
/// `MultiVectorDescriptor` needs the identical round trip `SparseDescriptor`'s own `head` field already proves.
#[test]
fn head_serializes_snake_case() {
  assert_eq!(
    serde_json::to_string(&MultiVectorHead::StanfordColbert).unwrap(),
    "\"stanford_colbert\""
  );
  assert_eq!(
    serde_json::from_str::<MultiVectorHead>("\"m3_colbert\"").unwrap(),
    MultiVectorHead::M3Colbert
  );
}
