use crate::registry::sparse;

/// The two entries land with their golden runs — the same rule the dense registry follows for every entry it
/// carries. `all()` returns nothing and `lookup` finds neither `prithivida/Splade_PP_en_v1` nor `BAAI/bge-m3`,
/// because neither has one.
#[test]
fn no_sparse_entry_is_registered() {
  assert!(sparse::all().is_empty());
  assert!(sparse::lookup("prithivida/Splade_PP_en_v1").is_none());
  assert!(sparse::lookup("BAAI/bge-m3").is_none());
}
