use candle_core::DType;
use candle_core::Device;
use candle_nn::VarMap;

use super::*;

/// A minimal, valid `XlmRobertaConfig` body — enough for `serde_json::from_str` to succeed, never enough for a
/// real forward pass, which none of these tests attempt.
const TINY_CONFIG: &str = r#"{"hidden_size":4,"vocab_size":8,"num_hidden_layers":0,
  "num_attention_heads":1,"intermediate_size":1,"hidden_act":"gelu",
  "max_position_embeddings":32,"type_vocab_size":1,"layer_norm_eps":1e-12}"#;

/// `StanfordColbert` has a real implementation as of Part 3: Part 1's own blanket-refusal test on this variant
/// predicted this exact replacement, the same way `m3_colbert_reaches_its_real_arm_and_asks_for_its_own_file`
/// (below) already replaced Part 1's version of itself for `M3Colbert`. A hand-built `Ok(_)` is not cheap here
/// either (a real forward pass needs real encoder weights, which `models::multi_vector::stanford_colbert::tests`
/// exercises directly against hand-built tensors instead), so this proves the dispatch reached the *real* arm
/// the cheap way: `load_multi_vector`'s own `StanfordColbert` branch reads `tokenizer_path` before it ever
/// builds an encoder (`crate::tokenizer::ascii_punctuation_ids`, resolving the document-side punctuation
/// skiplist), so a path that does not exist fails with `CanddingError::Tokenizer`, a different, more specific
/// error than the blanket `MultiVectorHeadUnimplemented` this same call returned before this part.
#[test]
fn stanford_colbert_reaches_its_real_arm_and_reads_the_tokenizer_it_is_given() {
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
  let missing_tokenizer = std::path::Path::new("/definitely/does/not/exist/tokenizer.json");
  let err = load_multi_vector(
    MultiVectorHead::StanfordColbert,
    TINY_CONFIG,
    vb,
    None,
    missing_tokenizer,
    MultiVectorConventions {
      keeps_cls_row: true,
      projection_in: 4,
      projection_out: 128,
      projection_bias: false,
      normalize: true,
      attends_to_mask_tokens: false,
    },
  )
  .err()
  .expect("StanfordColbert with a missing tokenizer path must still fail");
  match err {
    CanddingError::Tokenizer(_) => {}
    CanddingError::MultiVectorHeadUnimplemented(name) => panic!(
      "StanfordColbert took the old blanket-refusal path again ({name}); it should have a real arm"
    ),
    other => panic!("unexpected error for StanfordColbert: {other}"),
  }
}

/// `M3Colbert` has a real implementation as of this part: Part 1's own version of this test asserted every
/// variant refused with `MultiVectorHeadUnimplemented`, and its own doc predicted exactly this change — "when a
/// real head replaces one of these arms, this test's own match on `Err(..)` starts failing to compile against the
/// `Ok(_)` it returns instead." A hand-built `Ok(_)` is not cheap to produce here (it needs a real
/// `colbert_linear.pt` on disk, which `models::multi_vector::m3_colbert::tests` exercises directly against
/// hand-built tensors instead), so this test proves the dispatch reached the *real* arm the cheaper way: with no
/// `colbert_linear` path supplied, `M3Colbert` now fails with `CanddingError::MissingFile` naming
/// `colbert_linear.pt` — a different, more specific error than the blanket `MultiVectorHeadUnimplemented` this
/// same call returned before this part, and one `serde_json::from_str` never even runs to produce (the file check
/// comes first), so `TINY_CONFIG`'s own minimality cannot be hiding a parse failure behind it.
#[test]
fn m3_colbert_reaches_its_real_arm_and_asks_for_its_own_file() {
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
  let unused_tokenizer_path = std::path::Path::new("unused-for-m3-colbert.json");
  let err = load_multi_vector(
    MultiVectorHead::M3Colbert,
    TINY_CONFIG,
    vb,
    None,
    unused_tokenizer_path,
    MultiVectorConventions {
      keeps_cls_row: false,
      projection_in: 4,
      projection_out: 4,
      projection_bias: true,
      normalize: true,
      attends_to_mask_tokens: false,
    },
  )
  .err()
  .expect("M3Colbert with no colbert_linear path must still fail");
  match err {
    CanddingError::MissingFile(path) => {
      assert_eq!(path, std::path::PathBuf::from("colbert_linear.pt"));
    }
    CanddingError::MultiVectorHeadUnimplemented(name) => {
      panic!(
        "M3Colbert took the old blanket-refusal path again ({name}); it should have a real arm"
      )
    }
    other => panic!("unexpected error for M3Colbert: {other}"),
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
  assert_eq!(
    serde_json::to_string(&MultiVectorHead::JinaColbert).unwrap(),
    "\"jina_colbert\""
  );
  assert_eq!(
    serde_json::from_str::<MultiVectorHead>("\"jina_colbert\"").unwrap(),
    MultiVectorHead::JinaColbert
  );
}
