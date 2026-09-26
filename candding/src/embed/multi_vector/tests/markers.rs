//! `build::register_marker`/`build::build_query_tokenizer` and the end-to-end `Role` dispatch through `embed`/
//! `embed_query`, split out of `tests/mod.rs` once Part 3's own additions pushed that file over the house
//! 300-line cap.

use std::fs;

use tempfile::tempdir;

use super::*;

fn markers_tokenizer_path() -> PathBuf {
  PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_tokenizer_markers.json")
}

/// `build::register_marker` turns the bare marker into one piece, the same fixture and expectation
/// `tokenizer::tests::a_registered_marker_tokenizes_as_one_piece_with_the_trailing_space_intact` already proves
/// for `TextTokenizer::register_special_tokens` directly — this test proves `register_marker` itself trims the
/// trailing space before registering rather than passing `"[unused1] "` (with the space) to that method.
#[test]
fn register_marker_turns_the_bare_token_into_one_piece() {
  let mut tokenizer =
    TextTokenizer::from_file(&markers_tokenizer_path(), 16, PadToken::Id(0)).unwrap();
  build::register_marker(&mut tokenizer, Some("[unused1] ")).unwrap();
  let ids = tokenizer
    .encode(&["[unused1] hello"], &Device::Cpu)
    .unwrap()
    .input_ids
    .to_vec2::<u32>()
    .unwrap();
  assert_eq!(
    ids[0],
    vec![2, 17, 4, 3],
    "[unused1] is id 17 in this fixture"
  );
}

/// `None` (`BAAI/bge-m3`) registers nothing: text that looks like a marker still shatters, exactly the pre-
/// registration behaviour `tokenizer::tests::an_unregistered_marker_shatters_instead_of_tokenizing_as_one_piece`
/// documents.
#[test]
fn register_marker_is_a_no_op_for_none() {
  let mut tokenizer =
    TextTokenizer::from_file(&markers_tokenizer_path(), 16, PadToken::Id(0)).unwrap();
  build::register_marker(&mut tokenizer, None).unwrap();
  let ids = tokenizer
    .encode(&["[unused0] hello"], &Device::Cpu)
    .unwrap()
    .input_ids
    .to_vec2::<u32>()
    .unwrap();
  assert!(
    !ids[0].contains(&16),
    "nothing was registered: {:?}",
    ids[0]
  );
}

/// `build_query_tokenizer` pads every row to exactly `query_length`, filled with `[MASK]` (id 18 in this
/// fixture) past the real content, when the descriptor names one — and registers the marker `build_query_
/// tokenizer` itself never prepends (that is `MultiVectorTextEmbedding::formatted`'s own job, exercised
/// end to end by `embed_query_applies_the_query_marker_and_pads_to_the_fixed_width` below), so this test
/// prepends it in the text it encodes rather than expecting the function to have done so.
#[test]
fn build_query_tokenizer_pads_to_a_fixed_width_when_the_descriptor_names_one() {
  let mut descriptor = stub_descriptor();
  descriptor.query_marker = Some("[unused0] ".to_string());
  descriptor.query_length = Some(8);
  let tokenizer = build::build_query_tokenizer(
    &markers_tokenizer_path(),
    16,
    PadToken::Id(0),
    &descriptor,
    512,
    None,
  )
  .unwrap();
  let batch = tokenizer
    .encode(&["[unused0] hello"], &Device::Cpu)
    .unwrap();
  assert_eq!(batch.input_ids.dims(), &[1, 8]);
  assert_eq!(
    batch.input_ids.to_vec2::<u32>().unwrap()[0],
    vec![2, 16, 4, 3, 18, 18, 18, 18],
    "CLS, [unused0], hello, SEP, then [MASK] filling the rest"
  );
  assert_eq!(
    batch.attention_mask.to_vec2::<u32>().unwrap()[0],
    vec![1, 1, 1, 1, 0, 0, 0, 0]
  );
}

/// `.superpowers/sdd/phase-4b-review.md`, I1: every other test in this file passes `tokenizer_config: None`,
/// which resolves through `crate::tokenizer::read_mask_token`'s own fallback to the identical `"[MASK]"` literal
/// `build_query_tokenizer` hardcoded before `jinaai/jina-colbert-v2` landed — so none of them can tell a real call
/// to `read_mask_token` apart from that literal having crept back in. This one can: it names a mask token the
/// fixture's own vocabulary holds under a different id than `[MASK]`'s own 18 (`[unused1]`, id 17), through a real
/// `tokenizer_config.json` on disk. A `build_query_tokenizer` that reverted to the hardcoded literal would still
/// fill with id 18 and fail this test's own assertion.
#[test]
fn build_query_tokenizer_resolves_the_mask_token_from_a_real_tokenizer_config() {
  let dir = tempdir().unwrap();
  let tokenizer_config = dir.path().join("tokenizer_config.json");
  fs::write(&tokenizer_config, r#"{"mask_token": "[unused1]"}"#).unwrap();
  let mut descriptor = stub_descriptor();
  descriptor.query_length = Some(6);
  let tokenizer = build::build_query_tokenizer(
    &markers_tokenizer_path(),
    16,
    PadToken::Id(0),
    &descriptor,
    512,
    Some(tokenizer_config.as_path()),
  )
  .unwrap();
  let batch = tokenizer.encode(&["hello"], &Device::Cpu).unwrap();
  assert_eq!(
    batch.input_ids.to_vec2::<u32>().unwrap()[0],
    vec![2, 4, 3, 17, 17, 17],
    "CLS, hello, SEP, then [unused1] (id 17) filling the rest — not [MASK] (id 18)"
  );
}

/// `BAAI/bge-m3` names no `query_length`: its query tokenizer is built identically to the document one, batch-
/// longest padding and all, matching this pipeline's own behaviour before this enum and this function existed.
#[test]
fn build_query_tokenizer_matches_the_document_one_when_the_descriptor_names_no_query_length() {
  let descriptor = stub_descriptor();
  let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_tokenizer.json");
  let tokenizer =
    build::build_query_tokenizer(&path, 16, PadToken::Id(0), &descriptor, 512, None).unwrap();
  let batch = tokenizer.encode(&["hello"], &Device::Cpu).unwrap();
  assert_eq!(
    batch.input_ids.dims(),
    &[1, 3],
    "batch-longest, not padded to a fixed width no descriptor asked for"
  );
}

/// A model whose one row reports `[the padded sequence width, the real (unmasked) token count]` — enough to
/// prove both that a marker reached the tokenizer (the real count grows by one) and that query padding reached
/// its fixed width (the sequence width, which `StubMultiVectorModel` in the parent module never reports at all).
struct SequenceShapeProbeModel;

impl MultiVectorModel for SequenceShapeProbeModel {
  fn forward(&self, input: &EncoderInput) -> Result<Vec<MultiVectorEmbedding>> {
    let width = input.input_ids.dims()[1] as f32;
    Ok(
      input
        .lengths
        .iter()
        .map(|&len| MultiVectorEmbedding::from_rows(2, [vec![width, len as f32]]))
        .collect(),
    )
  }

  fn forward_query(&self, input: &EncoderInput) -> Result<Vec<MultiVectorEmbedding>> {
    self.forward(input)
  }

  fn dim(&self) -> usize {
    2
  }

  fn max_position_embeddings(&self) -> usize {
    512
  }

  fn weights_dtype(&self) -> DType {
    DType::F32
  }
}

fn marker_descriptor() -> MultiVectorDescriptor {
  let mut descriptor = stub_descriptor();
  descriptor.query_marker = Some("[unused0] ".to_string());
  descriptor.document_marker = Some("[unused1] ".to_string());
  descriptor.query_length = Some(8);
  descriptor
}

fn marker_model(batch_size: usize) -> MultiVectorTextEmbedding {
  let path = markers_tokenizer_path();
  let mut tokenizer = TextTokenizer::from_file(&path, 16, PadToken::Id(0)).unwrap();
  build::register_marker(&mut tokenizer, Some("[unused1] ")).unwrap();
  let query_tokenizer =
    build::build_query_tokenizer(&path, 16, PadToken::Id(0), &marker_descriptor(), 512, None)
      .unwrap();
  MultiVectorTextEmbedding::new(
    Box::new(SequenceShapeProbeModel),
    tokenizer,
    query_tokenizer,
    marker_descriptor(),
    Device::Cpu,
    DType::F32,
    batch_size,
  )
}

/// End-to-end through `embed`, not only through `build::register_marker` directly: `Role::Document`'s own
/// `formatted` prepends `document_marker` before the already-registered tokenizer ever sees the text, so a
/// short document's real length includes the marker's own one token.
#[test]
fn embed_applies_the_document_marker_before_tokenizing() {
  let model = marker_model(8);
  let row: Vec<f32> = model.embed(&["hello"], None).unwrap()[0]
    .rows()
    .next()
    .unwrap()
    .to_vec();
  assert_eq!(
    row[1], 4.0,
    "CLS, [unused1], hello, SEP — the marker must reach the tokenizer through embed()"
  );
}

/// `Role::Query`'s own `formatted` prepends `query_marker`, and `embed_query` reaches `query_tokenizer`, not
/// `tokenizer` — a short query still comes back padded to the descriptor's own fixed `query_length`, unlike
/// `embed`'s batch-longest document padding.
#[test]
fn embed_query_applies_the_query_marker_and_pads_to_the_fixed_width() {
  let model = marker_model(8);
  let row: Vec<f32> = model.embed_query(&["hello"], None).unwrap()[0]
    .rows()
    .next()
    .unwrap()
    .to_vec();
  assert_eq!(
    row[0], 8.0,
    "the query tokenizer pads to query_length regardless of how short the real content is"
  );
  assert_eq!(
    row[1], 4.0,
    "CLS, [unused0], hello, SEP — the query marker must reach the tokenizer through embed_query()"
  );
}
