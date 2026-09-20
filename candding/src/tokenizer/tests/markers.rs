//! `TextTokenizer::from_file_fixed_length`/`register_special_tokens`, split out of `tests/mod.rs` once Part 3's
//! own additions pushed that file over the house 300-line cap.

use std::path::PathBuf;

use candle_core::Device;

use super::tiny;
use crate::tokenizer::PadToken;
use crate::tokenizer::TextTokenizer;

fn markers_path() -> PathBuf {
  PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_tokenizer_markers.json")
}

/// `from_file_fixed_length` pads every row to exactly `max_length`, unlike `from_file`'s batch-longest padding —
/// a short text still comes back at the requested width, filled with whatever `pad` resolves to (`[MASK]`, id
/// 18 in this fixture, the same token `colbert-ir/colbertv2.0` and `answerdotai/answerai-colbert-small-v1` both
/// fill a query's own tail with).
#[test]
fn fixed_length_padding_pads_every_row_to_the_requested_width_with_mask() {
  let tokenizer = TextTokenizer::from_file_fixed_length(
    &markers_path(),
    8,
    PadToken::Named("[MASK]".to_string()),
  )
  .unwrap();
  let batch = tokenizer.encode(&["hello"], &Device::Cpu).unwrap();
  assert_eq!(batch.input_ids.dims(), &[1, 8]);
  assert_eq!(
    batch.input_ids.to_vec2::<u32>().unwrap()[0],
    vec![2, 4, 3, 18, 18, 18, 18, 18],
    "3 real tokens (CLS, hello, SEP) then [MASK] filling the rest"
  );
  assert_eq!(
    batch.attention_mask.to_vec2::<u32>().unwrap()[0],
    vec![1, 1, 1, 0, 0, 0, 0, 0],
    "the [MASK]-filled tail is unattendable, exactly like ordinary padding"
  );
}

/// The trap this milestone's own brief names by name: `"[unused0] hello"`, tokenized as ordinary text against a
/// vocabulary that carries `[unused0]` as a real entry (id 16) but never registers it as special, does not
/// recover that single id — `BertPreTokenizer` isolates `[` and `]` as punctuation before WordPiece ever runs,
/// and this fixture has neither bracket nor the bare word `unused0` as its own vocab entry, so both collapse to
/// `[UNK]` (id 1). A port that skips registration silently ships this shattered tokenization instead of the
/// single marker id the checkpoint was trained against.
#[test]
fn an_unregistered_marker_shatters_instead_of_tokenizing_as_one_piece() {
  let tokenizer = tiny(16);
  let ids = tokenizer
    .encode(&["[unused0] hello"], &Device::Cpu)
    .unwrap()
    .input_ids
    .to_vec2::<u32>()
    .unwrap();
  assert!(
    !ids[0].contains(&16),
    "id 16 ([unused0]) must not appear from unregistered text: {:?}",
    ids[0]
  );
  assert!(
    ids[0].contains(&1),
    "the shattered pieces fall back to [UNK]: {:?}",
    ids[0]
  );
}

/// `register_special_tokens` is the fix for the test directly above: the identical input now tokenizes to
/// exactly `[CLS, [unused0], hello, SEP]`, four tokens, the marker recovered as the single id it already has in
/// the vocabulary rather than three or more shattered pieces.
#[test]
fn a_registered_marker_tokenizes_as_one_piece_with_the_trailing_space_intact() {
  let mut tokenizer = TextTokenizer::from_file(&markers_path(), 16, PadToken::Id(0)).unwrap();
  tokenizer.register_special_tokens(&["[unused0]"]).unwrap();
  let ids = tokenizer
    .encode(&["[unused0] hello"], &Device::Cpu)
    .unwrap()
    .input_ids
    .to_vec2::<u32>()
    .unwrap();
  assert_eq!(
    ids[0],
    vec![2, 16, 4, 3],
    "CLS, [unused0], hello, SEP — one piece for the marker, not several"
  );
}

/// The trailing space is part of the reference's own convention (`.superpowers/sdd/phase-4-facts.md` §1.2: the
/// prompt value itself is `"[unused0] "`, marker and space concatenated as one string, applied ahead of the
/// text), checked here directly against the installed `tokenizers` crate's own added-token matching rather than
/// assumed: a registered, non-normalized added token's match consumes exactly its own content, so the residual
/// text's leading whitespace (if the space were dropped) is discarded by `BertPreTokenizer` the same way a
/// natural word boundary already is. Measured on this exact fixture — `"[unused0] hello"` and `"[unused0]hello"`
/// tokenize identically once the marker is registered — so the ids alone do not distinguish the two; `embed::
/// multi_vector`'s own tests check that the pipeline builds the spaced string regardless, matching the
/// reference's own prompt literally rather than relying on this fixture's tokenization to notice if it drifted.
#[test]
fn a_registered_marker_tokenizes_identically_whether_or_not_the_following_text_had_its_own_space() {
  let mut tokenizer = TextTokenizer::from_file(&markers_path(), 16, PadToken::Id(0)).unwrap();
  tokenizer.register_special_tokens(&["[unused0]"]).unwrap();
  let spaced = tokenizer
    .encode(&["[unused0] hello"], &Device::Cpu)
    .unwrap()
    .input_ids
    .to_vec2::<u32>()
    .unwrap()[0]
    .clone();
  let unspaced = tokenizer
    .encode(&["[unused0]hello"], &Device::Cpu)
    .unwrap()
    .input_ids
    .to_vec2::<u32>()
    .unwrap()[0]
    .clone();
  assert_eq!(spaced, vec![2, 16, 4, 3]);
  assert_eq!(
    spaced, unspaced,
    "this crate's added-token matching does not need the space to recover [unused0] as one piece; \
     the pipeline still builds the spaced string to match the reference's own literal prompt"
  );
}
