//! A prompt entry through `TextCrossEncoder`, on `StubRerankModel`, whose score is each row's real length, and the
//! subset of `Qwen/Qwen3-Reranker-0.6B`'s published tokenizer (`tiny_tokenizer_qwen3_reranker.json`), which
//! encodes the prompts below to the published file's own ids: 85 for P0 under the default instruction.

use std::borrow::Cow;

use super::*;
use crate::error::LengthKind;
use crate::tokenizer::PromptTemplate;

const DEFAULT: &str = "Given a web search query, retrieve relevant passages that answer the query";
const CUSTOM: &str =
  "Given a question about geography, judge whether the passage names the correct city";
const QUERY: &str = "What is the capital of China?";
const DOCUMENT: &str = "The capital of China is Beijing.";

fn subset_path() -> PathBuf {
  PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    .join("tests/fixtures/tiny_tokenizer_qwen3_reranker.json")
}

fn prompt_descriptor(default_instruction: &'static str) -> RerankDescriptor {
  let mut descriptor = stub_descriptor();
  descriptor.input = RerankInput::Prompt {
    template: PromptTemplate::Qwen3Reranker,
    default_instruction: Cow::Borrowed(default_instruction),
  };
  descriptor
}

fn prompt_model(default_instruction: &'static str, max_length: usize) -> TextCrossEncoder {
  cross_encoder(
    Box::new(StubRerankModel),
    prompt_descriptor(default_instruction),
    &subset_path(),
    max_length,
    8,
  )
}

fn scored_lengths(model: &TextCrossEncoder, documents: &[&str]) -> Vec<usize> {
  model
    .rerank(QUERY, documents, None)
    .unwrap()
    .iter()
    .map(|score| score.value() as usize)
    .collect()
}

/// A prompt entry's rows reach the model as whole prompts, right-padded into one batch with their real lengths,
/// and `pair_token_count` is those lengths.
#[test]
fn a_prompt_entry_hands_the_model_each_prompts_real_length() {
  let model = prompt_model(DEFAULT, 8192);
  let documents = [DOCUMENT, "", "Beijing."];
  let scored = scored_lengths(&model, &documents);
  assert_eq!(scored[0], 85);
  assert_eq!(model.pair_token_count(QUERY, &documents).unwrap(), scored);
  assert!(scored[1] < scored[2] && scored[2] < scored[0], "{scored:?}");
}

/// The instruction a call renders is the descriptor's own default: another default moves both the count and the
/// length the model reads, by the difference between the two instructions' ids.
#[test]
fn the_descriptors_default_instruction_reaches_the_prompt() {
  let default = prompt_model(DEFAULT, 8192);
  let custom = prompt_model(CUSTOM, 8192);
  assert_eq!(default.pair_token_count(QUERY, &[DOCUMENT]).unwrap(), [85]);
  assert_eq!(custom.pair_token_count(QUERY, &[DOCUMENT]).unwrap(), [86]);
  assert_eq!(scored_lengths(&custom, &[DOCUMENT]), [86]);
}

/// The same tokenizer file under a pair input builds a pair, with none of the template's text, shorter than the
/// prompt's content alone: the input kind the descriptor carries, not the tokenizer, decides what the model reads.
#[test]
fn the_descriptors_input_kind_decides_what_the_model_reads() {
  let pair = cross_encoder(
    Box::new(StubRerankModel),
    stub_descriptor(),
    &subset_path(),
    8192,
    8,
  );
  let prompt = prompt_model(DEFAULT, 8192);
  let pair_count = pair.pair_token_count(QUERY, &[DOCUMENT]).unwrap()[0];
  assert!(pair_count < 85 - 39 - 9, "{pair_count}");
  assert_eq!(scored_lengths(&pair, &[DOCUMENT]), [pair_count]);
  assert_eq!(scored_lengths(&prompt, &[DOCUMENT]), [85]);
}

/// A prompt over the maximum length reaches the model cut to it, and a maximum below the template's minimum is
/// refused when the tokenizer is built, with the template's own error.
#[test]
fn a_prompt_entry_cuts_to_its_max_length_and_refuses_one_below_the_minimum() {
  let model = prompt_model(DEFAULT, 49);
  assert_eq!(model.max_length(), 49);
  assert_eq!(scored_lengths(&model, &[DOCUMENT]), [49]);
  let refused = InputTokenizer::from_file(
    &prompt_descriptor(DEFAULT).input,
    &subset_path(),
    48,
    PadToken::Id(0),
  );
  assert!(matches!(
    refused,
    Err(CanddingError::LengthTooSmall {
      requested: 48,
      minimum: 49,
      kind: LengthKind::Prompt { .. },
    })
  ));
}

/// `rerank_with_instruction` renders the caller's instruction in place of the default, and the matching count is
/// what that call hands the model; `rerank` is the call with the descriptor's own default.
#[test]
fn an_instruction_replaces_the_default_in_the_scored_prompt() {
  let model = prompt_model(DEFAULT, 8192);
  let with = |instruction: &str| {
    let scored: Vec<usize> = model
      .rerank_with_instruction(QUERY, &[DOCUMENT], instruction, None)
      .unwrap()
      .iter()
      .map(|score| score.value() as usize)
      .collect();
    let counted = model
      .pair_token_count_with_instruction(QUERY, &[DOCUMENT], instruction)
      .unwrap();
    assert_eq!(scored, counted, "{instruction:?}");
    scored
  };
  assert_eq!(with(CUSTOM), [86]);
  assert_eq!(with(DEFAULT), scored_lengths(&model, &[DOCUMENT]));
}

/// An empty instruction renders as nothing, 13 ids fewer than the default instruction's slot, rather than falling
/// back to the default the way sentence-transformers' `prompt=""` does.
#[test]
fn an_empty_instruction_is_rendered_empty_rather_than_as_the_default() {
  let model = prompt_model(DEFAULT, 8192);
  let counted = model
    .pair_token_count_with_instruction(QUERY, &[DOCUMENT], "")
    .unwrap();
  assert_eq!(counted, [85 - 13]);
  let scored = model
    .rerank_with_instruction(QUERY, &[DOCUMENT], "", None)
    .unwrap();
  assert_eq!(scored[0].value() as usize, 85 - 13);
}
