//! The ids one pair encodes to through a registered reranker's own published tokenizer, built from its descriptor's
//! input the way `TextCrossEncoderBuilder::build` builds it, for the golden test that compares them id for id with
//! the ids the reference fed its model. A windowed input's pair is every window of the document, whose ids the
//! generator records concatenated in window order.

use std::fs;

use candding::Device;
use candding::hub::ModelSource;
use candding::loader::Pipeline;
use candding::registry::rerank::RerankDescriptor;
use candding::registry::rerank::RerankInput;
use candding::tokenizer::PromptTokenizer;
use candding::tokenizer::TextTokenizer;
use candding::tokenizer::WindowedTokenizer;
use candding::tokenizer::read_pad_token;

pub struct PairIds {
  pub ids: Vec<u32>,
  /// A prompt tokenizer's measured prefix and suffix lengths; `None` for a pair.
  pub prompt_layout: Option<(usize, usize)>,
  /// A windowed input's windows, each window's full ids, whose concatenation is `ids`; `None` for a pair or a
  /// prompt, which the model reads as one row.
  pub windows: Option<Vec<Vec<u32>>>,
}

/// The cached snapshot's tokenizer, at `max_length`, for a pair, a prompt or a windowed input as the descriptor's input
/// says; a prompt renders the descriptor's default instruction, and a windowed input gives every window of the
/// document.
pub fn pair_ids(
  descriptor: &RerankDescriptor,
  max_length: usize,
  query: &str,
  document: &str,
) -> PairIds {
  let source = ModelSource::parse(&descriptor.id, "main");
  let dir = candding::hub::resolve(&source, descriptor.weights).expect("a cached snapshot");
  let files = candding::loader::discover(&dir, Pipeline::Rerank).expect("the snapshot's files");
  let config = fs::read_to_string(&files.config).expect("config.json");
  let pad = read_pad_token(&config, files.tokenizer_config.as_deref()).expect("a pad token");
  match &descriptor.input {
    RerankInput::Pair { truncation } => {
      let tokenizer = TextTokenizer::from_file_for_pairs(&files.tokenizer, max_length, pad)
        .expect("a pair tokenizer");
      let batch = tokenizer
        .encode_pairs(&[(query, document)], *truncation, &Device::Cpu)
        .expect("one pair");
      let mut rows = batch.input_ids.to_vec2::<u32>().expect("ids");
      PairIds {
        ids: rows.remove(0),
        prompt_layout: None,
        windows: None,
      }
    }
    RerankInput::Prompt {
      template,
      default_instruction,
    } => {
      let tokenizer = PromptTokenizer::from_file(&files.tokenizer, max_length, pad, *template)
        .expect("a prompt tokenizer");
      PairIds {
        ids: tokenizer
          .prompt_ids(default_instruction, query, document)
          .expect("one prompt"),
        prompt_layout: Some((tokenizer.prefix_len(), tokenizer.suffix_ids().len())),
        windows: None,
      }
    }
    RerankInput::Windowed { query_cap, overlap } => {
      let tokenizer =
        WindowedTokenizer::from_file(&files.tokenizer, max_length, pad, *query_cap, *overlap)
          .expect("a windowed tokenizer");
      let windows = tokenizer.window_ids(query, document).expect("the windows");
      PairIds {
        ids: windows.concat(),
        prompt_layout: None,
        windows: Some(windows),
      }
    }
    other => panic!("no reference tokenization for {other:?}"),
  }
}
