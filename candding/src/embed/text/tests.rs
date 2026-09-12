use std::path::PathBuf;

use candle_core::Tensor;

use super::*;
use crate::models::EncoderInput;
use crate::registry;
use crate::tokenizer::PadToken;

fn assert_send_sync<T: Send + Sync>() {}

/// The golden suite caches one model per test module in a `OnceLock`, which needs `Send + Sync`.
#[test]
fn text_embedding_is_send_and_sync() {
  assert_send_sync::<TextEmbedding>();
}

/// Counting reads the tokenizer alone, so the encoder never runs.
struct StubEncoder;

impl Encoder for StubEncoder {
  fn forward(&self, _input: &EncoderInput) -> Result<Tensor> {
    unreachable!("counting never runs the encoder")
  }

  fn hidden_size(&self) -> usize {
    1024
  }

  fn max_position_embeddings(&self) -> usize {
    8192
  }
}

fn counting_model(id: &str) -> TextEmbedding {
  let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_tokenizer.json");
  TextEmbedding::new(
    Box::new(StubEncoder),
    TextTokenizer::from_file(&path, 512, PadToken::Id(0)).unwrap(),
    Vec::new(),
    registry::lookup(id).unwrap(),
    Device::Cpu,
    DType::F32,
    32,
  )
}

/// A count is a claim about a run, so it has to count the text that run would encode. `Qwen/Qwen3-Embedding-0.6B`
/// wraps a query in a two-line instruct prompt whose instruction alone is longer than most queries, and
/// `intfloat/multilingual-e5-small` prefixes both sides; counting the bare text reports a run nobody asked for.
#[test]
fn a_template_changes_the_token_count() {
  let qwen = counting_model("Qwen/Qwen3-Embedding-0.6B");
  let plain = qwen.token_count(&["hello world"]).unwrap();
  assert_eq!(plain, vec![4], "[CLS] hello world [SEP]");
  let query = qwen.query_token_count(&["hello world"]).unwrap();
  assert!(
    query[0] > plain[0],
    "the instruct template adds tokens: {query:?} against {plain:?}"
  );
  let templated = template::apply(
    qwen.descriptor().query_template.as_deref(),
    qwen.descriptor().default_instruction.as_deref(),
    "hello world",
  );
  assert_eq!(
    query,
    qwen.token_count(&[templated]).unwrap(),
    "the count is the count of the text query_embed encodes"
  );
  assert_eq!(
    qwen.passage_token_count(&["hello world"]).unwrap(),
    plain,
    "this entry has no passage template"
  );

  let e5 = counting_model("intfloat/multilingual-e5-small");
  assert_eq!(e5.token_count(&["hello world"]).unwrap(), vec![4]);
  for counts in [
    e5.query_token_count(&["hello world"]).unwrap(),
    e5.passage_token_count(&["hello world"]).unwrap(),
  ] {
    assert_eq!(
      counts,
      vec![6],
      "the prefix and its colon are two more tokens on either side"
    );
  }
}
