use serde::Deserialize;

use crate::error::CanddingError;
use crate::error::Result;

/// Declared standalone rather than `#[serde(flatten)]`ed over `BertConfig`, and the reason is the mirror of
/// MPNet's: `BertConfig` carries neither `position_embedding_type` nor `feed_forward_type`, so flattening would
/// hide the two fields `ensure_supported` exists to check, and it would offer `max_position_embeddings` under a
/// name that here means the length the reference's ALiBi buffer was built for rather than the height of a table.
/// `serde` ignores `emb_pooler`, `attn_implementation`, `auto_map`, `torch_dtype` and the rest, as it already
/// does for the other families; `auto_map` in particular is never read, because following it would mean
/// executing the repository's own code.
#[derive(Clone, Debug, Deserialize)]
pub struct JinaBertConfig {
  pub vocab_size: usize,
  pub hidden_size: usize,
  pub num_hidden_layers: usize,
  pub num_attention_heads: usize,
  pub intermediate_size: usize,
  /// 2 in all six headers, at `[2, hidden]`. The table is real and is read for every token: the reference falls
  /// back to an all-zero `token_type_ids` buffer when the caller passes none, so row 0 reaches every single
  /// sequence input.
  #[serde(default = "default_type_vocab_size")]
  pub type_vocab_size: usize,
  #[serde(default = "default_eps")]
  pub layer_norm_eps: f64,
  /// The trained range and the memory cap, not an array length: ALiBi indexes nothing, so a longer request would
  /// not go out of bounds, it would leave the trained range and cost quadratic memory.
  pub max_position_embeddings: usize,
  /// No default. Its absence means this is not a JinaBERT and `loader::read_architecture` would not have routed
  /// here; `JinaBertEmbeddings.__init__` builds `self.position_embeddings` only when this is not `"alibi"`.
  pub position_embedding_type: String,
  /// `configuration_bert.py`'s own default is `"original"`, the non-gated `JinaBertIntermediate` none of the six
  /// instantiates. The gated block reads **this** field and not `hidden_act` to pick its activation.
  #[serde(default = "default_feed_forward_type")]
  pub feed_forward_type: String,
}

fn default_type_vocab_size() -> usize {
  2
}

fn default_eps() -> f64 {
  1e-12
}

fn default_feed_forward_type() -> String {
  "original".to_string()
}

impl JinaBertConfig {
  pub fn head_dim(&self) -> usize {
    self.hidden_size / self.num_attention_heads
  }

  /// Both refusals are load-bearing rather than defensive. An `absolute` checkpoint carries a position table this
  /// family never reads, and `reglu` is a value `JinaBertGLUMLP` genuinely accepts: it would load exactly these
  /// tensors, gate with ReLU where the six gate with erf GELU, and produce plausible wrong numbers with no error
  /// anywhere. `reglu` is the only other value the reference accepts, so the rejection is exhaustive.
  pub fn ensure_supported(&self) -> Result<()> {
    if self.position_embedding_type != "alibi" {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "jina_bert with position_embedding_type `{}`",
        self.position_embedding_type
      )));
    }
    if self.feed_forward_type != "geglu" {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "jina_bert with feed_forward_type `{}`",
        self.feed_forward_type
      )));
    }
    Ok(())
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::error::CanddingError;

  /// `jinaai/jina-embeddings-v2-base-en`'s published `config.json`, with `_name_or_path` removed and the full
  /// `auto_map` block kept, because `auto_map` is the field candding must be seen to ignore: it is the only
  /// place the three block shapes differ in the config, and following it would mean executing remote code.
  const BASE_EN: &str = r#"{
    "architectures": ["JinaBertForMaskedLM"],
    "attention_probs_dropout_prob": 0.0,
    "auto_map": {
      "AutoConfig": "jinaai/jina-bert-implementation--configuration_bert.JinaBertConfig",
      "AutoModel": "jinaai/jina-bert-implementation--modeling_bert.JinaBertModel",
      "AutoModelForMaskedLM": "jinaai/jina-bert-implementation--modeling_bert.JinaBertForMaskedLM"
    },
    "emb_pooler": "mean",
    "feed_forward_type": "geglu",
    "gradient_checkpointing": false,
    "hidden_act": "gelu",
    "hidden_dropout_prob": 0.1,
    "hidden_size": 768,
    "initializer_range": 0.02,
    "intermediate_size": 3072,
    "layer_norm_eps": 1e-12,
    "max_position_embeddings": 8192,
    "model_max_length": 8192,
    "model_type": "bert",
    "num_attention_heads": 12,
    "num_hidden_layers": 12,
    "pad_token_id": 0,
    "position_embedding_type": "alibi",
    "torch_dtype": "float32",
    "type_vocab_size": 2,
    "vocab_size": 30528
  }"#;

  /// The other five differ from `base-en` only in the five sizes and in `auto_map`, which candding never reads,
  /// so they are built by substitution rather than pasted five times. Step 1 of this task prints the real values
  /// from the fetched checkpoints; these are those values.
  fn config_json(
    hidden: usize,
    layers: usize,
    heads: usize,
    intermediate: usize,
    vocab: usize,
  ) -> String {
    BASE_EN
      .replace(
        "\"hidden_size\": 768",
        &format!("\"hidden_size\": {hidden}"),
      )
      .replace(
        "\"num_hidden_layers\": 12",
        &format!("\"num_hidden_layers\": {layers}"),
      )
      .replace(
        "\"num_attention_heads\": 12",
        &format!("\"num_attention_heads\": {heads}"),
      )
      .replace(
        "\"intermediate_size\": 3072",
        &format!("\"intermediate_size\": {intermediate}"),
      )
      .replace("\"vocab_size\": 30528", &format!("\"vocab_size\": {vocab}"))
  }

  /// Every one of the six, with the shapes the safetensors headers carry. The head size is 64 for all six, which
  /// is in `SDPA_HEAD_DIMS` and below `SDPA_F32_MAX_HEAD_DIM`, so candle's Metal kernel runs for every model in
  /// all three dtypes.
  #[test]
  fn reads_all_six_published_configs() {
    let cases = [
      ("small-en", 512usize, 4usize, 8usize, 2048usize, 30528usize),
      ("base-en", 768, 12, 12, 3072, 30528),
      ("base-de", 768, 12, 12, 3072, 61056),
      ("base-es", 768, 12, 12, 3072, 61056),
      ("base-zh", 768, 12, 12, 3072, 61056),
      ("base-code", 768, 12, 12, 3072, 61056),
    ];
    for (name, hidden, layers, heads, intermediate, vocab) in cases {
      let config: JinaBertConfig =
        serde_json::from_str(&config_json(hidden, layers, heads, intermediate, vocab)).unwrap();
      assert_eq!(config.hidden_size, hidden, "{name}");
      assert_eq!(config.num_hidden_layers, layers, "{name}");
      assert_eq!(config.num_attention_heads, heads, "{name}");
      assert_eq!(config.intermediate_size, intermediate, "{name}");
      assert_eq!(config.vocab_size, vocab, "{name}");
      assert_eq!(config.head_dim(), 64, "{name}");
      assert_eq!(config.type_vocab_size, 2, "{name}");
      assert_eq!(config.layer_norm_eps, 1e-12, "{name}");
      assert_eq!(config.max_position_embeddings, 8192, "{name}");
      assert_eq!(config.position_embedding_type, "alibi", "{name}");
      assert_eq!(config.feed_forward_type, "geglu", "{name}");
      config.ensure_supported().unwrap();
    }
  }

  /// `head_dim` divides the hidden size by the head count, not by the layer count. The six-checkpoint table above
  /// already catches that confusion, through `small-en`'s four layers against its eight heads; this states the claim
  /// on its own, so it survives a table that loses that row.
  #[test]
  fn the_head_dim_divides_by_the_head_count() {
    let config: JinaBertConfig =
      serde_json::from_str(&config_json(768, 3, 12, 3072, 30528)).unwrap();
    assert_eq!(config.head_dim(), 64);
  }

  /// `type_vocab_size` and `layer_norm_eps` default to what every one of the six also declares, so a checkpoint
  /// that omits them behaves identically; `feed_forward_type` defaults to `"original"`, which is
  /// `configuration_bert.py`'s own default and which `ensure_supported` then refuses, because the non-gated
  /// `JinaBertIntermediate` is a different feed-forward with different tensor names.
  #[test]
  fn the_optional_fields_default_to_the_reference_config_values() {
    let stripped = BASE_EN
      .replace("\"feed_forward_type\": \"geglu\",", "")
      .replace("\"layer_norm_eps\": 1e-12,", "")
      .replace("\"type_vocab_size\": 2,", "");
    let config: JinaBertConfig = serde_json::from_str(&stripped).unwrap();
    assert_eq!(config.type_vocab_size, 2);
    assert_eq!(config.layer_norm_eps, 1e-12);
    assert_eq!(config.feed_forward_type, "original");
    let err = config.ensure_supported().unwrap_err();
    assert!(
      matches!(err, CanddingError::UnsupportedArchitecture(ref m) if m.contains("original")),
      "{err}"
    );
  }

  /// `position_embedding_type` has no default at all: its absence means this is not a JinaBERT and
  /// `loader::read_architecture` would not have routed here, so a missing field is a deserialization error rather
  /// than a silently absolute model.
  #[test]
  fn a_missing_position_scheme_is_a_deserialization_error() {
    let stripped = BASE_EN.replace("\"position_embedding_type\": \"alibi\",", "");
    assert!(serde_json::from_str::<JinaBertConfig>(&stripped).is_err());
  }

  /// Both refusals return `UnsupportedArchitecture` and both name the offending value, because both would
  /// otherwise load the same tensors and produce plausible wrong numbers: an `absolute` checkpoint has a position
  /// table this family never reads, and a `reglu` one gates with ReLU where this family gates with erf GELU.
  #[test]
  fn an_absolute_scheme_and_a_reglu_feed_forward_are_refused() {
    let absolute: JinaBertConfig =
      serde_json::from_str(&BASE_EN.replace("\"alibi\"", "\"absolute\"")).unwrap();
    let err = absolute.ensure_supported().unwrap_err();
    assert!(
      matches!(err, CanddingError::UnsupportedArchitecture(ref m) if m.contains("absolute")),
      "{err}"
    );
    let reglu: JinaBertConfig =
      serde_json::from_str(&BASE_EN.replace("\"geglu\"", "\"reglu\"")).unwrap();
    let err = reglu.ensure_supported().unwrap_err();
    assert!(
      matches!(err, CanddingError::UnsupportedArchitecture(ref m) if m.contains("reglu")),
      "{err}"
    );
  }
}
