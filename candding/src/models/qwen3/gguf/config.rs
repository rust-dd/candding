use super::super::Qwen3Config;
use crate::error::CanddingError;
use crate::error::Result;
use crate::layers::activation::Activation;
use crate::weights::gguf::Gguf;

pub(super) fn read(file: &Gguf) -> Result<Qwen3Config> {
  let architecture = file.value("general.architecture")?.to_string()?;
  if architecture != "qwen3" {
    return Err(CanddingError::UnsupportedArchitecture(format!(
      "GGUF {architecture}"
    )));
  }
  let integer = |key| {
    file
      .value(&format!("qwen3.{key}"))?
      .to_u32()
      .map(|n| n as usize)
  };
  let float = |key| file.value(&format!("qwen3.{key}"))?.to_f32().map(f64::from);
  if integer("pooling_type")? != 3 {
    return Err(CanddingError::UnsupportedPooling(
      "Qwen3 GGUF requires last-token pooling".into(),
    ));
  }
  if file.value("general.file_type")?.to_u32()? != 7 {
    return Err(CanddingError::UnsupportedArchitecture(
      "Qwen3 GGUF requires Q8_0 weights".into(),
    ));
  }
  let heads = integer("attention.head_count")?;
  let kv_heads = integer("attention.head_count_kv")?;
  let head_dim = integer("attention.key_length")?;
  if kv_heads == 0
    || heads == 0
    || !heads.is_multiple_of(kv_heads)
    || head_dim == 0
    || !head_dim.is_multiple_of(2)
    || integer("attention.value_length")? != head_dim
  {
    return Err(CanddingError::UnsupportedArchitecture(
      "invalid Qwen3 GGUF attention geometry".into(),
    ));
  }
  Ok(Qwen3Config {
    vocab_size: file.value("tokenizer.ggml.tokens")?.to_vec()?.len(),
    hidden_size: integer("embedding_length")?,
    intermediate_size: integer("feed_forward_length")?,
    max_position_embeddings: integer("context_length")?,
    num_hidden_layers: integer("block_count")?,
    num_attention_heads: heads,
    num_key_value_heads: kv_heads,
    head_dim,
    rope_theta: float("rope.freq_base")?,
    rms_norm_eps: float("attention.layer_norm_rms_epsilon")?,
    hidden_act: Activation::Silu,
    attention_bias: false,
    use_sliding_window: false,
    is_causal: true,
    tie_word_embeddings: false,
  })
}
