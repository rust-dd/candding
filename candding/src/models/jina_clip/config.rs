use serde::Deserialize;

use crate::CanddingError;
use crate::Result;
use crate::models::jina_bert::JinaBertConfig;

#[derive(Deserialize)]
pub(super) struct Config {
  pub(super) projection_dim: usize,
  add_projections: bool,
  pub(super) text_config: TextConfig,
  pub(super) vision_config: VisionConfig,
}

impl Config {
  pub(super) fn parse(json: &str) -> Result<Self> {
    let c: Self = serde_json::from_str(json)?;
    if c.add_projections
      || c.text_config.hf_model_name_or_path != "jinaai/jina-bert-flash-implementation"
    {
      return Err(CanddingError::UnsupportedArchitecture(
        "expected Jina CLIP v1 with the JinaBERT flash backbone and identity projections".into(),
      ));
    }
    Ok(c)
  }
}

#[derive(Deserialize)]
pub(super) struct TextConfig {
  hf_model_name_or_path: String,
  embed_dim: usize,
  pooler_type: String,
  proj_type: Option<String>,
  #[serde(default)]
  hf_model_config_kwargs: serde_json::Map<String, serde_json::Value>,
}

impl TextConfig {
  pub(super) fn backbone(&self, projection_dim: usize) -> Result<JinaBertConfig> {
    // The v1 config names an external architecture. Its published config supplies these dimensions.
    if self.embed_dim != 768
      || projection_dim != self.embed_dim
      || self.pooler_type != "mean_pooler"
      || self.proj_type.is_some()
      || self
        .hf_model_config_kwargs
        .keys()
        .any(|k| k != "use_flash_attn")
    {
      return Err(CanddingError::UnsupportedArchitecture(
        "expected the unprojected 768-dimensional mean-pooled Jina CLIP v1 text tower".into(),
      ));
    }
    Ok(JinaBertConfig {
      vocab_size: 30528,
      hidden_size: 768,
      num_hidden_layers: 12,
      num_attention_heads: 12,
      intermediate_size: 3072,
      type_vocab_size: 2,
      layer_norm_eps: 1e-12,
      max_position_embeddings: 8192,
      position_embedding_type: "alibi".into(),
      feed_forward_type: "geglu".into(),
    })
  }
}

#[derive(Deserialize)]
pub(super) struct VisionConfig {
  pub(super) width: usize,
  pub(super) head_width: usize,
  pub(super) image_size: usize,
  pub(super) patch_size: usize,
  pub(super) layers: usize,
  pub(super) mlp_ratio: f64,
  pub(super) pt_hw_seq_len: usize,
  pub(super) intp_freq: bool,
  embed_dim: usize,
  qkv_bias: bool,
  rope_embeddings: bool,
  subln: bool,
  naive_swiglu: bool,
  post_norm: bool,
  ls_init_value: Option<f64>,
  proj_type: Option<String>,
}

impl VisionConfig {
  pub(super) fn num_positions(&self, projection_dim: usize) -> Result<usize> {
    if self.width == 0
      || self.head_width == 0
      || !self.head_width.is_multiple_of(4)
      || !self.width.is_multiple_of(self.head_width)
      || self.embed_dim != self.width
      || projection_dim != self.width
      || !self.mlp_ratio.is_finite()
      || self.intermediate_size() == 0
      || !self.qkv_bias
      || !self.rope_embeddings
      || !self.subln
      || !self.naive_swiglu
      || self.post_norm
      || self.ls_init_value.is_some()
      || self.proj_type.is_some()
    {
      return Err(CanddingError::UnsupportedArchitecture(
        "expected the Jina CLIP v1 EVA-02 vision tower with rotary attention and SwiGLU".into(),
      ));
    }
    let side = self.image_size.checked_div(self.patch_size).unwrap_or(0);
    if side == 0 || self.pt_hw_seq_len == 0 || (!self.intp_freq && side != self.pt_hw_seq_len) {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "incompatible Jina CLIP patch grid {side} and rotary grid {}",
        self.pt_hw_seq_len
      )));
    }
    side
      .checked_mul(side)
      .and_then(|n| n.checked_add(1))
      .ok_or_else(|| {
        CanddingError::UnsupportedArchitecture(
          "Jina CLIP patch grid exceeds addressable size".into(),
        )
      })
  }

  pub(super) fn intermediate_size(&self) -> usize {
    (self.width as f64 * self.mlp_ratio) as usize
  }
}
