use serde::Deserialize;

use crate::error::CanddingError;
use crate::error::Result;

/// `NomicBertConfig.__init__`'s fields as `nomic-ai/nomic-embed-text-v1`, `-v1.5` and
/// `Snowflake/snowflake-arctic-embed-m-long` publish them, restricted to what this family's load and its
/// `ensure_supported` checks read. `serde` ignores `hidden_size`, `num_attention_heads`, `num_hidden_layers`,
/// `intermediate_size` and `hidden_act` — the BertConfig-shaped aliases `v1` and `v1.5`'s own `config.json` files
/// also carry for `AutoConfig` compatibility, which Snowflake's does not — along with `pad_vocab_size_multiple`,
/// `auto_map`, `torch_dtype`, `use_flash_attn`, `fused_bias_fc` and the dropout probabilities; none of them change
/// what candding loads or computes.
#[derive(Clone, Debug, Deserialize)]
pub struct NomicBertConfig {
  pub n_embd: usize,
  pub n_head: usize,
  pub n_layer: usize,
  pub n_inner: usize,
  pub activation_function: String,
  pub qkv_proj_bias: bool,
  pub mlp_fc1_bias: bool,
  pub mlp_fc2_bias: bool,
  pub prenorm: bool,
  pub causal: bool,
  pub rotary_emb_interleaved: bool,
  /// Absent from all three catalogued `config.json` files. The reference constructor's own default is `false`,
  /// which is also the only value any of the three would carry if they declared it at all.
  #[serde(default)]
  pub norm_mlp: bool,
  pub type_vocab_size: usize,
  pub vocab_size: usize,
  /// Absent for the Snowflake checkpoint; `0` for the other two.
  #[serde(default)]
  pub pad_token_id: Option<u32>,
  pub layer_norm_epsilon: f64,
  pub rotary_emb_fraction: f64,
  /// No default: the crate's other rotary families do not agree on one either — Qwen3 and Gemma3's global layers
  /// default to 1000000, Gemma3's local sliding-window layers to 10000 — and none of those is this family's own
  /// 1000, so a defaulted field here would be guessing at a value nothing else in the crate shares.
  pub rotary_emb_base: f64,
  /// A separate knob from `rotary_scaling_factor` below; all three catalogued checkpoints leave it `null`.
  #[serde(default)]
  pub rotary_emb_scale_base: Option<f64>,
  /// The dynamic-NTK factor: `2` for `v1` and the Snowflake checkpoint, `null` for `v1.5`, which runs the plain,
  /// unscaled rotary base at every length instead.
  #[serde(default)]
  pub rotary_scaling_factor: Option<f64>,
  /// `NomicBertConfig.__init__`'s own default, read by two of the three checkpoints and used as-is by the third
  /// (`v1`), which omits the field entirely.
  #[serde(default = "default_max_trained_positions")]
  pub max_trained_positions: usize,
  /// Absent for the Snowflake checkpoint.
  #[serde(default)]
  pub max_position_embeddings: Option<usize>,
}

/// `NomicBertConfig.__init__`'s own default when `max_trained_positions` is absent from `config.json`.
fn default_max_trained_positions() -> usize {
  2048
}

impl NomicBertConfig {
  pub fn head_dim(&self) -> usize {
    self.n_embd / self.n_head
  }

  /// `None` for a `null` (or absent) `rotary_scaling_factor` — `v1.5`'s case, which runs the plain, unscaled
  /// rotary base at every length rather than the dynamic-NTK adjustment the other two apply past their trained
  /// range.
  pub fn scaling_factor(&self) -> Option<f64> {
    self.rotary_scaling_factor
  }

  /// Ten checks, in the order below: an activation, a norm placement, a causality flag, how much of the head
  /// rotary embeddings cover, their interleaving, three bias flags, an alternate rotary scale base, and where the
  /// mlp's own norm sits. Every one of the three catalogued checkpoints passes all ten, so a failure here means a
  /// checkpoint this family's load would otherwise read into the wrong tensors or apply the wrong arithmetic to.
  pub fn ensure_supported(&self) -> Result<()> {
    if self.activation_function != "swiglu" {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "nomic_bert: activation_function {:?} is not supported; this family reads swiglu checkpoints",
        self.activation_function
      )));
    }
    if self.prenorm {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "nomic_bert: prenorm {} is not supported; the three catalogued checkpoints are post-norm, normalizing \
         after each residual add",
        self.prenorm
      )));
    }
    if self.causal {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "nomic_bert: causal {} is not supported; the three catalogued checkpoints are bidirectional encoders",
        self.causal
      )));
    }
    if self.rotary_emb_fraction != 1.0 {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "nomic_bert: rotary_emb_fraction {} is not supported; the three catalogued checkpoints rotate the full \
         head dimension",
        self.rotary_emb_fraction
      )));
    }
    if self.rotary_emb_interleaved {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "nomic_bert: rotary_emb_interleaved {} is not supported; the three catalogued checkpoints rotate halves \
         rather than interleaved pairs",
        self.rotary_emb_interleaved
      )));
    }
    if self.qkv_proj_bias {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "nomic_bert: qkv_proj_bias {} is not supported; the three catalogued checkpoints carry no bias on the \
         fused Wqkv projection",
        self.qkv_proj_bias
      )));
    }
    if self.mlp_fc1_bias {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "nomic_bert: mlp_fc1_bias {} is not supported; the three catalogued checkpoints carry no bias on fc11 or \
         fc12",
        self.mlp_fc1_bias
      )));
    }
    if self.mlp_fc2_bias {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "nomic_bert: mlp_fc2_bias {} is not supported; the down projection is loaded without a bias",
        self.mlp_fc2_bias
      )));
    }
    if let Some(scale_base) = self.rotary_emb_scale_base {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "nomic_bert: rotary_emb_scale_base {scale_base} is not supported; the three catalogued checkpoints leave \
         this null"
      )));
    }
    if self.norm_mlp {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "nomic_bert: norm_mlp {} is not supported; the three catalogued checkpoints apply exactly one norm \
         around the mlp",
        self.norm_mlp
      )));
    }
    Ok(())
  }
}

#[cfg(test)]
pub(crate) mod tests;
