use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Linear;
use candle_nn::VarBuilder;
use candle_nn::linear;

use super::attention::XlmRobertaFlashAttention;
use super::config::XlmRobertaFlashConfig;
use crate::error::Result;
use crate::layers::activation::Activation;
use crate::layers::layer_norm::LayerNorm;
use crate::layers::mask::AttentionMask;
use crate::layers::rope::RotaryEmbedding;

/// **Post-norm**, `LayerNorm(x + Sublayer(x))` after both attention and the feed-forward — not the pre-norm
/// arrangement this milestone's own brief describes. That claim traces to `block.py`'s `Block.__init__`, whose
/// *default* parameter is `prenorm=True`; the block this checkpoint's own `config.json` actually builds is a
/// different thing. `modeling_xlm_roberta.py`'s `create_block` — the function `XLMRobertaEncoder.__init__` calls
/// for every layer, unconditionally, with no config field selecting otherwise — constructs `Block(...,
/// prenorm=False, ...)`, and `block.py`'s own docstring names what that is in its own words: "For prenorm=False,
/// this Block has the same structure as a regular postnorm Transformer block: MHA -> Dropout -> Add -> LN -> MLP
/// -> Dropout -> Add -> LN." Reading `Block.forward`'s `prenorm=False` branch confirms it line for line: the
/// mixer and the MLP both run on the block's raw, unnormalized input, and each of `norm1`/`norm2` is applied only
/// after its sublayer's output is added back to the residual — the same arrangement `models::bert::BertLayer`
/// already implements, just with a fused-QKV attention swapped in for BERT's own three-matrix one. That attention
/// rotates the query and the key under `PositionScheme::Rotary` alone; under `PositionScheme::Absolute` the
/// embeddings add the positions and nothing here rotates. The checkpoint's own tensor inventory corroborates this
/// independently: a genuinely pre-norm stack needs one more LayerNorm after the last block to normalize the
/// otherwise-raw final residual, and this checkpoint's safetensors header carries none beyond each layer's own
/// `norm1`/`norm2` and the one embedding `emb_ln` — there is no `roberta.encoder.norm` or equivalent for a final norm
/// to be.
/// `test::blocks_are_post_norm_so_the_final_output_is_exactly_normalized` pins this with a case pre-norm would fail.
pub struct XlmRobertaFlashLayer {
  attention: XlmRobertaFlashAttention,
  norm1: LayerNorm,
  fc1: Linear,
  activation: Activation,
  fc2: Linear,
  norm2: LayerNorm,
}

impl XlmRobertaFlashLayer {
  /// `vb` is scoped to one layer, e.g. `encoder.layers.{i}`. The feed-forward is `mlp.fc1`/`mlp.fc2`, a plain
  /// two-layer network with a bias on both and no gate tensor (`mlp.py`'s own `Mlp`: `fc2(activation(fc1(x)))`),
  /// unlike `layers::mlp::GatedMlp`'s `down(act(gate(x)) * up(x))` — reading the tensor names rather than
  /// assuming either shape is what rules a gated MLP out here, since `mlp.fc1`/`mlp.fc2` name only two matrices.
  pub fn load(config: &XlmRobertaFlashConfig, vb: VarBuilder) -> Result<Self> {
    Ok(Self {
      attention: XlmRobertaFlashAttention::load(config, vb.pp("mixer"))?,
      norm1: LayerNorm::load(vb.pp("norm1"), config.hidden_size, config.layer_norm_eps)?,
      fc1: linear(
        config.hidden_size,
        config.intermediate_size,
        vb.pp("mlp.fc1"),
      )?,
      activation: config.hidden_act,
      fc2: linear(
        config.intermediate_size,
        config.hidden_size,
        vb.pp("mlp.fc2"),
      )?,
      norm2: LayerNorm::load(vb.pp("norm2"), config.hidden_size, config.layer_norm_eps)?,
    })
  }

  pub fn forward(
    &self,
    hidden: &Tensor,
    mask: &AttentionMask,
    rope: Option<&RotaryEmbedding>,
  ) -> Result<Tensor> {
    let attended = self.attention.forward(hidden, mask, rope)?;
    let hidden = self.norm1.forward(&(attended + hidden)?)?;
    let inner = self.activation.forward(&self.fc1.forward(&hidden)?)?;
    let mlp_out = self.fc2.forward(&inner)?;
    Ok(self.norm2.forward(&(mlp_out + hidden)?)?)
  }
}
