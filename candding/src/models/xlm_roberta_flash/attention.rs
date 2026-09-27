use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Linear;
use candle_nn::VarBuilder;
use candle_nn::linear;

use super::config::XlmRobertaFlashConfig;
use crate::error::Result;
use crate::layers::attention::scaled_dot_product;
use crate::layers::attention::split_fused_qkv;
use crate::layers::mask::AttentionMask;
use crate::layers::rope::RotaryEmbedding;

/// Multi-head attention over one fused `Wqkv` projection (with bias, unlike `models::nomic_bert`'s bias-free
/// one), split into query, key and value; under the rotary scheme, rotary embeddings applied to `q` and `k` before
/// the scaled dot-product.
pub struct XlmRobertaFlashAttention {
  q: Linear,
  k: Linear,
  v: Linear,
  out: Linear,
  heads: usize,
  head_dim: usize,
  scale: f64,
}

impl XlmRobertaFlashAttention {
  /// `vb` is already scoped to one layer's `mixer`. `Wqkv.weight` is `(3 * hidden, hidden)` and `Wqkv.bias` is
  /// `(3 * hidden,)`; both are read directly rather than through `candle_nn::linear`, because the fused tensor
  /// this family publishes has to be split before it is usable as three projections at all, and reading the raw
  /// tensors avoids building a throwaway `Linear` around a matrix nothing ever calls whole. The init hints match
  /// `candle_nn::linear`'s own (Kaiming for the weight, a small uniform range for the bias) rather than
  /// `VarBuilder::get`'s hint-less default of `Init::Const(0.)`: a real, safetensors-backed load ignores the hint
  /// entirely (`weights::var_builder`'s backend reads the file's own tensor regardless of it), but a `VarMap`-backed
  /// one — every unit test in this family — does not, and a hint-less `get` would silently hand every such test an
  /// all-zero, degenerate attention. Verified directly, not only reasoned about in the abstract: reverting to a
  /// hint-less `get` here makes `model::tests::rotary::rotary_positions_make_an_identical_token_diverge_by_
  /// position` fail — a zeroed `Wqkv` makes every position's attention output identical regardless of what the
  /// rotary rotation computes, so nothing left in the forward pass reads position at all — while `model::tests::
  /// fused_qkv`'s own test stays green either way, since it overwrites `Wqkv` by hand before ever calling
  /// `forward`.
  ///
  /// The split itself is `layers::attention::split_fused_qkv`, the same helper `models::nomic_bert` already
  /// uses for its own bias-free `Wqkv`: rows `0..hidden` are query, `hidden..2*hidden` key, `2*hidden..3*hidden`
  /// value — confirmed for this family from the reference's own runtime code
  /// (`mha.py`'s `MHA.forward`: `rearrange(qkv, "... (three h d) -> ... three h d", three=3, d=head_dim)` on the
  /// fused projection's output, which groups output columns `0..hidden`/`hidden..2*hidden`/`2*hidden..3*hidden`
  /// into query/key/value in that order, `three` outermost — matching `Wqkv.weight`'s row blocks one for one)
  /// rather than assumed from the tensor name alone. `test::the_fused_qkv_projection_splits_in_query_key_value_row_order`
  /// pins the same order with a case a swapped one would fail.
  pub fn load(config: &XlmRobertaFlashConfig, vb: VarBuilder) -> Result<Self> {
    let hidden = config.hidden_size;
    let wqkv = vb.pp("Wqkv");
    let bound = 1.0 / (hidden as f64).sqrt();
    let bias_init = candle_nn::Init::Uniform {
      lo: -bound,
      up: bound,
    };
    let fused_weight = wqkv.get_with_hints(
      (3 * hidden, hidden),
      "weight",
      candle_nn::init::DEFAULT_KAIMING_NORMAL,
    )?;
    let fused_bias = wqkv.get_with_hints(3 * hidden, "bias", bias_init)?;
    let (qw, kw, vw) = split_fused_qkv(&fused_weight, hidden)?;
    let (qb, kb, vbias) = split_fused_qkv(&fused_bias, hidden)?;
    Ok(Self {
      q: Linear::new(qw, Some(qb)),
      k: Linear::new(kw, Some(kb)),
      v: Linear::new(vw, Some(vbias)),
      out: linear(hidden, hidden, vb.pp("out_proj"))?,
      heads: config.num_attention_heads,
      head_dim: config.head_dim(),
      scale: 1.0 / (config.head_dim() as f64).sqrt(),
    })
  }

  /// `hidden` is `(batch, seq, hidden)`: projects to query/key/value, splits into heads, rotates the query and
  /// key when `rope` is the rotary scheme's table, runs scaled dot-product attention, merges the heads back and
  /// projects out. Rotary positions are `0..seq` for every row, which right padding keeps true
  /// (`layers::rope::RotaryEmbedding::apply`'s own contract) and which matches the reference: nothing in `mha.py`'s
  /// call into its own `RotaryEmbedding` reads an attention mask or a padding-aware offset, only the tensor's own
  /// sequence axis. Under the absolute scheme `rope` is `None`: the positions were added to the embeddings.
  pub fn forward(
    &self,
    hidden: &Tensor,
    mask: &AttentionMask,
    rope: Option<&RotaryEmbedding>,
  ) -> Result<Tensor> {
    let (batch, seq, _) = hidden.dims3()?;
    let split = |xs: Tensor| -> Result<Tensor> {
      Ok(
        xs.reshape((batch, seq, self.heads, self.head_dim))?
          .transpose(1, 2)?
          .contiguous()?,
      )
    };
    let q = split(self.q.forward(hidden)?)?;
    let k = split(self.k.forward(hidden)?)?;
    let v = split(self.v.forward(hidden)?)?;
    let (q, k) = match rope {
      Some(rope) => rope.apply(&q, &k)?,
      None => (q, k),
    };
    let context = scaled_dot_product(&q, &k, &v, mask, self.scale)?
      .transpose(1, 2)?
      .reshape((batch, seq, self.heads * self.head_dim))?;
    Ok(self.out.forward(&context)?)
  }
}
