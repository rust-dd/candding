use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Linear;
use candle_nn::VarBuilder;
use candle_nn::linear;

use super::config::JinaBertConfig;
use super::variant::Variant;
use crate::error::Result;
use crate::layers::attention::scaled_dot_product;
use crate::layers::layer_norm::LayerNorm;
use crate::layers::mask::AttentionMask;

/// One of the two QK norms, read only where the header carried its marker. A shape that has no such tensor must
/// not request one: `VarBuilder::get` would create it rather than fail on the base-shape checkpoints, and an
/// all-ones weight with a zero bias is not the identity — it would renormalize every projection in the family.
fn optional_norm(
  present: bool,
  name: &str,
  hidden: usize,
  eps: f64,
  vb: &VarBuilder,
) -> Result<Option<LayerNorm>> {
  if !present {
    return Ok(None);
  }
  Ok(Some(LayerNorm::load(vb.pp(name), hidden, eps)?))
}

/// A projection and, where the shape has one, the norm that follows it at the full hidden width.
fn project(linear: &Linear, norm: Option<&LayerNorm>, hidden: &Tensor) -> Result<Tensor> {
  let projected = linear.forward(hidden)?;
  match norm {
    Some(norm) => Ok(norm.forward(&projected)?),
    None => Ok(projected),
  }
}

/// The attention tensor names are BERT's exactly — `self.{query,key,value}`, `output.dense`,
/// `output.LayerNorm` — and this is still the family's own block. It is the first time a family has matched BERT
/// on the name half of the Phase 2a precedent rule and still needed its own blocks, because the rule's second
/// clause decides it on the mechanism: a computed per-head term reaches every score, two of the six checkpoints
/// normalize the query and key projections, and `BertAttention` takes a `&BertConfig` this family never builds.
/// The name half is now known not to be sufficient evidence in either direction.
pub struct JinaBertAttention {
  query: Linear,
  key: Linear,
  value: Linear,
  output: Linear,
  /// `base-es` and `base-code` only, and `None` for the base shape rather than an identity norm.
  norm_q: Option<LayerNorm>,
  norm_k: Option<LayerNorm>,
  layer_norm: LayerNorm,
  num_heads: usize,
  head_dim: usize,
}

impl JinaBertAttention {
  /// `vb` is `encoder.layer.{i}.attention`. `variant` is the second parameter rather than a field of the config
  /// because no field of `config.json` carries it: the QK norms are read from the safetensors header. Taking it
  /// here also makes a caller that forgot the block shape a compile error rather than a silent base-shape load.
  pub fn load(config: &JinaBertConfig, variant: Variant, vb: VarBuilder) -> Result<Self> {
    let hidden = config.hidden_size;
    let eps = config.layer_norm_eps;
    Ok(Self {
      query: linear(hidden, hidden, vb.pp("self.query"))?,
      key: linear(hidden, hidden, vb.pp("self.key"))?,
      value: linear(hidden, hidden, vb.pp("self.value"))?,
      output: linear(hidden, hidden, vb.pp("output.dense"))?,
      norm_q: optional_norm(variant.qk_norm, "self.layer_norm_q", hidden, eps, &vb)?,
      norm_k: optional_norm(variant.qk_norm, "self.layer_norm_k", hidden, eps, &vb)?,
      layer_norm: LayerNorm::load(vb.pp("output.LayerNorm"), hidden, eps)?,
      num_heads: config.num_attention_heads,
      head_dim: config.head_dim(),
    })
  }

  /// `layer_norm_q(self.query(hidden_states))`, which `JinaBertSelfAttention` computes before it calls
  /// `transpose_for_scores`: the normalization runs over the whole 768-wide projection and not over each 64-wide
  /// head.
  pub(super) fn projected_q(&self, hidden: &Tensor) -> Result<Tensor> {
    project(&self.query, self.norm_q.as_ref(), hidden)
  }

  /// The key's own norm, at the same width and from the same marker as the query's.
  pub(super) fn projected_k(&self, hidden: &Tensor) -> Result<Tensor> {
    project(&self.key, self.norm_k.as_ref(), hidden)
  }

  /// The value projection is **not** normalized in either variant shape: `JinaBertSelfAttention` wraps only the
  /// query and the key, and normalizing the value too would be a silent third reading.
  ///
  /// `mask` was built once per forward by the model and already carries ALiBi. `scaled_dot_product` adds it after
  /// the scale on both paths, which is where `JinaBertSelfAttention` adds it: the fused path hands
  /// `attention_mask + bias` to `scaled_dot_product_attention`, which pre-scales the queries, and the fallback
  /// path divides by `sqrt(head_dim)` and then adds. Adding it before the scale instead divides every bias value
  /// by `sqrt(head_dim)` along with the scores, which at a head size of 64 shrinks it eightfold and costs a
  /// measured minimum cosine of 0.9461 on `small-en` and 0.9569 on `base-en`.
  pub fn forward(&self, hidden: &Tensor, mask: &AttentionMask) -> Result<Tensor> {
    let (batch, seq, _) = hidden.dims3()?;
    let split = |xs: Tensor| -> Result<Tensor> {
      Ok(
        xs.reshape((batch, seq, self.num_heads, self.head_dim))?
          .transpose(1, 2)?
          .contiguous()?,
      )
    };
    let q = split(self.projected_q(hidden)?)?;
    let k = split(self.projected_k(hidden)?)?;
    let v = split(self.value.forward(hidden)?)?;
    let scale = 1.0 / (self.head_dim as f64).sqrt();
    let context = scaled_dot_product(&q, &k, &v, mask, scale)?
      .transpose(1, 2)?
      .reshape((batch, seq, self.num_heads * self.head_dim))?;
    let projected = self.output.forward(&context)?;
    Ok(self.layer_norm.forward(&(projected + hidden)?)?)
  }
}

#[cfg(test)]
mod tests {
  use candle_core::DType;
  use candle_core::Device;
  use candle_nn::VarMap;

  use super::*;

  /// `JinaBertSelfAttention` computes `layer_norm_q(self.query(hidden_states))` and only then calls
  /// `transpose_for_scores`, so the normalization runs over the full hidden width and not over each head. This
  /// pins that placement by value: with an identity query projection, a unit norm weight and a zero bias, the
  /// ramp `0..16` normalizes over the full width to a first half whose mean is -0.8677, while a per-head
  /// normalization leaves every head slice at mean exactly 0.
  ///
  /// Unlike the rest of this family's mistakes, the per-head reading is not a silent one, and both ways of
  /// writing it were tried. Moving the norm after the split leaves a 768-wide weight against a 64-wide slice,
  /// which `layers::layer_norm` refuses outright; building the norm at the head width instead moves the refusal
  /// to the load, where the checkpoint's `layer_norm_q.weight` is 768 and the request is 64. What this test adds
  /// over those two refusals is the value — it says which width is right rather than only that the two disagree —
  /// and it is also what fails, on a missing tensor, if the norm is never read at all.
  #[test]
  fn the_qk_norm_runs_over_the_full_hidden_width() {
    let config = JinaBertConfig {
      vocab_size: 32,
      hidden_size: 16,
      num_hidden_layers: 1,
      num_attention_heads: 2,
      intermediate_size: 32,
      type_vocab_size: 2,
      layer_norm_eps: 1e-12,
      max_position_embeddings: 8192,
      position_embedding_type: "alibi".to_string(),
      feed_forward_type: "geglu".to_string(),
    };
    let mut varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
    let attention = JinaBertAttention::load(
      &config,
      Variant {
        qk_norm: true,
        split_norms: false,
      },
      vb,
    )
    .unwrap();
    varmap
      .set_one(
        "self.query.weight",
        Tensor::eye(16, DType::F32, &Device::Cpu).unwrap(),
      )
      .unwrap();
    varmap
      .set_one(
        "self.query.bias",
        Tensor::zeros(16, DType::F32, &Device::Cpu).unwrap(),
      )
      .unwrap();
    varmap
      .set_one(
        "self.layer_norm_q.weight",
        Tensor::ones(16, DType::F32, &Device::Cpu).unwrap(),
      )
      .unwrap();
    varmap
      .set_one(
        "self.layer_norm_q.bias",
        Tensor::zeros(16, DType::F32, &Device::Cpu).unwrap(),
      )
      .unwrap();
    let ramp: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let hidden = Tensor::from_vec(ramp, (1, 1, 16), &Device::Cpu).unwrap();
    let row = attention
      .projected_q(&hidden)
      .unwrap()
      .flatten_all()
      .unwrap()
      .to_vec1::<f32>()
      .unwrap();
    let first_half: f32 = row[..8].iter().sum::<f32>() / 8.0;
    assert!(
      (first_half + 0.8677).abs() < 1e-3,
      "the first half's mean is {first_half}; a per-head normalization would make it exactly 0"
    );
  }
}
