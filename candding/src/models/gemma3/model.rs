use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Embedding;
use candle_nn::VarBuilder;
use candle_nn::embedding;

use super::config::Gemma3Config;
use super::layer::Gemma3Layer;
use super::layer::LayerContext;
use crate::error::CanddingError;
use crate::error::Result;
use crate::layers::activation::Activation;
use crate::layers::mask::AttentionMask;
use crate::layers::rms_norm::RmsNorm;
use crate::layers::rms_norm::RmsNormStyle;
use crate::layers::rope::RotaryEmbedding;
use crate::models::Encoder;
use crate::models::EncoderInput;

pub struct Gemma3Model {
  embed_tokens: Embedding,
  /// `sqrt(hidden_size)` in the model dtype, the rounding transformers applies too.
  embed_scale: Tensor,
  layers: Vec<Gemma3Layer>,
  norm: RmsNorm,
  rope_local: RotaryEmbedding,
  rope_global: RotaryEmbedding,
  config: Gemma3Config,
}

/// Manual because `RmsNorm`, `RotaryEmbedding` and `Gemma3Layer` don't derive `Debug`; tests need it for `unwrap_err`.
impl std::fmt::Debug for Gemma3Model {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("Gemma3Model").finish_non_exhaustive()
  }
}

impl Gemma3Model {
  /// Accepts the bare tensor names of the EmbeddingGemma checkpoint and the `model.` prefix of a full Gemma3 LM.
  pub fn load(config: Gemma3Config, vb: VarBuilder) -> Result<Self> {
    if !config.use_bidirectional_attention {
      return Err(CanddingError::UnsupportedArchitecture(
        "gemma3_text without bidirectional attention".to_string(),
      ));
    }
    if config.attn_logit_softcapping.is_some() {
      return Err(CanddingError::UnsupportedArchitecture(
        "gemma3_text with attention logit softcapping".to_string(),
      ));
    }
    if config.hidden_activation != Activation::GeluPytorchTanh {
      return Err(CanddingError::UnsupportedArchitecture(format!(
        "gemma3_text with hidden_activation {:?}",
        config.hidden_activation
      )));
    }
    if config.attention_bias {
      return Err(CanddingError::UnsupportedArchitecture(
        "gemma3_text with attention bias".to_string(),
      ));
    }
    let vb = if vb.contains_tensor("embed_tokens.weight") {
      vb
    } else {
      vb.pp("model")
    };
    let embed_tokens = embedding(config.vocab_size, config.hidden_size, vb.pp("embed_tokens"))?;
    let embed_scale =
      Tensor::new((config.hidden_size as f64).sqrt() as f32, vb.device())?.to_dtype(vb.dtype())?;
    let layers = config
      .layer_types()
      .into_iter()
      .enumerate()
      .map(|(i, layer_type)| Gemma3Layer::load(&config, layer_type, vb.pp(format!("layers.{i}"))))
      .collect::<Result<Vec<_>>>()?;
    let norm = RmsNorm::load(
      vb.pp("norm"),
      config.hidden_size,
      config.rms_norm_eps,
      RmsNormStyle::OnePlusScale,
    )?;
    let rope_local = RotaryEmbedding::new(
      config.head_dim,
      config.max_position_embeddings,
      config.rope_local_base_freq,
      vb.dtype(),
      vb.device(),
    )?;
    let rope_global = RotaryEmbedding::new(
      config.head_dim,
      config.max_position_embeddings,
      config.rope_theta,
      vb.dtype(),
      vb.device(),
    )?;
    Ok(Self {
      embed_tokens,
      embed_scale,
      layers,
      norm,
      rope_local,
      rope_global,
      config,
    })
  }
}

impl Encoder for Gemma3Model {
  /// Bidirectional attention needs the padding mask on every layer; sliding layers add the window on top.
  fn forward(&self, input: &EncoderInput) -> Result<Tensor> {
    let mut hidden = self
      .embed_tokens
      .forward(input.input_ids)?
      .broadcast_mul(&self.embed_scale)?;
    let heads = self.config.num_attention_heads;
    let mask_global =
      AttentionMask::padding(input.attention_mask, input.lengths, heads, hidden.dtype())?;
    let mask_local = AttentionMask::sliding(
      input.attention_mask,
      input.lengths,
      self.config.sliding_window,
      heads,
      hidden.dtype(),
    )?;
    let ctx = LayerContext {
      rope_local: &self.rope_local,
      rope_global: &self.rope_global,
      mask_local: &mask_local,
      mask_global: &mask_global,
    };
    for layer in &self.layers {
      hidden = layer.forward(&hidden, &ctx)?;
    }
    self.norm.forward(&hidden)
  }

  fn hidden_size(&self) -> usize {
    self.config.hidden_size
  }

  fn max_position_embeddings(&self) -> usize {
    self.config.max_position_embeddings
  }
}

#[cfg(test)]
mod tests {
  use candle_core::DType;
  use candle_core::Device;
  use candle_nn::VarMap;

  use super::*;
  use crate::error::CanddingError;
  use crate::layers::activation::Activation;
  use crate::models::gemma3::config::LayerType;

  fn tiny_config(layer_types: Vec<LayerType>) -> Gemma3Config {
    Gemma3Config {
      vocab_size: 32,
      hidden_size: 16,
      num_hidden_layers: layer_types.len(),
      num_attention_heads: 2,
      num_key_value_heads: 1,
      head_dim: 8,
      intermediate_size: 32,
      hidden_activation: Activation::GeluPytorchTanh,
      max_position_embeddings: 16,
      rms_norm_eps: 1e-6,
      rope_theta: 1_000_000.0,
      rope_local_base_freq: 10_000.0,
      sliding_window: 3,
      layer_types: Some(layer_types),
      sliding_window_pattern: None,
      query_pre_attn_scalar: 8.0,
      use_bidirectional_attention: true,
      attention_bias: false,
      attn_logit_softcapping: None,
    }
  }

  fn tiny_model(layer_types: Vec<LayerType>) -> Gemma3Model {
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
    Gemma3Model::load(tiny_config(layer_types), vb).unwrap()
  }

  fn run(model: &Gemma3Model, rows: &[Vec<u32>]) -> Vec<Vec<Vec<f32>>> {
    let seq = rows.iter().map(Vec::len).max().unwrap();
    let mut ids = Vec::new();
    let mut mask = Vec::new();
    for row in rows {
      ids.extend(
        row
          .iter()
          .copied()
          .chain(std::iter::repeat_n(0, seq - row.len())),
      );
      mask.extend(
        std::iter::repeat_n(1u32, row.len()).chain(std::iter::repeat_n(0, seq - row.len())),
      );
    }
    let input_ids = Tensor::from_vec(ids, (rows.len(), seq), &Device::Cpu).unwrap();
    let attention_mask = Tensor::from_vec(mask, (rows.len(), seq), &Device::Cpu).unwrap();
    let token_type_ids = input_ids.zeros_like().unwrap();
    let lengths: Vec<usize> = rows.iter().map(Vec::len).collect();
    let input = EncoderInput {
      input_ids: &input_ids,
      attention_mask: &attention_mask,
      token_type_ids: &token_type_ids,
      lengths: &lengths,
    };
    model.forward(&input).unwrap().to_vec3::<f32>().unwrap()
  }

  #[test]
  fn output_has_hidden_size_per_token() {
    let model = tiny_model(vec![LayerType::SlidingAttention, LayerType::FullAttention]);
    let out = run(&model, &[vec![2, 5, 7, 1]]);
    assert_eq!((out.len(), out[0].len(), out[0][0].len()), (1, 4, 16));
    assert_eq!(model.hidden_size(), 16);
    assert_eq!(model.max_position_embeddings(), 16);
  }

  #[test]
  fn right_padding_does_not_change_real_tokens() {
    let model = tiny_model(vec![LayerType::SlidingAttention, LayerType::FullAttention]);
    let alone = run(&model, &[vec![2, 9, 1]]);
    let batched = run(&model, &[vec![2, 5, 7, 8, 1], vec![2, 9, 1]]);
    for (pos, token) in alone[0].iter().enumerate() {
      for (a, b) in token.iter().zip(&batched[1][pos]) {
        assert!((a - b).abs() < 1e-5, "position {pos}: {a} vs {b}");
      }
    }
  }

  /// One sliding layer with window 3: position 0 cannot see position 4, a global layer can.
  #[test]
  fn the_window_hides_distant_tokens_from_sliding_layers_only() {
    let sliding = tiny_model(vec![LayerType::SlidingAttention]);
    let a = run(&sliding, &[vec![2, 5, 7, 8, 3]]);
    let b = run(&sliding, &[vec![2, 5, 7, 8, 9]]);
    for (x, y) in a[0][0].iter().zip(&b[0][0]) {
      assert!(
        (x - y).abs() < 1e-5,
        "position 0 must not see position 4 through a window of 3"
      );
    }
    let global = tiny_model(vec![LayerType::FullAttention]);
    let a = run(&global, &[vec![2, 5, 7, 8, 3]]);
    let b = run(&global, &[vec![2, 5, 7, 8, 9]]);
    assert!(
      a[0][0]
        .iter()
        .zip(&b[0][0])
        .any(|(x, y)| (x - y).abs() > 1e-5),
      "a global layer sees position 4 from position 0"
    );
  }

  #[test]
  fn layer_types_fall_back_to_the_pattern() {
    let mut config = tiny_config(vec![LayerType::SlidingAttention; 12]);
    config.layer_types = None;
    config.sliding_window_pattern = Some(6);
    let types = config.layer_types();
    assert_eq!(types.len(), 12);
    for (i, t) in types.iter().enumerate() {
      let expected = if (i + 1) % 6 == 0 {
        LayerType::FullAttention
      } else {
        LayerType::SlidingAttention
      };
      assert_eq!(*t, expected, "layer {i}");
    }
  }

  #[test]
  fn rejects_unsupported_variants() {
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
    let mut causal = tiny_config(vec![LayerType::FullAttention]);
    causal.use_bidirectional_attention = false;
    assert!(matches!(
      Gemma3Model::load(causal, vb.clone()).unwrap_err(),
      CanddingError::UnsupportedArchitecture(_)
    ));
    let mut capped = tiny_config(vec![LayerType::FullAttention]);
    capped.attn_logit_softcapping = Some(50.0);
    assert!(matches!(
      Gemma3Model::load(capped, vb.clone()).unwrap_err(),
      CanddingError::UnsupportedArchitecture(_)
    ));
    let mut gelu = tiny_config(vec![LayerType::FullAttention]);
    gelu.hidden_activation = Activation::Gelu;
    assert!(matches!(
      Gemma3Model::load(gelu, vb.clone()).unwrap_err(),
      CanddingError::UnsupportedArchitecture(_)
    ));
    let mut biased = tiny_config(vec![LayerType::FullAttention]);
    biased.attention_bias = true;
    assert!(matches!(
      Gemma3Model::load(biased, vb).unwrap_err(),
      CanddingError::UnsupportedArchitecture(_)
    ));
  }
}
