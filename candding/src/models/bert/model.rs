use candle_core::Tensor;
use candle_nn::VarBuilder;

use super::config::BertConfig;
use super::embeddings::BertEmbeddings;
use super::layer::BertLayer;
use crate::error::Result;
use crate::layers::mask::AttentionMask;
use crate::models::Encoder;
use crate::models::EncoderInput;

pub struct BertModel {
  embeddings: BertEmbeddings,
  layers: Vec<BertLayer>,
  config: BertConfig,
}

impl BertModel {
  /// Accepts checkpoints with or without the `bert.` prefix.
  pub fn load(config: BertConfig, vb: VarBuilder) -> Result<Self> {
    let vb = if vb.contains_tensor("embeddings.word_embeddings.weight") {
      vb
    } else {
      vb.pp("bert")
    };
    let embeddings = BertEmbeddings::load(&config, vb.pp("embeddings"))?;
    let layers = (0..config.num_hidden_layers)
      .map(|i| BertLayer::load(&config, vb.pp(format!("encoder.layer.{i}"))))
      .collect::<Result<Vec<_>>>()?;
    Ok(Self {
      embeddings,
      layers,
      config,
    })
  }

  /// `(vocab, hidden)`: the token embedding table this encoder loaded, exposed so a tied sparse head
  /// (`SpladeSparse`) can read the same tensor instead of loading a second copy of it from the checkpoint's own
  /// `VarBuilder` — at `prithivida/Splade_PP_en_v1`'s own vocabulary that second copy was 89 MiB in F32.
  pub(crate) fn embed_tokens(&self) -> &Tensor {
    self.embeddings.word_embeddings()
  }
}

impl Encoder for BertModel {
  fn forward(&self, input: &EncoderInput) -> Result<Tensor> {
    let mut hidden = self
      .embeddings
      .forward(input.input_ids, input.token_type_ids)?;
    let mask = AttentionMask::padding(
      input.attention_mask,
      input.lengths,
      self.config.num_attention_heads,
      self.config.head_dim(),
      hidden.dtype(),
    )?;
    for layer in &self.layers {
      hidden = layer.forward(&hidden, &mask)?;
    }
    Ok(hidden)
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
  use crate::layers::activation::Activation;

  fn tiny_config() -> BertConfig {
    BertConfig {
      vocab_size: 32,
      hidden_size: 16,
      num_hidden_layers: 2,
      num_attention_heads: 2,
      intermediate_size: 32,
      hidden_act: Activation::Gelu,
      max_position_embeddings: 16,
      type_vocab_size: 2,
      layer_norm_eps: 1e-12,
    }
  }

  /// Randomly initialised weights are enough for shape and masking invariants.
  fn tiny_model() -> BertModel {
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
    BertModel::load(tiny_config(), vb).unwrap()
  }

  fn run(model: &BertModel, rows: &[Vec<u32>]) -> Vec<Vec<Vec<f32>>> {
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
    let model = tiny_model();
    let out = run(&model, &[vec![2, 5, 7, 3]]);
    assert_eq!((out.len(), out[0].len(), out[0][0].len()), (1, 4, 16));
    assert_eq!(model.hidden_size(), 16);
    assert_eq!(model.max_position_embeddings(), 16);
  }

  #[test]
  fn padding_does_not_change_real_tokens() {
    let model = tiny_model();
    let alone = run(&model, &[vec![2, 9, 3]]);
    let batched = run(&model, &[vec![2, 5, 7, 8, 3], vec![2, 9, 3]]);
    for (pos, token) in alone[0].iter().enumerate() {
      for (a, b) in token.iter().zip(&batched[1][pos]) {
        assert!((a - b).abs() < 1e-5, "position {pos}: {a} vs {b}");
      }
    }
  }
}
