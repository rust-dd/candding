//! ColPali v1.3's merged PaliGemma checkpoint and learned per-token retrieval projection.

mod attention;
mod config;
mod gemma;
mod vision;

use candle_core::DType;
use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Linear;
use candle_nn::VarBuilder;
use candle_nn::linear;

use self::config::Config;
use self::gemma::Gemma;
use self::vision::SiglipVision;
use crate::Result;
use crate::models::EncoderInput;
use crate::models::multi_vector::l2_normalize_rows;
use crate::registry::Backend;

const RETRIEVAL_DIM: usize = 128;

pub struct ColPaliModel {
  vision: SiglipVision,
  text: Gemma,
  multimodal_projection: Linear,
  retrieval_projection: Linear,
  image_token: u32,
}

impl ColPaliModel {
  pub(crate) fn compute_dtype_for(backend: Backend, weights: DType) -> DType {
    match (backend, weights) {
      (Backend::Cpu, DType::F16) | (Backend::Metal, DType::F16 | DType::BF16) => DType::F32,
      _ => weights,
    }
  }

  /// Loads the full weights published as `vidore/colpali-v1.3-merged`.
  pub fn load(config_json: &str, vb: VarBuilder) -> Result<Self> {
    let compute = Self::compute_dtype_for(Backend::of(vb.device()), vb.dtype());
    Self::load_with_compute_dtype(config_json, vb, compute)
  }

  /// With separate storage and compute dtypes, Gemma casts the selected embedding rows and one
  /// projection matrix at a time. SigLIP, the image and retrieval projections, and Gemma activations
  /// use `compute_dtype`.
  pub fn load_with_compute_dtype(
    config_json: &str,
    vb: VarBuilder,
    compute_dtype: DType,
  ) -> Result<Self> {
    let config = Config::parse(config_json)?;
    let language = vb.pp("model.language_model.model");
    let vb = vb.set_dtype(compute_dtype);
    let base = vb.pp("model");
    let hidden = config.text_config.hidden_size;
    Ok(Self {
      retrieval_projection: linear(hidden, RETRIEVAL_DIM, vb.pp("custom_text_proj"))?,
      multimodal_projection: linear(
        config.vision_config.hidden_size,
        hidden,
        base.pp("multi_modal_projector.linear"),
      )?,
      vision: SiglipVision::load(&config.vision_config, base.pp("vision_tower.vision_model"))?,
      text: Gemma::load(&config.text_config, language, compute_dtype)?,
      image_token: config.image_token_index,
    })
  }

  /// Returns (batch, sequence, 128). Augmentation tokens participate even when their ID is the pad ID.
  pub fn query(&self, input: &EncoderInput) -> Result<Tensor> {
    self.check_input(input)?;
    self.encode(input, &self.text.embed(input.input_ids)?)
  }

  /// Replaces each page's image placeholders with its projected SigLIP patches in reading order.
  /// The result includes the prompt tokens and has the same sequence length as the input IDs.
  pub fn page(&self, input: &EncoderInput, pixels: &Tensor) -> Result<Tensor> {
    let (batch, seq) = self.check_input(input)?;
    if pixels.dim(0)? != batch {
      return Err(
        candle_core::Error::Msg(format!(
          "ColPali received {batch} token sequences and {} page images",
          pixels.dim(0)?
        ))
        .into(),
      );
    }
    let patches = self.image_seq_len();
    let ids = input.input_ids.to_vec2::<u32>()?;
    let mut words = Vec::new();
    let mut order = Vec::with_capacity(input.input_ids.elem_count());
    for (row_index, row) in ids.iter().enumerate() {
      let mut image_index = 0;
      for &id in row {
        let index = if id == self.image_token {
          let index = row_index * patches + image_index;
          image_index += 1;
          index
        } else {
          let index = batch * patches + words.len();
          words.push(id);
          index
        };
        order.push(u32::try_from(index).map_err(|_| {
          candle_core::Error::Msg("ColPali page batch exceeds the tensor index range".into())
        })?);
      }
      if image_index != patches {
        return Err(
          candle_core::Error::Msg(format!(
            "ColPali page {row_index} contains {image_index} image tokens, expected {patches}"
          ))
          .into(),
        );
      }
    }
    let features = self
      .multimodal_projection
      .forward(&self.vision.forward(pixels)?)?;
    let hidden = features.dim(2)?;
    // PaliGemma divides the image projection before Gemma scales all input embeddings together.
    let images = (features / (hidden as f64).sqrt())?.reshape((batch * patches, hidden))?;
    let device = input.input_ids.device();
    let sources = if words.is_empty() {
      images
    } else {
      let ids = Tensor::from_slice(&words, words.len(), device)?;
      Tensor::cat(&[images, self.text.embed(&ids)?], 0)?
    };
    let indices = Tensor::from_slice(&order, order.len(), device)?;
    self.encode(
      input,
      &sources
        .index_select(&indices, 0)?
        .reshape((batch, seq, hidden))?,
    )
  }

  fn check_input(&self, input: &EncoderInput) -> Result<(usize, usize)> {
    let (batch, seq) = input.input_ids.dims2()?;
    if batch == 0
      || seq == 0
      || seq > self.max_position_embeddings()
      || input.attention_mask.dims() != [batch, seq]
    {
      return Err(
        candle_core::Error::Msg(format!(
          "ColPali received IDs [{batch}, {seq}] and mask {:?}, maximum sequence length {}",
          input.attention_mask.dims(),
          self.max_position_embeddings()
        ))
        .into(),
      );
    }
    Ok((batch, seq))
  }

  fn encode(&self, input: &EncoderInput, embeddings: &Tensor) -> Result<Tensor> {
    let states = self.text.forward(input, embeddings)?;
    let projected = self.retrieval_projection.forward(&states)?;
    let rows = l2_normalize_rows(&projected.to_dtype(DType::F32)?)?.to_dtype(projected.dtype())?;
    Ok(rows.broadcast_mul(&input.attention_mask.to_dtype(rows.dtype())?.unsqueeze(2)?)?)
  }

  pub fn dim(&self) -> usize {
    RETRIEVAL_DIM
  }

  pub fn hidden_size(&self) -> usize {
    self.retrieval_projection.weight().dims()[1]
  }

  pub fn image_size(&self) -> usize {
    self.vision.image_size
  }

  pub fn image_seq_len(&self) -> usize {
    self.vision.patch_count()
  }

  pub fn image_token_id(&self) -> u32 {
    self.image_token
  }

  pub fn max_position_embeddings(&self) -> usize {
    self.text.max_positions
  }

  /// Storage dtype of Gemma's token embedding table and projection matrices.
  pub fn weights_dtype(&self) -> DType {
    self.text.embeddings.embeddings().dtype()
  }

  /// Dtype used by the Gemma activations and retrieval projection.
  pub fn compute_dtype(&self) -> DType {
    self.retrieval_projection.weight().dtype()
  }

  /// Dtype accepted by the SigLIP patch projection.
  pub fn pixel_dtype(&self) -> DType {
    self.vision.pixel_dtype()
  }
}

#[cfg(test)]
mod tests;
