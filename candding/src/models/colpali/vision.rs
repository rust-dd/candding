use candle_core::DType;
use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Conv2d;
use candle_nn::Conv2dConfig;
use candle_nn::VarBuilder;
use candle_nn::conv2d;

use super::config::VisionConfig;
use crate::Result;
use crate::layers::layer_norm::LayerNorm;
use crate::layers::mask::AttentionMask;
use crate::models::clip::ClipTransformer;
use crate::models::clip::LayerConfig;

pub(super) struct SiglipVision {
  patches: Conv2d,
  positions: Tensor,
  encoder: ClipTransformer,
  norm: LayerNorm,
  pub image_size: usize,
}

impl SiglipVision {
  pub fn load(config: &VisionConfig, vb: VarBuilder) -> Result<Self> {
    let hidden = config.hidden_size;
    let side = config.image_size / config.patch_size;
    let embeddings = vb.pp("embeddings");
    let encoder = ClipTransformer::load(
      &LayerConfig {
        num_hidden_layers: config.num_hidden_layers,
        hidden_act: config.hidden_act,
        layer_norm_eps: config.layer_norm_eps,
      },
      hidden,
      config.num_attention_heads,
      config.intermediate_size,
      vb.clone(),
    )?;
    Ok(Self {
      patches: conv2d(
        config.num_channels,
        hidden,
        config.patch_size,
        Conv2dConfig {
          stride: config.patch_size,
          ..Default::default()
        },
        embeddings.pp("patch_embedding"),
      )?,
      positions: embeddings.get((side * side, hidden), "position_embedding.weight")?,
      encoder,
      norm: LayerNorm::load(vb.pp("post_layernorm"), hidden, config.layer_norm_eps)?,
      image_size: config.image_size,
    })
  }

  pub fn patch_count(&self) -> usize {
    self.positions.dims()[0]
  }

  pub fn pixel_dtype(&self) -> DType {
    self.patches.weight().dtype()
  }

  /// SigLIP keeps all row-major patch tokens. Its first block sees patch plus position directly.
  pub fn forward(&self, pixels: &Tensor) -> Result<Tensor> {
    let (_, channels, height, width) = pixels.dims4()?;
    if (channels, height, width) != (3, self.image_size, self.image_size) {
      return Err(
        candle_core::Error::Msg(format!(
          "ColPali expects 3 × {0} × {0} pixels per page, received {channels} × {height} × {width}",
          self.image_size
        ))
        .into(),
      );
    }
    let hidden = self
      .patches
      .forward(&pixels.to_dtype(self.patches.weight().dtype())?)?
      .flatten_from(2)?
      .transpose(1, 2)?
      .broadcast_add(&self.positions)?;
    let normalize = if pixels.device().is_cpu() {
      LayerNorm::forward_with_f64_stats
    } else {
      LayerNorm::forward
    };
    let hidden = self
      .encoder
      .forward_with_norm(hidden, &AttentionMask::none(), normalize)?;
    Ok(normalize(&self.norm, &hidden)?)
  }
}
