use serde::Deserialize;

use super::ImageProcessor;
use crate::CanddingError;
use crate::Result;

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum ResizeSize {
  Legacy(u32),
  Shortest { shortest_edge: u32 },
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum CropSize {
  Legacy(u32),
  Dimensions { height: u32, width: u32 },
}

#[derive(Deserialize)]
#[serde(default)]
pub(super) struct Config {
  size: ResizeSize,
  crop_size: CropSize,
  resample: u8,
  do_resize: bool,
  do_center_crop: bool,
  do_convert_rgb: bool,
  do_rescale: bool,
  do_normalize: bool,
  do_pad: bool,
  use_square_size: bool,
  image_mean: [f64; 3],
  image_std: [f64; 3],
  rescale_factor: f64,
  feature_extractor_type: Option<String>,
  image_processor_type: Option<String>,
}

impl Default for Config {
  fn default() -> Self {
    Self {
      size: ResizeSize::Legacy(224),
      crop_size: CropSize::Legacy(224),
      resample: 3,
      do_resize: true,
      do_center_crop: true,
      do_convert_rgb: true,
      do_rescale: true,
      do_normalize: true,
      do_pad: false,
      use_square_size: false,
      image_mean: [0.48145466, 0.4578275, 0.40821073],
      image_std: [0.26862954, 0.26130258, 0.27577711],
      rescale_factor: 1.0 / 255.0,
      feature_extractor_type: None,
      image_processor_type: None,
    }
  }
}

impl Config {
  pub(super) fn build(self) -> Result<ImageProcessor> {
    for (name, supported) in [
      ("do_resize=true", self.do_resize),
      ("do_center_crop=true", self.do_center_crop),
      ("do_convert_rgb=true", self.do_convert_rgb),
      ("do_pad=false", !self.do_pad),
      ("use_square_size=false", !self.use_square_size),
      ("resample=3 (bicubic)", self.resample == 3),
    ] {
      if !supported {
        return Err(CanddingError::Image(format!(
          "CLIP preprocessing requires {name}"
        )));
      }
    }
    if let Some(kind) = self.feature_extractor_type
      && kind != "CLIPFeatureExtractor"
    {
      return Err(CanddingError::Image(format!(
        "unsupported CLIP feature extractor '{kind}'"
      )));
    }
    if let Some(kind) = self.image_processor_type
      && !matches!(
        kind.as_str(),
        "CLIPImageProcessor" | "CLIPImageProcessorPil"
      )
    {
      return Err(CanddingError::Image(format!(
        "unsupported CLIP image processor '{kind}'"
      )));
    }
    let shortest_edge = match self.size {
      ResizeSize::Legacy(size)
      | ResizeSize::Shortest {
        shortest_edge: size,
      } => size,
    };
    let crop_size = match self.crop_size {
      CropSize::Legacy(size) => size,
      CropSize::Dimensions { height, width } if height == width => width,
      CropSize::Dimensions { height, width } => {
        return Err(CanddingError::Image(format!(
          "CLIP requires a square crop, got {width} by {height}"
        )));
      }
    };
    if crop_size == 0 || crop_size > shortest_edge {
      return Err(CanddingError::Image(format!(
        "CLIP crop size {crop_size} must be positive and fit the resized shortest edge {shortest_edge}"
      )));
    }

    let mean = if self.do_normalize {
      self.image_mean.map(|v| v as f32)
    } else {
      [0.0; 3]
    };
    let std = if self.do_normalize {
      self.image_std.map(|v| v as f32)
    } else {
      [1.0; 3]
    };
    if std.iter().any(|&v| !v.is_finite() || v <= 0.0) {
      return Err(CanddingError::Image(
        "CLIP image_std must contain three positive finite values".into(),
      ));
    }
    let factor = if self.do_rescale {
      self.rescale_factor
    } else {
      1.0
    };
    let normalized: [[f32; 256]; 3] = std::array::from_fn(|c| {
      std::array::from_fn(|value| ((value as f64 * factor) as f32 - mean[c]) / std[c])
    });
    if normalized.iter().flatten().any(|v| !v.is_finite()) {
      return Err(CanddingError::Image(
        "CLIP rescaling and normalization must produce finite values".into(),
      ));
    }
    Ok(ImageProcessor {
      shortest_edge,
      crop_size: crop_size as usize,
      normalized,
    })
  }
}
