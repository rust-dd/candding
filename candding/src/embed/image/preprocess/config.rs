use serde::Deserialize;

use super::ImageProcessor;
use super::resize::CropRounding;
use super::resize::Geometry;
use crate::CanddingError;
use crate::Result;

#[derive(Clone, Copy, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum ResizeSize {
  Legacy(u32),
  Shortest { shortest_edge: u32 },
  Dimensions { height: u32, width: u32 },
}

#[derive(Clone, Copy, Deserialize)]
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
  do_center_crop: Option<bool>,
  do_convert_rgb: bool,
  do_rescale: bool,
  do_normalize: bool,
  do_pad: bool,
  use_square_size: bool,
  #[serde(alias = "mean")]
  image_mean: Option<[f64; 3]>,
  #[serde(alias = "std")]
  image_std: Option<[f64; 3]>,
  rescale_factor: f64,
  feature_extractor_type: Option<String>,
  image_processor_type: Option<String>,
  resize_mode: Option<String>,
  interpolation: Option<String>,
}

impl Default for Config {
  fn default() -> Self {
    Self {
      size: ResizeSize::Legacy(224),
      crop_size: CropSize::Legacy(224),
      resample: 3,
      do_resize: true,
      do_center_crop: None,
      do_convert_rgb: true,
      do_rescale: true,
      do_normalize: true,
      do_pad: false,
      use_square_size: false,
      image_mean: None,
      image_std: None,
      rescale_factor: 1.0 / 255.0,
      feature_extractor_type: None,
      image_processor_type: None,
      resize_mode: None,
      interpolation: None,
    }
  }
}

impl Config {
  pub(super) fn build(self) -> Result<ImageProcessor> {
    for (name, supported) in [
      ("do_resize=true", self.do_resize),
      ("do_convert_rgb=true", self.do_convert_rgb),
      ("do_pad=false", !self.do_pad),
      ("use_square_size=false", !self.use_square_size),
      ("resample=3 (bicubic)", self.resample == 3),
    ] {
      if !supported {
        return Err(CanddingError::Image(format!(
          "image preprocessing requires {name}"
        )));
      }
    }
    if let Some(kind) = &self.feature_extractor_type
      && kind != "CLIPFeatureExtractor"
    {
      return Err(CanddingError::Image(format!(
        "unsupported CLIP feature extractor '{kind}'"
      )));
    }
    let (geometry, crop_size) = self.geometry()?;
    let (default_mean, default_std) = if matches!(geometry, Geometry::Square) {
      ([0.5; 3], [0.5; 3])
    } else {
      (
        [0.48145466, 0.4578275, 0.40821073],
        [0.26862954, 0.26130258, 0.27577711],
      )
    };

    let mean = if self.do_normalize {
      self.image_mean.unwrap_or(default_mean).map(|v| v as f32)
    } else {
      [0.0; 3]
    };
    let std = if self.do_normalize {
      self.image_std.unwrap_or(default_std).map(|v| v as f32)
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
      geometry,
      crop_size: crop_size as usize,
      normalized,
    })
  }

  fn geometry(&self) -> Result<(Geometry, u32)> {
    let rounding = match self.image_processor_type.as_deref() {
      Some("SiglipImageProcessor" | "SiglipImageProcessorPil") => {
        let side = match self.size {
          ResizeSize::Legacy(side) => side,
          ResizeSize::Dimensions { height, width } if height == width => height,
          _ => {
            return Err(CanddingError::Image(
              "SigLIP requires a square output size".into(),
            ));
          }
        };
        if side == 0 || self.do_center_crop == Some(true) {
          return Err(CanddingError::Image(
            "SigLIP requires a positive size and a direct resize".into(),
          ));
        }
        return Ok((Geometry::Square, side));
      }
      Some("JinaCLIPImageProcessor") => {
        if self
          .resize_mode
          .as_deref()
          .is_some_and(|mode| mode != "shortest")
          || self
            .interpolation
            .as_deref()
            .is_some_and(|mode| mode != "bicubic")
        {
          return Err(CanddingError::Image(
            "Jina CLIP v1 requires shortest-edge bicubic resize".into(),
          ));
        }
        CropRounding::NearestEven
      }
      None | Some("CLIPImageProcessor" | "CLIPImageProcessorPil") => CropRounding::Floor,
      Some(kind) => {
        return Err(CanddingError::Image(format!(
          "unsupported image processor '{kind}'"
        )));
      }
    };
    if self.do_center_crop == Some(false) {
      return Err(CanddingError::Image(
        "CLIP preprocessing requires do_center_crop=true".into(),
      ));
    }
    let shortest_edge = match self.size {
      ResizeSize::Legacy(size)
      | ResizeSize::Shortest {
        shortest_edge: size,
      } => size,
      ResizeSize::Dimensions { .. } => {
        return Err(CanddingError::Image(
          "CLIP requires a shortest-edge resize".into(),
        ));
      }
    };
    let crop = match (rounding, self.crop_size) {
      (CropRounding::NearestEven, _) => shortest_edge,
      (_, CropSize::Legacy(size)) => size,
      (_, CropSize::Dimensions { height, width }) if height == width => width,
      (_, CropSize::Dimensions { height, width }) => {
        return Err(CanddingError::Image(format!(
          "CLIP requires a square crop, got {width} by {height}"
        )));
      }
    };
    if crop == 0 || crop > shortest_edge {
      return Err(CanddingError::Image(format!(
        "CLIP crop size {crop} must be positive and fit the resized shortest edge {shortest_edge}"
      )));
    }
    Ok((
      Geometry::CenterCrop {
        shortest_edge,
        rounding,
      },
      crop,
    ))
  }
}
