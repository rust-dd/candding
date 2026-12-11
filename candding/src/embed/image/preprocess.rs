mod color;
mod config;
mod resize;

use std::fs;
use std::path::Path;

use candle_core::DType;
use candle_core::Device;
use candle_core::Tensor;
use image::DynamicImage;

use self::resize::Geometry;
use super::ImageSource;
use super::decode;
use crate::CanddingError;
use crate::Result;

pub(crate) struct ImageProcessor {
  geometry: Geometry,
  crop_size: usize,
  normalized: [[f32; 256]; 3],
}

impl ImageProcessor {
  pub(crate) fn load(path: &Path) -> Result<Self> {
    let config: config::Config = serde_json::from_slice(&fs::read(path)?)?;
    config.build()
  }

  pub(crate) fn crop_size(&self) -> usize {
    self.crop_size
  }

  /// Decodes and preprocesses a batch to a contiguous tensor in (batch, channel, height, width) order.
  pub(crate) fn batch<'a, S>(
    &self,
    images: &'a [S],
    device: &Device,
    dtype: DType,
  ) -> Result<Tensor>
  where
    &'a S: Into<ImageSource<'a>>,
  {
    let size = self.crop_size;
    let mut pixels = Vec::new();
    for image in images {
      let values = match image.into() {
        ImageSource::Decoded(image) => self.pixels(image)?,
        ImageSource::Path(path) => self.pixels(&decode::open(path)?)?,
      };
      pixels.extend(values);
    }
    Ok(Tensor::from_vec(pixels, (images.len(), 3, size, size), device)?.to_dtype(dtype)?)
  }

  /// Contiguous channels-first RGB values for the vision tower.
  pub(crate) fn pixels(&self, image: &DynamicImage) -> Result<Vec<f32>> {
    let rgb = color::rgb8(image);
    let cropped = resize::pixels(&rgb, self.geometry, self.crop_size)?;
    let mut pixels = buffer(cropped.len(), 3)?;
    for (channel, table) in self.normalized.iter().enumerate() {
      pixels.extend(
        cropped
          .iter()
          .map(|pixel| table[usize::from(pixel[channel])]),
      );
    }
    Ok(pixels)
  }
}

fn buffer<T>(width: usize, height: usize) -> Result<Vec<T>> {
  let count = width
    .checked_mul(height)
    .ok_or_else(|| CanddingError::Image("CLIP image dimensions overflow".into()))?;
  let mut values = Vec::new();
  values.try_reserve_exact(count).map_err(|err| {
    CanddingError::Image(format!("could not allocate the CLIP image buffer ({err})"))
  })?;
  Ok(values)
}

#[cfg(test)]
mod tests;
