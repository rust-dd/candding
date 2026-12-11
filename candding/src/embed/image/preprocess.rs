mod color;
mod config;
mod resize;

use std::fs;
use std::path::Path;

use image::DynamicImage;

use crate::CanddingError;
use crate::Result;

pub(crate) struct ImageProcessor {
  shortest_edge: u32,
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

  /// Contiguous channels-first RGB values as expected by CLIP's patch embedding.
  pub(crate) fn pixels(&self, image: &DynamicImage) -> Result<Vec<f32>> {
    let rgb = color::rgb8(image);
    let cropped = resize::center_crop(&rgb, self.shortest_edge, self.crop_size)?;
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
