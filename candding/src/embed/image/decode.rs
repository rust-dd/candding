use std::error::Error;
use std::io::Read;
use std::path::Path;

use image::DynamicImage;
use image::ImageFormat;
use image::ImageReader;
use image::Limits;
use image::RgbImage;
use libjpeg_turbo_rs::DecodeLimits;
use libjpeg_turbo_rs::Decoder;
use libjpeg_turbo_rs::PixelFormat;

use crate::CanddingError;
use crate::Result;

pub(super) fn open(path: &Path) -> Result<DynamicImage> {
  read(path).map_err(|error| CanddingError::Image(format!("{}: {error}", path.display())))
}

fn read(path: &Path) -> std::result::Result<DynamicImage, Box<dyn Error>> {
  let reader = ImageReader::open(path)?.with_guessed_format()?;
  if reader.format() != Some(ImageFormat::Jpeg) {
    return Ok(reader.decode()?);
  }

  // Matching Pillow's JPEG IDCT and chroma upsampling matters even after CLIP's center crop.
  let budget = Limits::default().max_alloc.unwrap_or(u64::MAX);
  let mut bytes = Vec::new();
  reader
    .into_inner()
    .take(budget.saturating_add(1))
    .read_to_end(&mut bytes)?;
  let remaining = budget
    .checked_sub(bytes.len() as u64)
    .ok_or("compressed JPEG exceeds the image allocation limit")?;
  let limits = DecodeLimits {
    max_memory: Some(remaining),
    ..Default::default()
  };
  let image = Decoder::new_with_limits(&bytes, limits)?
    .with_output_format(PixelFormat::Rgb)
    .decode_image()?;
  let rgb = RgbImage::from_raw(
    image.width.try_into()?,
    image.height.try_into()?,
    image.data,
  )
  .ok_or("JPEG decoder returned inconsistent RGB dimensions")?;
  Ok(DynamicImage::ImageRgb8(rgb))
}

#[cfg(test)]
mod tests;
