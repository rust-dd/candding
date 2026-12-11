use std::borrow::Cow;

use image::DynamicImage;
use image::ImageBuffer;
use image::Pixel;
use image::Rgb;
use image::RgbImage;

pub(super) fn rgb8(image: &DynamicImage) -> Cow<'_, RgbImage> {
  let rgb = match image {
    DynamicImage::ImageRgb8(rgb) => return Cow::Borrowed(rgb),
    // Pillow opens a grayscale 16-bit PNG as I;16 and clamps its intensity during RGB conversion.
    DynamicImage::ImageLuma16(gray) => RgbImage::from_fn(gray.width(), gray.height(), |x, y| {
      Rgb([gray.get_pixel(x, y).0[0].min(255) as u8; 3])
    }),
    DynamicImage::ImageLumaA16(buf) => high_bytes(buf),
    DynamicImage::ImageRgb16(buf) => high_bytes(buf),
    DynamicImage::ImageRgba16(buf) => high_bytes(buf),
    _ => image.to_rgb8(),
  };
  Cow::Owned(rgb)
}

/// Pillow's multichannel PNG decoder keeps the high byte of every 16-bit color sample.
fn high_bytes<P: Pixel<Subpixel = u16>>(image: &ImageBuffer<P, Vec<u16>>) -> RgbImage {
  RgbImage::from_fn(image.width(), image.height(), |x, y| {
    Rgb(image.get_pixel(x, y).to_rgb().0.map(|v| (v >> 8) as u8))
  })
}
