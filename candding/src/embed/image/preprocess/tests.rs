use image::DynamicImage;
use image::ImageBuffer;
use image::Rgb;
use image::RgbImage;
use serde_json::Value;
use serde_json::json;
use sha2::Digest;
use sha2::Sha256;

use super::ImageProcessor;
use super::color::rgb8;
use crate::Result;

fn digest(pixels: &[f32]) -> String {
  let mut hash = Sha256::new();
  for value in pixels {
    hash.update(value.to_le_bytes());
  }
  hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn load(config: Value) -> Result<ImageProcessor> {
  let dir = tempfile::tempdir()?;
  let file = dir.path().join("preprocessor_config.json");
  std::fs::write(&file, config.to_string())?;
  ImageProcessor::load(&file)
}

fn pattern(width: u32, height: u32) -> DynamicImage {
  DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, |x, y| {
    Rgb([
      (73 * x + 97 * y + 17 * x * y) as u8,
      (61 * (x ^ y) + 3 * x) as u8,
      if (x + y) % 3 == 0 { 255 } else { 0 },
    ])
  }))
}

#[test]
fn checkpoint_pixels_match_pillow() {
  let processor = load(json!({
    "crop_size": 224, "do_center_crop": true, "do_normalize": true, "do_resize": true,
    "feature_extractor_type": "CLIPFeatureExtractor", "size": 224, "resample": 3,
    "image_mean": [0.48145466, 0.4578275, 0.40821073],
    "image_std": [0.26862954, 0.26130258, 0.27577711]
  }))
  .unwrap();
  assert_eq!(processor.crop_size(), 224);
  // Pillow 12.1.1 BICUBIC then NumPy CLIP normalization. The digest covers all little-endian CHW floats.
  for (width, height, corner, middle, expected_digest) in [
    (
      679,
      423,
      [97, 119, 72],
      [101, 126, 79],
      "e5503ae4f08ffe66406996c9898cca8eee06fb2d32987c44ed7863ccfae07f15",
    ),
    (
      119,
      193,
      [98, 189, 160],
      [37, 112, 11],
      "b855dae5b6695e0c3703cef6a8b677d33b12a5fca89382f9c7119269905fd868",
    ),
    (
      223,
      223,
      [0, 0, 255],
      [102, 92, 64],
      "8744a0504f3923d6d5bace703acffef7dec1a0ac7f4458b1631e3c9f3fd75b26",
    ),
    (
      224,
      227,
      [97, 61, 0],
      [167, 176, 0],
      "1742f569e3d8fe90df03664538671009996b4fe4d759a8ac5ec701266a268e0d",
    ),
  ] {
    let pixels = processor.pixels(&pattern(width, height)).unwrap();
    assert_eq!(pixels.len(), 3 * 224 * 224);
    for (offset, rgb) in [(0, corner), (111 * 224 + 111, middle)] {
      for (c, byte) in rgb.into_iter().enumerate() {
        assert_eq!(
          pixels[c * 224 * 224 + offset],
          processor.normalized[c][byte]
        );
      }
    }
    assert_eq!(digest(&pixels), expected_digest, "{width} by {height}");
  }
}

#[test]
fn named_dimensions_and_configured_channels_produce_chw_pixels() {
  let processor = load(json!({
    "size": {"shortest_edge": 2}, "crop_size": {"height": 2, "width": 2},
    "image_processor_type": "CLIPImageProcessor", "rescale_factor": 0.5,
    "image_mean": [1.0, 2.0, 3.0], "image_std": [2.0, 4.0, 8.0]
  }))
  .unwrap();
  let image = DynamicImage::ImageRgba8(
    ImageBuffer::from_raw(
      2,
      2,
      vec![
        10, 4, 22, 0, 14, 12, 38, 1, 18, 20, 54, 170, 22, 28, 70, 255,
      ],
    )
    .unwrap(),
  );
  assert_eq!(
    processor.pixels(&image).unwrap(),
    [2., 3., 4., 5., 0., 1., 2., 3., 1., 2., 3., 4.]
  );
}

#[test]
fn alpha_is_dropped_before_bicubic_interpolation() {
  let processor = load(json!({"size": 8, "crop_size": 5})).unwrap();
  let rgb = pattern(19, 13);
  let mut rgba = rgb.to_rgba8();
  for (x, y, pixel) in rgba.enumerate_pixels_mut() {
    pixel.0[3] = (23 * x + 17 * y) as u8;
  }
  assert_eq!(
    processor.pixels(&DynamicImage::ImageRgba8(rgba)).unwrap(),
    processor.pixels(&rgb).unwrap()
  );
}

#[test]
fn grayscale_and_16_bit_png_colors_match_pillow() {
  let gray = DynamicImage::ImageLumaA8(ImageBuffer::from_raw(2, 1, vec![42, 0, 200, 200]).unwrap());
  assert_eq!(rgb8(&gray).as_raw(), &[42, 42, 42, 200, 200, 200]);
  let gray16 = DynamicImage::ImageLuma16(ImageBuffer::from_raw(3, 1, vec![1, 254, 511]).unwrap());
  assert_eq!(
    rgb8(&gray16).as_raw(),
    &[1, 1, 1, 254, 254, 254, 255, 255, 255]
  );
  let alpha16 =
    DynamicImage::ImageLumaA16(ImageBuffer::from_raw(2, 1, vec![254, 0, 511, 2]).unwrap());
  assert_eq!(rgb8(&alpha16).as_raw(), &[0, 0, 0, 1, 1, 1]);
  let rgb16 = DynamicImage::ImageRgba16(
    ImageBuffer::from_raw(2, 1, vec![1, 254, 511, 0, 256, 65535, 32768, 65535]).unwrap(),
  );
  assert_eq!(rgb8(&rgb16).as_raw(), &[0, 0, 1, 1, 255, 128]);
}

#[test]
fn incompatible_settings_and_inputs_return_errors() {
  for config in [
    json!({"size": {"shortest_edge": 224, "longest_edge": 448}}),
    json!({"crop_size": {"height": 224, "width": 128}}),
    json!({"crop_size": 0}),
    json!({"crop_size": 225}),
    json!({"resample": 2}),
    json!({"do_pad": true}),
    json!({"do_resize": false}),
    json!({"image_std": [1.0, 0.0, 1.0]}),
  ] {
    assert!(load(config.clone()).is_err(), "{config}");
  }
  let processor = load(json!({})).unwrap();
  assert!(processor.pixels(&DynamicImage::new_luma8(0, 4)).is_err());
}

#[test]
fn decoded_float_channels_cover_the_rgb8_range() {
  let image =
    DynamicImage::ImageRgba32F(ImageBuffer::from_raw(1, 1, vec![0.0, 0.5, 1.0, 0.0]).unwrap());
  assert_eq!(rgb8(&image).as_raw(), &[0, 128, 255]);
}

#[test]
fn jina_center_crop_matches_torchvision_when_the_origin_is_half_a_pixel() {
  let processor = load(json!({
    "image_processor_type":"JinaCLIPImageProcessor", "resize_mode":"shortest", "size":224,
    "interpolation":"bicubic", "mean":[0.48145466,0.4578275,0.40821073],
    "std":[0.26862954,0.26130258,0.27577711]
  }))
  .unwrap();
  for (width, height, expected) in [
    (
      224,
      227,
      "184b0fab36f51b70ee2752dbf4cad60ca35858d20632f34198499e844faaaae0",
    ),
    (
      113,
      207,
      "13ad17a97bd8c8d22b40a3452fed2dd5cf665864dbf41ae1e4e844e5bbd370cf",
    ),
  ] {
    assert_eq!(
      digest(&processor.pixels(&pattern(width, height)).unwrap()),
      expected
    );
  }
}

#[test]
fn siglip_rectangular_pages_match_published_processor_pixels() {
  let processor = load(json!({
    "image_processor_type":"SiglipImageProcessor", "size":{"height":448,"width":448},
    "image_mean":[0.5,0.5,0.5], "image_std":[0.5,0.5,0.5], "resample":3, "rescale_factor": 0.00392156862745098
  })).unwrap();
  let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
    .join("tests/fixtures/openai__clip-vit-base-patch32");
  let inputs = [
    fixtures.join("red-apple.png"),
    fixtures.join("blue-sailboat.png"),
  ];
  let batch = processor
    .batch(&inputs, &candle_core::Device::Cpu, candle_core::DType::F32)
    .unwrap();
  assert_eq!(batch.dims(), &[2, 3, 448, 448]);
  // Every float from the official ColPaliProcessor.process_images batch is included.
  assert_eq!(
    digest(&batch.flatten_all().unwrap().to_vec1::<f32>().unwrap()),
    "79b28073bda6159afb2074623be1bf691f5440071dede8d1f66c2f69fec2b096"
  );
}
