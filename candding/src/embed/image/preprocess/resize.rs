use image::RgbImage;

use super::buffer;
use crate::CanddingError;
use crate::Result;

const WEIGHT_BITS: u32 = 22;
const WEIGHT_ONE: i32 = 1 << WEIGHT_BITS;

struct Kernel {
  start: usize,
  weights: Vec<i32>,
}

impl Kernel {
  /// Pillow rounds and clips the horizontal pass to uint8 before the vertical pass reads it.
  fn sample(&self, pixels: &[[u8; 3]], stride: usize) -> [u8; 3] {
    let mut sums = [WEIGHT_ONE / 2; 3];
    for (&weight, pixel) in self.weights.iter().zip(pixels.iter().step_by(stride)) {
      for (sum, &value) in sums.iter_mut().zip(pixel) {
        *sum += weight * i32::from(value);
      }
    }
    sums.map(|sum| (sum >> WEIGHT_BITS).clamp(0, 255) as u8)
  }
}

fn bicubic(distance: f64) -> f64 {
  let x = distance.abs();
  if x < 1.0 {
    (1.5 * x - 2.5) * x * x + 1.0
  } else if x < 2.0 {
    -0.5 * (((x - 5.0) * x + 8.0) * x - 4.0)
  } else {
    0.0
  }
}

/// Coefficients for the pixels retained by the center crop. Widening the cubic kernel when
/// downsampling and renormalizing it at the image edges matches Pillow's antialias filter.
fn kernels(input: u32, resized: usize, crop: usize) -> Result<Vec<Kernel>> {
  let scale = f64::from(input as f32) / resized as f64;
  let filter_scale = scale.max(1.0);
  let support = 2.0 * filter_scale;
  let inverse = filter_scale.recip();
  let offset = (resized - crop) / 2;
  let mut kernels = buffer(crop, 1)?;
  for index in offset..offset + crop {
    let center = (index as f64 + 0.5) * scale;
    let start = (center - support + 0.5).max(0.0) as usize;
    let end = ((center + support + 0.5) as usize).min(input as usize);
    let weight = |i: usize| bicubic((i as f64 - center + 0.5) * inverse);
    let sum: f64 = (start..end).map(weight).sum();
    let weights = (start..end)
      .map(|i| (weight(i) / sum * f64::from(WEIGHT_ONE)).round() as i32)
      .collect();
    kernels.push(Kernel { start, weights });
  }
  Ok(kernels)
}

pub(super) fn center_crop(
  image: &RgbImage,
  shortest_edge: u32,
  crop: usize,
) -> Result<Vec<[u8; 3]>> {
  let (width, height) = image.dimensions();
  let short = width.min(height);
  if short == 0 {
    return Err(CanddingError::Image(
      "CLIP requires a nonempty image".into(),
    ));
  }
  let pixels = image.as_raw().as_chunks::<3>().0;
  let mut output = buffer(crop, crop)?;
  if short == shortest_edge {
    let left = (width as usize - crop) / 2;
    let top = (height as usize - crop) / 2;
    for row in pixels.chunks_exact(width as usize).skip(top).take(crop) {
      output.extend_from_slice(&row[left..left + crop]);
    }
    return Ok(output);
  }

  let resized = |dim| {
    let length = u64::from(dim) * u64::from(shortest_edge) / u64::from(short);
    i32::try_from(length).map(|n| n as usize).map_err(|_| {
      CanddingError::Image(format!(
        "resized CLIP image dimension {length} exceeds Pillow's limit"
      ))
    })
  };
  let horizontal = kernels(width, resized(width)?, crop)?;
  let vertical = kernels(height, resized(height)?, crop)?;
  let first = vertical[0].start;
  let last = &vertical[crop - 1];
  let rows = last.start + last.weights.len() - first;
  let mut intermediate = buffer(crop, rows)?;
  for row in pixels.chunks_exact(width as usize).skip(first).take(rows) {
    intermediate.extend(horizontal.iter().map(|k| k.sample(&row[k.start..], 1)));
  }
  for kernel in vertical {
    let row_start = (kernel.start - first) * crop;
    for x in 0..crop {
      output.push(kernel.sample(&intermediate[row_start + x..], crop));
    }
  }
  Ok(output)
}
