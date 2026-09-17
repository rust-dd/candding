//! Reading a raw NumPy `.npy` array file into a candle tensor.
//!
//! `Qdrant/minicoil-v1` ships its per-word head matrix this way instead of as safetensors or a torch pickle, and
//! nothing else in candle or candding parses the format. This reader follows the format's own specification
//! (numpy's `numpy.lib.format` documentation) rather than one example file: the magic bytes and version, the
//! header-length field whose width the version decides, the header dictionary (`descr`, `fortran_order`,
//! `shape`, parsed in `header`), and finally the raw array bytes, whose length must match what the header
//! declares.
//!
//! Only the plain numeric dtypes candle already stores as Rust primitives are read: the two IEEE floats (`f4`,
//! `f8`) and five integer widths (`i2`, `i4`, `i8`, `u1`, `u4`). candle's `F16` and `BF16` need the `half` crate,
//! which nothing else in candding depends on, so a file declaring `f2` (numpy has no `bf16` at all) is refused by
//! name rather than pulled in a dependency this reader alone would need.

mod header;

use std::fs::File;
use std::io::Read;
use std::path::Path;

use candle_core::DType;
use candle_core::Device;
use candle_core::Tensor;
use header::Header;

use crate::error::CanddingError;
use crate::error::Result;

const MAGIC: [u8; 6] = *b"\x93NUMPY";

/// Reads `path` as a `.npy` file and returns its array as a CPU tensor in the array's own dtype. Every field of
/// the header — magic, version, dtype, byte order, `fortran_order`, shape — is validated before any array data
/// is trusted, and the shape and dtype are checked against the data section's actual length: a file that
/// disagrees with its own header is refused rather than truncated or zero-padded to fit.
pub fn read(path: &Path) -> Result<Tensor> {
  let mut file = File::open(path)?;
  let header = read_header(path, &mut file)?;
  let elements: usize = header.shape.iter().product();
  let expected_bytes = elements * header.itemsize;
  let mut data = Vec::new();
  file.read_to_end(&mut data)?;
  if data.len() != expected_bytes {
    return Err(CanddingError::NpyShapeMismatch {
      file: path.to_path_buf(),
      shape: header.shape,
      expected_bytes,
      actual_bytes: data.len(),
    });
  }
  tensor_from_bytes(&header, &data)
}

/// The magic bytes, version, header-length field and header dictionary, in that order; everything after this is
/// array data. Reading each fixed-size piece through `read_exact_named` rather than one large buffer means a
/// file truncated at any point names which piece was short, instead of one generic end-of-file error.
fn read_header(path: &Path, file: &mut File) -> Result<Header> {
  let mut prefix = [0u8; 8];
  read_exact_named(
    path,
    file,
    &mut prefix,
    "the magic bytes and format version",
  )?;
  if prefix[..6] != MAGIC {
    return Err(header_error(path, "missing the `\\x93NUMPY` magic bytes"));
  }
  let (major, minor) = (prefix[6], prefix[7]);
  let header_len_size = match major {
    1 => 2,
    2 => 4,
    _ => {
      return Err(header_error(
        path,
        &format!(
          "format version {major}.{minor} is not supported; only versions 1.x and 2.x are read"
        ),
      ));
    }
  };
  let mut header_len_bytes = [0u8; 4];
  read_exact_named(
    path,
    file,
    &mut header_len_bytes[..header_len_size],
    "the header-length field",
  )?;
  let header_len = if header_len_size == 2 {
    u16::from_le_bytes([header_len_bytes[0], header_len_bytes[1]]) as usize
  } else {
    u32::from_le_bytes(header_len_bytes) as usize
  };
  let mut dict_bytes = vec![0u8; header_len];
  read_exact_named(path, file, &mut dict_bytes, "the header dictionary")?;
  let dict = String::from_utf8(dict_bytes)
    .map_err(|_| header_error(path, "the header dictionary is not valid ASCII/UTF-8"))?;
  header::parse_header(path, &dict)
}

fn read_exact_named(path: &Path, file: &mut File, buf: &mut [u8], what: &str) -> Result<()> {
  file
    .read_exact(buf)
    .map_err(|_| header_error(path, &format!("truncated before {what} could be read")))
}

fn header_error(path: &Path, reason: &str) -> CanddingError {
  CanddingError::NpyHeader {
    file: path.to_path_buf(),
    reason: reason.to_string(),
  }
}

/// Decodes `data` as `elements` little-endian values of `header.dtype` and hands them to `Tensor::from_vec`. By
/// the time this runs `read` has already checked `data.len()` against `header.shape` and `header.itemsize`, so
/// the element count `from_vec` computes from the shape always matches the number of values decoded here.
fn tensor_from_bytes(header: &Header, data: &[u8]) -> Result<Tensor> {
  let device = Device::Cpu;
  let shape = header.shape.as_slice();
  Ok(match header.dtype {
    DType::F32 => Tensor::from_vec(
      decode_le::<4, f32>(data, f32::from_le_bytes),
      shape,
      &device,
    )?,
    DType::F64 => Tensor::from_vec(
      decode_le::<8, f64>(data, f64::from_le_bytes),
      shape,
      &device,
    )?,
    DType::I16 => Tensor::from_vec(
      decode_le::<2, i16>(data, i16::from_le_bytes),
      shape,
      &device,
    )?,
    DType::I32 => Tensor::from_vec(
      decode_le::<4, i32>(data, i32::from_le_bytes),
      shape,
      &device,
    )?,
    DType::I64 => Tensor::from_vec(
      decode_le::<8, i64>(data, i64::from_le_bytes),
      shape,
      &device,
    )?,
    DType::U8 => Tensor::from_vec(data.to_vec(), shape, &device)?,
    DType::U32 => Tensor::from_vec(
      decode_le::<4, u32>(data, u32::from_le_bytes),
      shape,
      &device,
    )?,
    other => {
      unreachable!(
        "header::resolve_dtype only returns dtypes SUPPORTED_DTYPES lists, never {other:?}"
      )
    }
  })
}

fn decode_le<const N: usize, T>(data: &[u8], from_bytes: fn([u8; N]) -> T) -> Vec<T> {
  data
    .chunks_exact(N)
    .map(|chunk| {
      from_bytes(
        chunk
          .try_into()
          .expect("chunks_exact yields exactly N bytes"),
      )
    })
    .collect()
}

#[cfg(test)]
mod tests;
