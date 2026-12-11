//! Python keywords into candding's builder options, and candding's outputs into NumPy arrays and dicts.

use candding::DType;
use candding::Device;
use candding::MultiVectorEmbedding;
use numpy::PyArray1;
use numpy::PyArray2;
use numpy::PyArrayMethods;
use pyo3::exceptions::PyRuntimeError;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::Serialize;

use crate::error::OrRaise;

/// The keywords the four encoder-backed builders share; `None` leaves the builder's own default.
pub struct Options {
  pub device: Option<Device>,
  pub dtype: Option<DType>,
  pub max_length: Option<usize>,
  pub batch_size: Option<usize>,
  pub revision: Option<String>,
}

impl Options {
  pub fn parse(
    py: Python<'_>,
    device: &str,
    dtype: Option<&str>,
    max_length: Option<usize>,
    batch_size: Option<usize>,
    revision: Option<String>,
  ) -> PyResult<Self> {
    Ok(Self {
      device: parse_device(py, device)?,
      dtype: dtype.map(parse_dtype).transpose()?,
      max_length,
      batch_size,
      revision,
    })
  }
}

/// Options shared by the text and image model builders.
macro_rules! configure_common {
  ($builder:expr, $options:expr) => {{
    let options: $crate::convert::Options = $options;
    let mut builder = $builder;
    if let Some(device) = options.device {
      builder = builder.device(device);
    }
    if let Some(dtype) = options.dtype {
      builder = builder.dtype(dtype);
    }
    if let Some(batch_size) = options.batch_size {
      builder = builder.batch_size(batch_size);
    }
    if let Some(revision) = options.revision {
      builder = builder.revision(revision);
    }
    builder
  }};
}
pub(crate) use configure_common;

macro_rules! configure {
  ($builder:expr, $options:expr) => {{
    let options: $crate::convert::Options = $options;
    let mut builder = $builder;
    if let Some(length) = options.max_length {
      builder = builder.max_length(length);
    }
    $crate::convert::configure_common!(builder, options)
  }};
}
pub(crate) use configure;

/// `auto` is left to the builder, which picks Metal, then CUDA, then the CPU.
fn parse_device(py: Python<'_>, name: &str) -> PyResult<Option<Device>> {
  match name {
    "auto" => Ok(None),
    "cpu" => Ok(Some(candding::device::cpu())),
    "metal" => candding::device::metal(0).map(Some).or_raise(py),
    "cuda" => candding::device::cuda(0).map(Some).or_raise(py),
    other => Err(PyValueError::new_err(format!(
      "device must be 'auto', 'cpu', 'metal' or 'cuda', not '{other}'"
    ))),
  }
}

fn parse_dtype(name: &str) -> PyResult<DType> {
  match name {
    "f32" => Ok(DType::F32),
    "f16" => Ok(DType::F16),
    "bf16" => Ok(DType::BF16),
    other => Err(PyValueError::new_err(format!(
      "dtype must be None, 'f32', 'f16' or 'bf16', not '{other}'"
    ))),
  }
}

/// Rows of equal width as one `(rows, width)` array; `width` only shapes an empty result.
pub fn matrix<'py>(
  py: Python<'py>,
  rows: Vec<Vec<f32>>,
  width: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
  let shape = [rows.len(), rows.first().map_or(width, Vec::len)];
  PyArray1::from_vec(py, rows.concat()).reshape(shape)
}

pub fn token_matrix<'py>(
  py: Python<'py>,
  embedding: &MultiVectorEmbedding,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
  let values: Vec<f32> = embedding.rows().flatten().copied().collect();
  PyArray1::from_vec(py, values).reshape([embedding.row_count(), embedding.dim()])
}

/// Through Python's `json`, so a dict holds what `candding describe --json` prints.
pub fn to_python<'py>(py: Python<'py>, value: &impl Serialize) -> PyResult<Bound<'py, PyAny>> {
  let text = serde_json::to_string(value).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
  py.import("json")?.call_method1("loads", (text,))
}
