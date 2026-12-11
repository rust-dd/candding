use std::path::PathBuf;

use numpy::PyArray2;
use pyo3::prelude::*;

use crate::convert::Options;
use crate::convert::{self};
use crate::error::OrRaise;

#[pyclass(module = "candding", frozen)]
pub struct ImageEmbedding {
  inner: candding::ImageEmbedding,
}

#[pymethods]
impl ImageEmbedding {
  #[new]
  #[pyo3(
    signature = (model_id, *, device = String::from("auto"), dtype = None, batch_size = None, revision = None, normalize = true),
    text_signature = "(model_id, *, device='auto', dtype=None, batch_size=None, revision=None, normalize=True)"
  )]
  fn new(
    py: Python<'_>,
    model_id: String,
    device: String,
    dtype: Option<String>,
    batch_size: Option<usize>,
    revision: Option<String>,
    normalize: bool,
  ) -> PyResult<Self> {
    let options = Options::parse(py, &device, dtype.as_deref(), None, batch_size, revision)?;
    let builder = convert::configure_common!(candding::ImageEmbedding::builder(model_id), options);
    let inner = py
      .detach(|| builder.normalize(normalize).build())
      .or_raise(py)?;
    Ok(Self { inner })
  }

  #[pyo3(signature = (paths, *, batch_size = None))]
  fn embed<'py>(
    &self,
    py: Python<'py>,
    paths: Vec<PathBuf>,
    batch_size: Option<usize>,
  ) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let rows = py
      .detach(|| self.inner.embed(&paths, batch_size))
      .or_raise(py)?;
    convert::matrix(py, rows, self.inner.dim())
  }

  #[getter]
  fn dim(&self) -> usize {
    self.inner.dim()
  }

  #[getter]
  fn device(&self) -> &'static str {
    candding::device::describe(self.inner.device())
  }

  #[getter]
  fn dtype(&self) -> &'static str {
    self.inner.dtype().as_str()
  }

  #[getter]
  fn weights_dtype(&self) -> &'static str {
    self.inner.weights_dtype().as_str()
  }
}
