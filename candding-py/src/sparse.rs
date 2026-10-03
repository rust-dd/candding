//! `SparseTextEmbedding`, and `SparseEmbedding`, the row it and `Bm25TextEmbedding` return.

use numpy::PyArray1;
use pyo3::prelude::*;

use crate::convert;
use crate::convert::Options;
use crate::error::OrRaise;

#[pyclass(module = "candding", frozen)]
pub struct SparseEmbedding {
  inner: candding::SparseEmbedding,
}

impl From<candding::SparseEmbedding> for SparseEmbedding {
  fn from(inner: candding::SparseEmbedding) -> Self {
    Self { inner }
  }
}

pub fn wrap(rows: Vec<candding::SparseEmbedding>) -> Vec<SparseEmbedding> {
  rows.into_iter().map(SparseEmbedding::from).collect()
}

#[pymethods]
impl SparseEmbedding {
  #[getter]
  fn indices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
    PyArray1::from_slice(py, &self.inner.indices)
  }

  #[getter]
  fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
    PyArray1::from_slice(py, &self.inner.values)
  }

  fn dot(&self, other: PyRef<'_, Self>) -> f32 {
    self.inner.dot(&other.inner)
  }

  fn __len__(&self) -> usize {
    self.inner.len()
  }

  fn __repr__(&self) -> String {
    format!("SparseEmbedding(len={})", self.inner.len())
  }
}

#[pyclass(module = "candding", frozen)]
pub struct SparseTextEmbedding {
  inner: candding::SparseTextEmbedding,
}

#[pymethods]
impl SparseTextEmbedding {
  #[new]
  #[pyo3(
    signature = (model_id, *, device = String::from("auto"), dtype = None, max_length = None, batch_size = None, revision = None),
    text_signature = "(model_id, *, device='auto', dtype=None, max_length=None, batch_size=None, revision=None)"
  )]
  fn new(
    py: Python<'_>,
    model_id: String,
    device: String,
    dtype: Option<String>,
    max_length: Option<usize>,
    batch_size: Option<usize>,
    revision: Option<String>,
  ) -> PyResult<Self> {
    let options = Options::parse(
      py,
      &device,
      dtype.as_deref(),
      max_length,
      batch_size,
      revision,
    )?;
    let builder = convert::configure!(candding::SparseTextEmbedding::builder(model_id), options);
    let inner = py.detach(|| builder.build()).or_raise(py)?;
    Ok(Self { inner })
  }

  #[pyo3(signature = (texts, *, batch_size = None))]
  fn embed(
    &self,
    py: Python<'_>,
    texts: Vec<String>,
    batch_size: Option<usize>,
  ) -> PyResult<Vec<SparseEmbedding>> {
    let rows = py.detach(|| self.inner.embed(&texts, batch_size));
    Ok(wrap(rows.or_raise(py)?))
  }

  #[pyo3(signature = (texts, *, batch_size = None))]
  fn query_embed(
    &self,
    py: Python<'_>,
    texts: Vec<String>,
    batch_size: Option<usize>,
  ) -> PyResult<Vec<SparseEmbedding>> {
    let rows = py.detach(|| self.inner.query_embed(&texts, batch_size));
    Ok(wrap(rows.or_raise(py)?))
  }

  #[pyo3(signature = (texts, *, batch_size = None))]
  fn passage_embed(
    &self,
    py: Python<'_>,
    texts: Vec<String>,
    batch_size: Option<usize>,
  ) -> PyResult<Vec<SparseEmbedding>> {
    let rows = py.detach(|| self.inner.passage_embed(&texts, batch_size));
    Ok(wrap(rows.or_raise(py)?))
  }

  fn token_count(&self, py: Python<'_>, texts: Vec<String>) -> PyResult<Vec<usize>> {
    py.detach(|| self.inner.token_count(&texts)).or_raise(py)
  }

  #[getter]
  fn max_length(&self) -> usize {
    self.inner.max_length()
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

  #[getter]
  fn descriptor<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
    convert::to_python(py, self.inner.descriptor())
  }

  fn __repr__(&self) -> String {
    format!(
      "SparseTextEmbedding('{}', device='{}', dtype='{}')",
      self.inner.descriptor().id,
      self.device(),
      self.dtype()
    )
  }
}
