use std::path::PathBuf;

use numpy::PyArray2;
use numpy::PyReadonlyArray2;
use pyo3::prelude::*;

use crate::convert;
use crate::convert::Options;
use crate::error::OrRaise;
use crate::multi_vector;

/// Document page and text query embeddings for late-interaction retrieval.
#[pyclass(module = "candding", frozen)]
pub struct MultiVectorImageEmbedding {
  inner: candding::MultiVectorImageEmbedding,
}

#[pymethods]
impl MultiVectorImageEmbedding {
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
    let builder = convert::configure!(
      candding::MultiVectorImageEmbedding::builder(model_id),
      options
    );
    let inner = py.detach(|| builder.build()).or_raise(py)?;
    Ok(Self { inner })
  }

  /// One float32 matrix of shape (page tokens, dim) per PNG or JPEG path.
  #[pyo3(signature = (paths, *, batch_size = None))]
  fn embed<'py>(
    &self,
    py: Python<'py>,
    paths: Vec<PathBuf>,
    batch_size: Option<usize>,
  ) -> PyResult<Vec<Bound<'py, PyArray2<f32>>>> {
    let rows = py
      .detach(|| self.inner.embed(&paths, batch_size))
      .or_raise(py)?;
    multi_vector::matrices(py, rows)
  }

  /// One float32 matrix of shape (query tokens, dim) per query.
  #[pyo3(signature = (texts, *, batch_size = None))]
  fn query_embed<'py>(
    &self,
    py: Python<'py>,
    texts: Vec<String>,
    batch_size: Option<usize>,
  ) -> PyResult<Vec<Bound<'py, PyArray2<f32>>>> {
    let rows = py
      .detach(|| self.inner.query_embed(&texts, batch_size))
      .or_raise(py)?;
    multi_vector::matrices(py, rows)
  }

  fn query_token_count(&self, py: Python<'_>, texts: Vec<String>) -> PyResult<Vec<usize>> {
    py.detach(|| self.inner.query_token_count(&texts))
      .or_raise(py)
  }

  /// Sums the best page-token match for each query token.
  fn score(
    &self,
    py: Python<'_>,
    query: PyReadonlyArray2<'_, f32>,
    document: PyReadonlyArray2<'_, f32>,
  ) -> PyResult<f32> {
    multi_vector::score(py, query, document, self.inner.descriptor())
  }

  #[getter]
  fn dim(&self) -> usize {
    self.inner.dim()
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

  /// Stored precision of the language tower. The CPU keeps its vision tower in float32.
  #[getter]
  fn weights_dtype(&self) -> &'static str {
    self.inner.weights_dtype().as_str()
  }

  /// Arithmetic precision used by the page and query encoders.
  #[getter]
  fn compute_dtype(&self) -> &'static str {
    self.inner.compute_dtype().as_str()
  }

  #[getter]
  fn descriptor<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
    convert::to_python(py, self.inner.descriptor())
  }
}
