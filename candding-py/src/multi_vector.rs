//! `MultiVectorTextEmbedding`: one `(tokens, dim)` float32 array per text, and their late-interaction score.

use candding::MultiVectorEmbedding;
use numpy::PyArray2;
use numpy::PyReadonlyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::convert;
use crate::convert::Options;
use crate::error::OrRaise;

#[pyclass(module = "candding", frozen)]
pub struct MultiVectorTextEmbedding {
  inner: candding::MultiVectorTextEmbedding,
}

#[pymethods]
impl MultiVectorTextEmbedding {
  #[new]
  #[pyo3(
    signature = (model_id, *, device = String::from("auto"), dtype = None, max_length = None, batch_size = None, revision = None, normalize = true),
    text_signature = "(model_id, *, device='auto', dtype=None, max_length=None, batch_size=None, revision=None, normalize=True)"
  )]
  #[allow(clippy::too_many_arguments)]
  fn new(
    py: Python<'_>,
    model_id: String,
    device: String,
    dtype: Option<String>,
    max_length: Option<usize>,
    batch_size: Option<usize>,
    revision: Option<String>,
    normalize: bool,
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
      candding::MultiVectorTextEmbedding::builder(model_id),
      options
    );
    let builder = builder.normalize(normalize);
    let inner = py.detach(|| builder.build()).or_raise(py)?;
    Ok(Self { inner })
  }

  #[pyo3(signature = (texts, *, batch_size = None))]
  fn embed<'py>(
    &self,
    py: Python<'py>,
    texts: Vec<String>,
    batch_size: Option<usize>,
  ) -> PyResult<Vec<Bound<'py, PyArray2<f32>>>> {
    let rows = py.detach(|| self.inner.embed(&texts, batch_size));
    matrices(py, rows.or_raise(py)?)
  }

  #[pyo3(signature = (texts, *, batch_size = None))]
  fn query_embed<'py>(
    &self,
    py: Python<'py>,
    texts: Vec<String>,
    batch_size: Option<usize>,
  ) -> PyResult<Vec<Bound<'py, PyArray2<f32>>>> {
    let rows = py.detach(|| self.inner.query_embed(&texts, batch_size));
    matrices(py, rows.or_raise(py)?)
  }

  #[pyo3(signature = (texts, *, batch_size = None))]
  fn passage_embed<'py>(
    &self,
    py: Python<'py>,
    texts: Vec<String>,
    batch_size: Option<usize>,
  ) -> PyResult<Vec<Bound<'py, PyArray2<f32>>>> {
    let rows = py.detach(|| self.inner.passage_embed(&texts, batch_size));
    matrices(py, rows.or_raise(py)?)
  }

  fn token_count(&self, py: Python<'_>, texts: Vec<String>) -> PyResult<Vec<usize>> {
    py.detach(|| self.inner.token_count(&texts)).or_raise(py)
  }

  /// MaxSim under this checkpoint's own reduction and masked-row fill, the score its reference ranks by.
  fn score(
    &self,
    py: Python<'_>,
    query: PyReadonlyArray2<'_, f32>,
    document: PyReadonlyArray2<'_, f32>,
  ) -> PyResult<f32> {
    score(py, query, document, self.inner.descriptor())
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
      "MultiVectorTextEmbedding('{}', device='{}', dtype='{}')",
      self.inner.descriptor().id,
      self.device(),
      self.dtype()
    )
  }
}

pub(crate) fn matrices<'py>(
  py: Python<'py>,
  rows: Vec<MultiVectorEmbedding>,
) -> PyResult<Vec<Bound<'py, PyArray2<f32>>>> {
  rows
    .iter()
    .map(|embedding| convert::token_matrix(py, embedding))
    .collect()
}

pub(crate) fn score(
  py: Python<'_>,
  query: PyReadonlyArray2<'_, f32>,
  document: PyReadonlyArray2<'_, f32>,
  descriptor: &candding::MultiVectorDescriptor,
) -> PyResult<f32> {
  let (query, document) = (embedding(&query), embedding(&document));
  if query.dim() != document.dim() {
    return Err(PyValueError::new_err(format!(
      "query rows have {} components and document rows {}",
      query.dim(),
      document.dim()
    )));
  }
  Ok(py.detach(|| {
    candding::multi_vector::late_interaction_score_for(
      descriptor.score_reduction,
      &query,
      &document,
      descriptor.masked_document_row_fill,
    )
  }))
}

/// Copied out of the array, so the score can run without the GIL while Python threads may write to it.
fn embedding(array: &PyReadonlyArray2<'_, f32>) -> MultiVectorEmbedding {
  let view = array.as_array();
  MultiVectorEmbedding::from_rows(
    view.ncols(),
    view.rows().into_iter().map(|row| row.to_vec()),
  )
}
