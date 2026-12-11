//! `TextEmbedding`: dense vectors as one `(texts, dim)` float32 array per call.

use numpy::PyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::convert;
use crate::convert::Options;
use crate::error::OrRaise;

#[pyclass(module = "candding", frozen)]
pub struct TextEmbedding {
  inner: candding::TextEmbedding,
}

#[pymethods]
impl TextEmbedding {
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
    let builder = convert::configure!(candding::TextEmbedding::builder(model_id), options);
    let builder = builder.normalize(normalize);
    let inner = py.detach(|| builder.build()).or_raise(py)?;
    Ok(Self { inner })
  }

  #[pyo3(signature = (texts, *, task = None, dim = None, batch_size = None))]
  fn embed<'py>(
    &self,
    py: Python<'py>,
    texts: Vec<String>,
    task: Option<&str>,
    dim: Option<usize>,
    batch_size: Option<usize>,
  ) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let rows = py.detach(|| match (task, dim) {
      (Some(task), dim) => self.inner.embed_with_task(&texts, task, dim, batch_size),
      (None, Some(dim)) => self.inner.embed_dim(&texts, dim, batch_size),
      (None, None) => self.inner.embed(&texts, batch_size),
    });
    self.matrix(py, rows.or_raise(py)?, dim)
  }

  /// The Rust API has no call that takes both an instruction and a dim, so neither does this one.
  #[pyo3(signature = (texts, *, instruction = None, dim = None, batch_size = None))]
  fn query_embed<'py>(
    &self,
    py: Python<'py>,
    texts: Vec<String>,
    instruction: Option<String>,
    dim: Option<usize>,
    batch_size: Option<usize>,
  ) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let rows = match (&instruction, dim) {
      (Some(_), Some(_)) => {
        return Err(PyValueError::new_err(
          "query_embed takes an instruction or a dim, not both",
        ));
      }
      (Some(instruction), None) => py.detach(|| {
        self
          .inner
          .query_embed_with_instruction(&texts, instruction, batch_size)
      }),
      (None, Some(dim)) => py.detach(|| self.inner.query_embed_dim(&texts, dim, batch_size)),
      (None, None) => py.detach(|| self.inner.query_embed(&texts, batch_size)),
    };
    self.matrix(py, rows.or_raise(py)?, dim)
  }

  #[pyo3(signature = (texts, *, dim = None, batch_size = None))]
  fn passage_embed<'py>(
    &self,
    py: Python<'py>,
    texts: Vec<String>,
    dim: Option<usize>,
    batch_size: Option<usize>,
  ) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let rows = py.detach(|| match dim {
      Some(dim) => self.inner.passage_embed_dim(&texts, dim, batch_size),
      None => self.inner.passage_embed(&texts, batch_size),
    });
    self.matrix(py, rows.or_raise(py)?, dim)
  }

  #[pyo3(signature = (texts, *, task = None))]
  fn token_count(
    &self,
    py: Python<'_>,
    texts: Vec<String>,
    task: Option<&str>,
  ) -> PyResult<Vec<usize>> {
    py.detach(|| match task {
      Some(task) => self.inner.token_count_with_task(&texts, task),
      None => self.inner.token_count(&texts),
    })
    .or_raise(py)
  }

  #[pyo3(signature = (texts, *, instruction = None))]
  fn query_token_count(
    &self,
    py: Python<'_>,
    texts: Vec<String>,
    instruction: Option<String>,
  ) -> PyResult<Vec<usize>> {
    py.detach(|| match &instruction {
      Some(instruction) => self
        .inner
        .query_token_count_with_instruction(&texts, instruction),
      None => self.inner.query_token_count(&texts),
    })
    .or_raise(py)
  }

  fn passage_token_count(&self, py: Python<'_>, texts: Vec<String>) -> PyResult<Vec<usize>> {
    py.detach(|| self.inner.passage_token_count(&texts))
      .or_raise(py)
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
      "TextEmbedding('{}', device='{}', dtype='{}')",
      self.inner.descriptor().id,
      self.device(),
      self.dtype()
    )
  }
}

impl TextEmbedding {
  fn matrix<'py>(
    &self,
    py: Python<'py>,
    rows: Vec<Vec<f32>>,
    dim: Option<usize>,
  ) -> PyResult<Bound<'py, PyArray2<f32>>> {
    convert::matrix(py, rows, dim.unwrap_or(self.inner.dim()))
  }
}
