//! `TextCrossEncoder`: `(document index, score)` pairs, best first.

use std::cmp::Reverse;

use pyo3::prelude::*;

use crate::convert;
use crate::convert::Options;
use crate::error::OrRaise;

#[pyclass(module = "candding", frozen)]
pub struct TextCrossEncoder {
  inner: candding::TextCrossEncoder,
}

#[pymethods]
impl TextCrossEncoder {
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
    let builder = convert::configure!(candding::TextCrossEncoder::builder(model_id), options);
    let inner = py.detach(|| builder.build()).or_raise(py)?;
    Ok(Self { inner })
  }

  /// Ties keep their input order and a NaN ranks last, as `RerankScore` orders them.
  #[pyo3(signature = (query, documents, *, instruction = None, batch_size = None))]
  fn rerank(
    &self,
    py: Python<'_>,
    query: String,
    documents: Vec<String>,
    instruction: Option<String>,
    batch_size: Option<usize>,
  ) -> PyResult<Vec<(usize, f32)>> {
    let scores = py
      .detach(|| match &instruction {
        Some(instruction) => {
          self
            .inner
            .rerank_with_instruction(&query, &documents, instruction, batch_size)
        }
        None => self.inner.rerank(&query, &documents, batch_size),
      })
      .or_raise(py)?;
    let mut ranked: Vec<_> = scores.into_iter().enumerate().collect();
    ranked.sort_by_key(|&(_, score)| Reverse(score));
    Ok(
      ranked
        .into_iter()
        .map(|(index, score)| (index, score.value()))
        .collect(),
    )
  }

  #[pyo3(signature = (query, documents, *, instruction = None))]
  fn pair_token_count(
    &self,
    py: Python<'_>,
    query: String,
    documents: Vec<String>,
    instruction: Option<String>,
  ) -> PyResult<Vec<usize>> {
    py.detach(|| match &instruction {
      Some(instruction) => {
        self
          .inner
          .pair_token_count_with_instruction(&query, &documents, instruction)
      }
      None => self.inner.pair_token_count(&query, &documents),
    })
    .or_raise(py)
  }

  fn pair_window_count(
    &self,
    py: Python<'_>,
    query: String,
    documents: Vec<String>,
  ) -> PyResult<Vec<usize>> {
    py.detach(|| self.inner.pair_window_count(&query, &documents))
      .or_raise(py)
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
      "TextCrossEncoder('{}', device='{}', dtype='{}')",
      self.inner.descriptor().id,
      self.device(),
      self.dtype()
    )
  }
}
