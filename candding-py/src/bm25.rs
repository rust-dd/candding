//! `Bm25TextEmbedding`: `Qdrant/bm25`, computed from the text with no model, device or dtype.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::convert;
use crate::sparse::SparseEmbedding;
use crate::sparse::wrap;

#[pyclass(module = "candding", frozen)]
pub struct Bm25TextEmbedding {
  inner: candding::Bm25TextEmbedding,
}

#[pymethods]
impl Bm25TextEmbedding {
  #[new]
  #[pyo3(
    signature = (model_id = String::from("Qdrant/bm25")),
    text_signature = "(model_id='Qdrant/bm25')"
  )]
  fn new(model_id: String) -> PyResult<Self> {
    let inner = candding::Bm25TextEmbedding::builder().build();
    if candding::registry::canonical_id(&model_id) != Some(inner.descriptor().id.as_str()) {
      return Err(PyValueError::new_err(format!(
        "Bm25TextEmbedding computes {}, not '{model_id}'",
        inner.descriptor().id
      )));
    }
    Ok(Self { inner })
  }

  fn embed(&self, py: Python<'_>, texts: Vec<String>) -> Vec<SparseEmbedding> {
    wrap(py.detach(|| self.inner.embed(&texts)))
  }

  fn query_embed(&self, py: Python<'_>, texts: Vec<String>) -> Vec<SparseEmbedding> {
    wrap(py.detach(|| self.inner.query_embed(&texts)))
  }

  fn passage_embed(&self, py: Python<'_>, texts: Vec<String>) -> Vec<SparseEmbedding> {
    wrap(py.detach(|| self.inner.passage_embed(&texts)))
  }

  #[getter]
  fn descriptor<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
    convert::to_python(py, self.inner.descriptor())
  }

  fn __repr__(&self) -> String {
    format!("Bm25TextEmbedding('{}')", self.inner.descriptor().id)
  }
}
