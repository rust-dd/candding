//! The `candding._candding` extension exposes the model types to Python and NumPy.

mod bm25;
mod catalog;
mod convert;
mod dense;
mod error;
mod image;
mod multi_vector;
mod page;
mod rerank;
mod sparse;

use pyo3::prelude::*;

#[pymodule]
fn _candding(m: &Bound<'_, PyModule>) -> PyResult<()> {
  m.add("__version__", env!("CARGO_PKG_VERSION"))?;
  m.add("CanddingError", m.py().get_type::<error::CanddingError>())?;
  m.add_class::<bm25::Bm25TextEmbedding>()?;
  m.add_class::<dense::TextEmbedding>()?;
  m.add_class::<image::ImageEmbedding>()?;
  m.add_class::<multi_vector::MultiVectorTextEmbedding>()?;
  m.add_class::<page::MultiVectorImageEmbedding>()?;
  m.add_class::<rerank::TextCrossEncoder>()?;
  m.add_class::<sparse::SparseEmbedding>()?;
  m.add_class::<sparse::SparseTextEmbedding>()?;
  m.add_function(wrap_pyfunction!(catalog::describe, m)?)?;
  m.add_function(wrap_pyfunction!(catalog::list_models, m)?)?;
  Ok(())
}
