//! `CanddingError`, the exception every library failure raises, with the Rust variant's name as `kind`.

use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;

create_exception!(candding, CanddingError, PyException);

pub fn raise(py: Python<'_>, error: candding::CanddingError) -> PyErr {
  // A derived `Debug` starts with the variant name, so a new variant needs no change here.
  let debug = format!("{error:?}");
  let kind = debug
    .split(|c: char| !c.is_ascii_alphanumeric())
    .next()
    .unwrap_or_default();
  let raised = CanddingError::new_err(error.to_string());
  match raised.value(py).setattr("kind", kind) {
    Ok(()) => raised,
    Err(failed) => failed,
  }
}

pub trait OrRaise<T> {
  fn or_raise(self, py: Python<'_>) -> PyResult<T>;
}

impl<T> OrRaise<T> for candding::Result<T> {
  fn or_raise(self, py: Python<'_>) -> PyResult<T> {
    self.map_err(|error| raise(py, error))
  }
}
