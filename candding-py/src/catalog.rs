//! `list_models` and `describe`: the registry's descriptors, statuses per device and dtype included, as dicts.

use candding::registry;
use pyo3::exceptions::PyRuntimeError;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde_json::Value;

use crate::convert;

struct Catalog {
  kind: &'static str,
  all: fn() -> serde_json::Result<Value>,
  lookup: fn(&str) -> serde_json::Result<Option<Value>>,
}

/// Named as `candding list-models --json` names its arrays.
const CATALOGS: [Catalog; 4] = [
  Catalog {
    kind: "dense",
    all: || serde_json::to_value(registry::dense::all()),
    lookup: |id| {
      registry::dense::lookup(id)
        .map(serde_json::to_value)
        .transpose()
    },
  },
  Catalog {
    kind: "sparse",
    all: || serde_json::to_value(registry::sparse::all()),
    lookup: |id| {
      registry::sparse::lookup(id)
        .map(serde_json::to_value)
        .transpose()
    },
  },
  Catalog {
    kind: "multi_vector",
    all: || serde_json::to_value(registry::multi_vector::all()),
    lookup: |id| {
      registry::multi_vector::lookup(id)
        .map(serde_json::to_value)
        .transpose()
    },
  },
  Catalog {
    kind: "rerank",
    all: || serde_json::to_value(registry::rerank::all()),
    lookup: |id| {
      registry::rerank::lookup(id)
        .map(serde_json::to_value)
        .transpose()
    },
  },
];

/// Every entry as its descriptor's fields plus `kind`, the catalog it sits in.
#[pyfunction]
#[pyo3(signature = (kind = None))]
pub fn list_models(py: Python<'_>, kind: Option<String>) -> PyResult<Bound<'_, PyAny>> {
  if let Some(kind) = &kind
    && !CATALOGS.iter().any(|catalog| catalog.kind == kind)
  {
    return Err(PyValueError::new_err(format!(
      "kind must be None, 'dense', 'sparse', 'multi_vector' or 'rerank', not '{kind}'"
    )));
  }
  let mut models = Vec::new();
  for catalog in &CATALOGS {
    if kind.as_deref().is_some_and(|kind| kind != catalog.kind) {
      continue;
    }
    let Value::Array(entries) = (catalog.all)().map_err(json_error)? else {
      unreachable!("a Vec serializes to an array")
    };
    for mut entry in entries {
      if let Value::Object(fields) = &mut entry {
        fields.insert("kind".to_string(), Value::from(catalog.kind));
      }
      models.push(entry);
    }
  }
  convert::to_python(py, &models)
}

/// One descriptor per catalog that carries `model_id`, keyed by catalog: `BAAI/bge-m3` sits in three.
#[pyfunction]
pub fn describe(py: Python<'_>, model_id: String) -> PyResult<Bound<'_, PyAny>> {
  let mut found = serde_json::Map::new();
  for catalog in &CATALOGS {
    if let Some(descriptor) = (catalog.lookup)(&model_id).map_err(json_error)? {
      found.insert(catalog.kind.to_string(), descriptor);
    }
  }
  if found.is_empty() {
    return Err(PyValueError::new_err(format!(
      "'{model_id}' is in no catalog; list_models() lists every registered model"
    )));
  }
  convert::to_python(py, &found)
}

fn json_error(error: serde_json::Error) -> PyErr {
  PyRuntimeError::new_err(error.to_string())
}
