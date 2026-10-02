use anyhow::Result;
use anyhow::bail;
use candding::registry;
use candding::registry::multi_vector;
use candding::registry::rerank;
use candding::registry::sparse;

use crate::cli::ListModelsArgs;

mod tables;

/// The rows one invocation lists from each of the four catalogs: every entry, or one phase's from each catalog
/// alike, so the text tables and `--json` always agree on what `--phase` selected.
struct Catalogs {
  dense: Vec<registry::ModelDescriptor>,
  sparse: Vec<sparse::SparseDescriptor>,
  multi_vector: Vec<multi_vector::MultiVectorDescriptor>,
  rerank: Vec<rerank::RerankDescriptor>,
}

impl Catalogs {
  fn is_empty(&self) -> bool {
    self.dense.is_empty()
      && self.sparse.is_empty()
      && self.multi_vector.is_empty()
      && self.rerank.is_empty()
  }
}

fn catalogs(phase: Option<u8>) -> Catalogs {
  match phase {
    Some(phase) => Catalogs {
      dense: registry::dense::by_phase(phase),
      sparse: sparse::by_phase(phase),
      multi_vector: multi_vector::by_phase(phase),
      rerank: rerank::by_phase(phase),
    },
    None => Catalogs {
      dense: registry::dense::all(),
      sparse: sparse::all(),
      multi_vector: multi_vector::all(),
      rerank: rerank::all(),
    },
  }
}

pub fn run(args: ListModelsArgs) -> Result<()> {
  println!("{}", output(&args)?);
  Ok(())
}

/// What `run` prints: the JSON, or the tables that have rows, blank-line separated. A phase no catalog carries is
/// an error, as `fetch phase:N` makes it one, rather than an empty output that exits 0.
fn output(args: &ListModelsArgs) -> Result<String> {
  let catalogs = catalogs(args.phase);
  if let Some(phase) = args.phase
    && catalogs.is_empty()
  {
    bail!("no registered model has phase {phase}");
  }
  if args.json {
    let value = json_value(
      &catalogs.dense,
      &catalogs.sparse,
      &catalogs.multi_vector,
      &catalogs.rerank,
    )?;
    return Ok(serde_json::to_string_pretty(&value)?);
  }
  let tables: Vec<String> = [
    tables::dense_table(&catalogs.dense),
    tables::sparse_table(&catalogs.sparse),
    tables::multi_vector_table(&catalogs.multi_vector),
    tables::rerank_table(&catalogs.rerank),
  ]
  .into_iter()
  .flatten()
  .collect();
  Ok(tables.join("\n\n"))
}

/// `--json`'s own shape: four sibling arrays, `dense`, `sparse`, `multi_vector` and `rerank`, one per catalog,
/// the same split the text output prints as four tables. A row from one catalog has fields no other catalog's
/// rows carry (`dim`, `vocab_size`, `projection_out`, `score_activation`), so merging them would make every
/// consumer tolerate absent fields or re-derive which catalog a row came from. Every array carries its
/// descriptors' fields exactly as the registry serializes them, nothing rewritten. `models-json.ts` is this
/// command's only JSON consumer; `scripts/gen_reference.py` never runs it.
fn json_value(
  models: &[registry::ModelDescriptor],
  sparse_models: &[sparse::SparseDescriptor],
  multi_vector_models: &[multi_vector::MultiVectorDescriptor],
  rerank_models: &[rerank::RerankDescriptor],
) -> Result<serde_json::Value> {
  let mut fields = serde_json::Map::new();
  fields.insert("dense".to_string(), serde_json::to_value(models)?);
  fields.insert("sparse".to_string(), serde_json::to_value(sparse_models)?);
  fields.insert(
    "multi_vector".to_string(),
    serde_json::to_value(multi_vector_models)?,
  );
  fields.insert("rerank".to_string(), serde_json::to_value(rerank_models)?);
  Ok(serde_json::Value::Object(fields))
}

#[cfg(test)]
mod tests;
