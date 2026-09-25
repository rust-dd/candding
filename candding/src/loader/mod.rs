//! Discovery of the files inside a model snapshot.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::path::PathBuf;

use serde::Deserialize;

use crate::error::CanddingError;
use crate::error::Result;
use crate::pooling::Pooling;

#[derive(Clone, Debug)]
pub struct ModelFiles {
  pub dir: PathBuf,
  pub config: PathBuf,
  pub tokenizer: PathBuf,
  pub tokenizer_config: Option<PathBuf>,
  pub weights: Vec<PathBuf>,
  pub pooling_config: Option<PathBuf>,
  pub sentence_bert_config: Option<PathBuf>,
  pub modules: Option<PathBuf>,
  pub dense_dirs: Vec<PathBuf>,
  /// `sparse_linear.pt`, `BAAI/bge-m3`'s sparse head weights — a file separate from `weights`, present only when
  /// the snapshot was fetched with it. `None` on a snapshot that predates the hub's own include patterns reaching
  /// this file, or on any checkpoint that does not run `SparseHead::M3Linear`.
  pub sparse_linear: Option<PathBuf>,
  /// `colbert_linear.pt`, `BAAI/bge-m3`'s multi-vector head weights — the same shape as `sparse_linear` above,
  /// resolved the same optional way, and never the same file: the reference library's own loader
  /// (`FlagEmbedding`'s `runner.py`) guards both side heads behind one check that both files exist, so a snapshot
  /// carrying one without the other is exactly the case that guard exists to catch, not a state this field
  /// resolves any differently for.
  pub colbert_linear: Option<PathBuf>,
}

/// `BAAI/bge-m3`'s sparse head weights: the one filename `discover` resolves here and `models::load_sparse` names in its absent-path error, shared so the two production spellings cannot drift apart. `hub::PICKLE_INCLUDE_PATTERNS`'s own copy is deliberately left as a plain literal rather than folded in: that list is a set of download glob patterns sitting next to sibling literals like `"pytorch_model.bin"` and `"*.json"`, a different concern (what to fetch) from this one (what to resolve on disk and name in an error), and a symbolic constant standing out inside an otherwise-literal pattern list would read as more inconsistent than the drift it would close.
pub(crate) const SPARSE_LINEAR_FILENAME: &str = "sparse_linear.pt";

/// `BAAI/bge-m3`'s multi-vector head weights, the counterpart of `SPARSE_LINEAR_FILENAME` above for
/// `colbert_linear.pt`: the one filename `discover` resolves here and `models::load_multi_vector` names in its
/// absent-path error.
pub(crate) const COLBERT_LINEAR_FILENAME: &str = "colbert_linear.pt";

/// `Qdrant/minicoil-v1`'s own three files, resolved by `discover_minicoil_files` against that repository's own
/// snapshot directory rather than by `discover` above: unlike `sparse_linear.pt`, none of these three live beside
/// the encoder's own weights, so they need a second `hub::resolve` call and a directory of their own, not a new
/// optional field on `ModelFiles`.
pub(crate) const MINICOIL_MATRIX_FILENAME: &str = "minicoil.triplet.model.npy";
pub(crate) const MINICOIL_VOCAB_FILENAME: &str = "minicoil.triplet.model.vocab";
pub(crate) const MINICOIL_STOPWORDS_FILENAME: &str = "stopwords.txt";

/// `Qdrant/minicoil-v1`'s own three files, already resolved to real paths on disk.
#[derive(Clone, Debug)]
pub(crate) struct MiniCoilSideFiles {
  pub matrix: PathBuf,
  pub vocab: PathBuf,
  pub stopwords: PathBuf,
}

/// Resolves `SparseHead::MiniCoil`'s own three files against `head_source`'s own snapshot directory — a second
/// directory from the one `discover` operates on, since `Qdrant/minicoil-v1` publishes none of its encoder's
/// weights or config at all. All three are required: a snapshot missing one is incomplete rather than a
/// checkpoint that legitimately has none, unlike `sparse_linear`, which `discover` leaves optional because most
/// repositories never have one to begin with.
pub(crate) fn discover_minicoil_files(head_source_dir: &Path) -> Result<MiniCoilSideFiles> {
  Ok(MiniCoilSideFiles {
    matrix: required(head_source_dir, MINICOIL_MATRIX_FILENAME)?,
    vocab: required(head_source_dir, MINICOIL_VOCAB_FILENAME)?,
    stopwords: required(head_source_dir, MINICOIL_STOPWORDS_FILENAME)?,
  })
}

/// Which pipeline is asking `discover` to validate a repository's `modules.json`. `prithivida/Splade_PP_en_v1` publishes two module types that only the sparse pipeline runs and that the dense pipeline must still refuse, so a validation that did not know which pipeline it was serving could not tell the accepted case from the refused one — the caller has to name itself. The two production callers are `embed::builder::TextEmbeddingBuilder::build` (`Dense`) and `embed::sparse::SparseTextEmbeddingBuilder::build` (`Sparse`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pipeline {
  Dense,
  Sparse,
  /// `embed::rerank::TextCrossEncoderBuilder::build`: runs `RERANK_MODULE_TYPES` and refuses every other type,
  /// since no rerank head runs a `Pooling`, `Dense` or `Normalize` module.
  Rerank,
}

pub fn discover(dir: &Path, pipeline: Pipeline) -> Result<ModelFiles> {
  if !dir.is_dir() {
    return Err(CanddingError::MissingDir(dir.to_path_buf()));
  }
  let modules = optional(dir, "modules.json");
  let dense_dirs = match &modules {
    Some(path) => dense_dirs(dir, &read_modules(path)?, pipeline)?,
    None => Vec::new(),
  };
  Ok(ModelFiles {
    dir: dir.to_path_buf(),
    config: required(dir, "config.json")?,
    tokenizer: required(dir, "tokenizer.json")?,
    tokenizer_config: optional(dir, "tokenizer_config.json"),
    weights: weight_files(dir)?,
    pooling_config: optional(dir, "1_Pooling/config.json"),
    sentence_bert_config: optional(dir, "sentence_bert_config.json"),
    modules,
    dense_dirs,
    sparse_linear: optional(dir, SPARSE_LINEAR_FILENAME),
    colbert_linear: optional(dir, COLBERT_LINEAR_FILENAME),
  })
}

/// The `modules.json` types the dense pipeline runs: three it needs no files for and the `Dense` it loads here. The sparse pipeline accepts these same four names too — `BAAI/bge-m3` reaches the sparse builder over exactly this ordinary, dense-looking list — plus `SPARSE_MODULE_TYPES`.
const DENSE_MODULE_TYPES: [&str; 4] = ["Transformer", "Pooling", "Normalize", "Dense"];

/// The `modules.json` types a reranker's pipeline is made of: the transformer, and the `LogitScore` head the Qwen3
/// rerankers publish as `sentence_transformers.cross_encoder.modules.logit_score.LogitScore`.
const RERANK_MODULE_TYPES: [&str; 2] = ["Transformer", "LogitScore"];

/// The two `modules.json` types only the sparse pipeline runs: `prithivida/Splade_PP_en_v1` publishes exactly `sentence_transformers.sparse_encoder.models.MLMTransformer` and `…SpladePooling`, resolved by `dense_dirs` the same way as the dense names, by the substring after the last `.`.
const SPARSE_MODULE_TYPES: [&str; 2] = ["MLMTransformer", "SpladePooling"];

/// `{n}_Dense` directories named by `modules.json`, in pipeline order; each needs its config and weights. This collection stays dense-only in effect regardless of which pipeline asked: neither sparse module type ever ends in `.Dense`, and SPLADE publishes no such directory at all, so nothing here starts looking for one.
///
/// A type neither pipeline runs is named in an error rather than skipped — that guarantee predates the pipeline parameter and does not change here. `modules.json` is the pipeline the repository publishes, and sentence-transformers also has `LSTM`, `CNN`, `WeightedLayerPooling` and `Asym` modules: one of those between the transformer and the pooling head changes the vectors, and dropping it silently would answer with numbers the repository does not describe.
///
/// Which module types are acceptable beyond that depends on which pipeline is asking. The sparse pipeline's accepted set is `DENSE_MODULE_TYPES` plus `SPARSE_MODULE_TYPES`, not a replacement for the dense set: `BAAI/bge-m3` reaches this function through the sparse builder over an ordinary `Transformer`/`Pooling`/`Normalize` list and must keep loading. The dense pipeline's accepted set does not grow — a module only the sparse pipeline runs reaching the dense pipeline is refused by `CanddingError::SparseOnlyModule`, which names the module and states that the repository publishes a sparse pipeline, so a caller who gets this wrong learns what to do from the message alone rather than from guessing at `UnsupportedModule`.
fn dense_dirs(dir: &Path, modules: &[Module], pipeline: Pipeline) -> Result<Vec<PathBuf>> {
  for module in modules {
    let kind = module.kind.rsplit('.').next().unwrap_or_default();
    if pipeline == Pipeline::Rerank {
      if RERANK_MODULE_TYPES.contains(&kind) {
        continue;
      }
      return Err(CanddingError::UnsupportedModule(module.kind.clone()));
    }
    if DENSE_MODULE_TYPES.contains(&kind) {
      continue;
    }
    if SPARSE_MODULE_TYPES.contains(&kind) {
      if pipeline == Pipeline::Sparse {
        continue;
      }
      return Err(CanddingError::SparseOnlyModule(module.kind.clone()));
    }
    return Err(CanddingError::UnsupportedModule(module.kind.clone()));
  }
  modules
    .iter()
    .filter(|m| m.kind.ends_with(".Dense"))
    .map(|m| {
      let path = dir.join(&m.path);
      required(&path, "config.json")?;
      required(&path, "model.safetensors")?;
      Ok(path)
    })
    .collect()
}

fn required(dir: &Path, name: &str) -> Result<PathBuf> {
  let path = dir.join(name);
  path
    .is_file()
    .then_some(path)
    .ok_or_else(|| CanddingError::MissingFile(dir.join(name)))
}

fn optional(dir: &Path, name: &str) -> Option<PathBuf> {
  let path = dir.join(name);
  path.is_file().then_some(path)
}

#[derive(Deserialize)]
struct WeightIndex {
  weight_map: HashMap<String, String>,
}

/// `model.safetensors`, else every shard named in `model.safetensors.index.json`, else `pytorch_model.bin` for a
/// repository that publishes only a torch pickle, as `BAAI/bge-m3` does.
fn weight_files(dir: &Path) -> Result<Vec<PathBuf>> {
  let single = dir.join("model.safetensors");
  if single.is_file() {
    return Ok(vec![single]);
  }
  let index = dir.join("model.safetensors.index.json");
  if index.is_file() {
    let parsed: WeightIndex = serde_json::from_str(&fs::read_to_string(&index)?)?;
    let shards: BTreeSet<String> = parsed.weight_map.into_values().collect();
    return Ok(shards.into_iter().map(|shard| dir.join(shard)).collect());
  }
  let pickle = dir.join("pytorch_model.bin");
  if pickle.is_file() {
    return Ok(vec![pickle]);
  }
  Err(CanddingError::MissingWeights(dir.to_path_buf()))
}

#[derive(Deserialize)]
struct RawConfig {
  model_type: String,
  #[serde(default)]
  position_embedding_type: Option<String>,
}

/// The architecture key a checkpoint dispatches on: its `config.json` `model_type`, except where two
/// architectures share one. `jinaai/jina-embeddings-v2-*` declares `"model_type": "bert"` in all six
/// repositories and is told apart by `"position_embedding_type": "alibi"`, the field
/// `JinaBertEmbeddings.__init__` reads to decide whether a position table is built at all. This is the single
/// resolution point: `Family::from_model_type` and `models::load_encoder` both branch on what it returns, and two
/// functions that disagree for one architecture is how a dispatch goes stale.
pub fn read_architecture(config: &Path) -> Result<String> {
  let raw: RawConfig = serde_json::from_str(&fs::read_to_string(config)?)?;
  if raw.model_type == "bert" && raw.position_embedding_type.as_deref() == Some("alibi") {
    return Ok("jina_bert".to_string());
  }
  Ok(raw.model_type)
}

/// The `1_Pooling/config.json` modes candding implements; sentence-transformers also has `max_tokens`,
/// `weightedmean_tokens` and `mean_sqrt_len_tokens`.
const POOLING_MODES: [&str; 3] = [
  "pooling_mode_cls_token",
  "pooling_mode_mean_tokens",
  "pooling_mode_lasttoken",
];

/// sentence-transformers `1_Pooling/config.json`; a config that asks for no mode at all is a mean, which is the
/// library's own default.
///
/// A mode candding does not implement is named in an error rather than pooled as a mean: the three it leaves out
/// each return a different vector, so the fallback would answer with numbers the repository does not describe
/// under the name of a model that is right.
pub fn read_pooling(path: &Path) -> Result<Pooling> {
  let raw: BTreeMap<String, serde_json::Value> = serde_json::from_str(&fs::read_to_string(path)?)?;
  let requested = |key: &str| raw.get(key).and_then(serde_json::Value::as_bool) == Some(true);
  let unknown = raw.iter().find(|(key, value)| {
    key.starts_with("pooling_mode_")
      && value.as_bool() == Some(true)
      && !POOLING_MODES.contains(&key.as_str())
  });
  if let Some((mode, _)) = unknown {
    return Err(CanddingError::UnsupportedPooling(mode.clone()));
  }
  Ok(if requested("pooling_mode_cls_token") {
    Pooling::Cls
  } else if requested("pooling_mode_lasttoken") {
    Pooling::LastToken
  } else {
    Pooling::Mean
  })
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct SentenceBertConfig {
  max_seq_length: Option<usize>,
}

/// The sequence length a sentence-transformers repository was trained for, from its `sentence_bert_config.json`.
/// It is the length the model card advertises and is often shorter than the position table: `all-MiniLM-L6-v2`
/// publishes 256 against a table of 512. A repository that omits the key, or writes a zero, has none to offer.
pub fn read_max_seq_length(path: &Path) -> Result<Option<usize>> {
  let cfg: SentenceBertConfig = serde_json::from_str(&fs::read_to_string(path)?)?;
  Ok(cfg.max_seq_length.filter(|&len| len > 0))
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct Module {
  #[serde(rename = "type")]
  pub kind: String,
  #[serde(default)]
  pub path: String,
}

/// Pipeline entries from `modules.json` in order.
pub fn read_modules(path: &Path) -> Result<Vec<Module>> {
  Ok(serde_json::from_str(&fs::read_to_string(path)?)?)
}

pub fn has_normalize(modules: &[Module]) -> bool {
  modules.iter().any(|m| m.kind.ends_with("Normalize"))
}

#[cfg(test)]
mod tests;
