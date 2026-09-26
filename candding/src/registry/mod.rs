//! Built-in model descriptors.

mod bert;
mod entry;
mod gemma3;
mod gte_new;
mod jina_bert;
mod modernbert;
mod mpnet;
pub mod multi_vector;
mod nomic_bert;
mod qwen3;
pub mod rerank;
pub mod sparse;
mod support;
mod xlm_roberta;

use candle_core::DType;
use entry::Entry;
use serde::Deserialize;
use serde::Serialize;
pub(crate) use support::Backend;
pub use support::BackendSupport;
pub(crate) use support::CellException;
pub use support::DtypeBackendSupport;
pub(crate) use support::DtypeSupport;
pub use support::Support;
use support::dtype_serde;

use crate::pooling::Pooling;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Family {
  Bert,
  Gemma3,
  GteNew,
  JinaBert,
  // Automatic snake_case would split this into "modern_bert"; the HF `model_type` and the page name are one word.
  #[serde(rename = "modernbert")]
  ModernBert,
  Mpnet,
  NomicBert,
  Qwen3,
  XlmRoberta,
  /// `jinaai/jina-colbert-v2`'s own encoder (`models::xlm_roberta_flash`): fused query/key/value projections,
  /// rotary positions with no learned table, and post-norm blocks — a family `from_model_type` below has no
  /// entry for, deliberately: this checkpoint's own `config.json` carries no `model_type` field at all, unlike
  /// every family this crate dispatches by that key, so there is no string to map from and none is invented here.
  /// Reached only through `registry::multi_vector::MultiVectorEntry::family`, a compile-time constant on that one
  /// entry, and through `models::load_multi_vector`'s own `MultiVectorHead::JinaColbert` arm, which parses this
  /// checkpoint's config directly into `XlmRobertaFlashConfig` rather than through `models::load_encoder`'s
  /// string-keyed dispatch — the same way `SparseHead::Bm42`/`MiniCoil` already bypass that dispatch for a
  /// concrete type it cannot return. The only catalog family with no dense entry: it never reaches
  /// `registry::entries()` or `Family::from_model_type` at all.
  XlmRobertaFlash,
}

impl Family {
  /// Maps the architecture key to a family. The key is the checkpoint's `config.json` `model_type` except where
  /// two architectures share one, which `loader::read_architecture` resolves: `jina_bert` is a `model_type` of
  /// `bert` with `"position_embedding_type": "alibi"`. `Family::XlmRobertaFlash` has no arm here: its own
  /// checkpoint carries no `model_type` to resolve, so registering one would invent a key nothing in the file
  /// publishes rather than read one — see that variant's own doc.
  pub fn from_model_type(model_type: &str) -> Option<Family> {
    match model_type {
      "bert" => Some(Family::Bert),
      "gemma3_text" => Some(Family::Gemma3),
      "jina_bert" => Some(Family::JinaBert),
      "modernbert" => Some(Family::ModernBert),
      "mpnet" => Some(Family::Mpnet),
      "new" => Some(Family::GteNew),
      "nomic_bert" => Some(Family::NomicBert),
      "qwen3" => Some(Family::Qwen3),
      "xlm-roberta" => Some(Family::XlmRoberta),
      _ => None,
    }
  }
}

/// How a repository publishes its encoder weights. Among the dense entries, `BAAI/bge-m3` is the only pickle:
/// its file list has `pytorch_model.bin` and an ONNX export and no safetensors at all, and eight other dense
/// repositories publish a root `pytorch_model.bin` beside their safetensors, which is why the extra include
/// pattern is per entry rather than global. The sparse catalog (`registry::sparse`) carries a second pickle-only
/// repository, `prithivida/Splade_PP_en_v1`, which publishes no safetensors either — so "the catalog's only
/// pickle" stopped being true the moment that entry was registered, and `weights_format` below has to consult
/// every catalog rather than the dense one alone.
///
/// `Npy` is the third: a raw NumPy array with no framework tensor names at all, `weights::npy` reads it as one
/// unnamed tensor rather than through a `VarBuilder`. `Qdrant/minicoil-v1` ships its sparse head this way.
///
/// `NoWeights` is the fourth, and it is not a fourth file format: it says there is no weight file at all, for a
/// head whose own catalog record names one it never reads (`Qdrant/bm25`'s own `model_file="mock.file"`). Every
/// other variant answers "what shape are the bytes this port loads"; this one answers "there are no bytes this
/// port loads," which is a different question, not a missing case of the same one. `hub::include_patterns`
/// answers it with no patterns at all, and `candding-cli fetch` never reaches that function for an id this format
/// names — it recognizes the format first and explains itself instead of downloading nothing that looks like
/// something.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightsFormat {
  Safetensors,
  Pickle,
  Npy,
  NoWeights,
}

/// The weight format of an id any of the four registries carries; an id none of them carries is assumed to
/// publish safetensors. `candding-cli`'s `fetch` command keys its include patterns off this function alone (it
/// has no reason to know which registry an id lives in), so an id that fell through to the fallback would
/// silently choose the wrong include patterns and fetch a snapshot that looks complete and cannot load — the
/// exact failure `prithivida/Splade_PP_en_v1` hit before this function consulted the sparse registry. See
/// `registered_weights_format` for the order the registries are consulted in.
pub fn weights_format(id: &str) -> WeightsFormat {
  registered_weights_format(id).unwrap_or(WeightsFormat::Safetensors)
}

/// The dense, sparse, multi-vector and rerank registries in that order, then `sparse::head_source_format`, which
/// answers for an id that is no registry's own entry but the second repository one entry's head reads its extra
/// files from (`Qdrant/minicoil-v1`, named by the MiniCOIL entry's `head_source`), so fetching that id directly
/// still chooses the include patterns its files need. `None` only for an id none of those carries.
fn registered_weights_format(id: &str) -> Option<WeightsFormat> {
  entry_for(id)
    .map(|entry| entry.weights)
    .or_else(|| sparse::lookup(id).map(|d| d.weights))
    .or_else(|| multi_vector::lookup(id).map(|d| d.weights))
    .or_else(|| rerank::lookup(id).map(|d| d.weights))
    .or_else(|| sparse::head_source_format(id))
}

/// The registry's own spelling of an id any of the four registries carries, and the single place ids are
/// compared. The hub cache keys a repository by its directory name, which is case-sensitive, while this match is
/// not: a caller's variant spelling has to be replaced with the canonical one before anything resolves or
/// downloads, or the variant fetches a second copy of a repository the cache already holds. An id more than one
/// registry carries is spelled the same in each (`tests::lookups` checks it), so the order consulted does not
/// change the answer.
pub fn canonical_id(id: &str) -> Option<&'static str> {
  entry_for(id)
    .map(|entry| entry.id)
    .or_else(|| sparse::canonical_id(id))
    .or_else(|| multi_vector::canonical_id(id))
    .or_else(|| rerank::canonical_id(id))
}

fn entry_for(id: &str) -> Option<&'static Entry> {
  entries().find(|entry| entry.id.eq_ignore_ascii_case(id))
}

/// A catalog other than the dense one, named by `other_catalog` for an id only such a catalog carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OtherCatalog {
  /// A `registry::sparse` entry that runs an encoder.
  Sparse,
  /// `registry::sparse`'s `SparseComputation::Computed` entry, `Qdrant/bm25`, which has a builder of its own.
  Bm25,
  MultiVector,
  Rerank,
}

impl OtherCatalog {
  pub(crate) fn name(self) -> &'static str {
    match self {
      OtherCatalog::Sparse | OtherCatalog::Bm25 => "sparse",
      OtherCatalog::MultiVector => "multi-vector",
      OtherCatalog::Rerank => "rerank",
    }
  }

  /// The builder that loads an entry of this catalog, and the command that runs it where the CLI has one.
  pub(crate) fn entry_point(self) -> &'static str {
    match self {
      OtherCatalog::Sparse => "`SparseTextEmbedding::builder` (`candding embed --sparse`)",
      OtherCatalog::Bm25 => "`Bm25TextEmbedding::builder`",
      OtherCatalog::MultiVector => {
        "`MultiVectorTextEmbedding::builder` (`candding embed --multi-vector`)"
      }
      OtherCatalog::Rerank => "`TextCrossEncoder::builder` (`candding rerank`)",
    }
  }
}

/// The catalog that registers `id` when the dense one does not, checked in the order sparse, multi-vector,
/// rerank. `None` for an id the dense catalog carries, which the dense builder serves, and for an id no catalog
/// carries, which it loads as an unregistered snapshot.
pub(crate) fn other_catalog(id: &str) -> Option<OtherCatalog> {
  if entry_for(id).is_some() {
    return None;
  }
  if let Some(descriptor) = sparse::lookup(id) {
    return Some(match descriptor.computation {
      sparse::SparseComputation::Computed => OtherCatalog::Bm25,
      sparse::SparseComputation::Encoded => OtherCatalog::Sparse,
    });
  }
  if multi_vector::lookup(id).is_some() {
    return Some(OtherCatalog::MultiVector);
  }
  rerank::lookup(id).map(|_| OtherCatalog::Rerank)
}

/// Whether a registered id computes `dtype` correctly only on an accelerator: `BackendSupport::needs_accelerator`
/// over the descriptor's own `dtype_backends` row, the row the builder refuses from, for a caller that wants only
/// that question answered and not the richer structure. BF16 therefore reads `true` wherever Metal verifies it,
/// since the processor refuses BF16 for every entry. An id outside the registry has no entry to consult and is
/// assumed fine, exactly as `weights_format` assumes safetensors.
pub fn dtype_needs_accelerator(id: &str, dtype: DType) -> bool {
  entry_for(id).is_some_and(|entry| {
    entry
      .descriptor()
      .dtype_backends
      .row(dtype)
      .needs_accelerator()
  })
}

/// Everything the library needs to know about a model beyond its weights.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelDescriptor {
  pub id: String,
  pub family: Family,
  pub dim: usize,
  pub default_max_length: usize,
  pub pooling: Pooling,
  pub normalize: bool,
  pub query_template: Option<String>,
  pub passage_template: Option<String>,
  pub default_instruction: Option<String>,
  pub dense_dirs: Vec<String>,
  pub mrl: bool,
  pub layer_norm_after_pooling: bool,
  pub license: String,
  pub size_gb: f32,
  pub gated: bool,
  pub phase: u8,
  pub backends: BackendSupport,
  /// The dtype the builder loads when the caller sets none; BF16 on CPU falls back to F32.
  #[serde(with = "dtype_serde")]
  pub default_dtype: DType,
  /// Per-dtype support broken down by device, the shape every catalog's descriptor carries (see
  /// `DtypeBackendSupport`'s own doc). `DtypeBackendSupport::derive` builds every field from the entry's own
  /// `dtypes`, model-wide backends and `accel_only_dtypes`, so a caller reading this never sees information the
  /// entry literal does not already state.
  pub dtype_backends: DtypeBackendSupport,
}

/// Case-insensitive lookup by repository id.
pub fn lookup(id: &str) -> Option<ModelDescriptor> {
  entry_for(id).map(Entry::descriptor)
}

pub fn all() -> Vec<ModelDescriptor> {
  entries().map(Entry::descriptor).collect()
}

pub fn by_phase(phase: u8) -> Vec<ModelDescriptor> {
  entries()
    .filter(|entry| entry.phase == phase)
    .map(Entry::descriptor)
    .collect()
}

fn entries() -> impl Iterator<Item = &'static Entry> {
  bert::ENTRIES
    .iter()
    .chain(qwen3::ENTRIES.iter())
    .chain(gemma3::ENTRIES.iter())
    .chain(xlm_roberta::ENTRIES.iter())
    .chain(mpnet::ENTRIES.iter())
    .chain(jina_bert::ENTRIES.iter())
    .chain(nomic_bert::ENTRIES.iter())
    .chain(modernbert::ENTRIES.iter())
    .chain(gte_new::ENTRIES.iter())
}

#[cfg(test)]
mod tests;
