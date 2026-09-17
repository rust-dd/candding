//! Built-in model descriptors.

mod bert;
mod entry;
mod gemma3;
mod gte_new;
mod jina_bert;
mod modernbert;
mod mpnet;
mod nomic_bert;
mod qwen3;
pub mod sparse;
mod xlm_roberta;

use candle_core::DType;
use entry::Entry;
use serde::Deserialize;
use serde::Serialize;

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
}

impl Family {
  /// Maps the architecture key to a family. The key is the checkpoint's `config.json` `model_type` except where
  /// two architectures share one, which `loader::read_architecture` resolves: `jina_bert` is a `model_type` of
  /// `bert` with `"position_embedding_type": "alibi"`.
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
/// both lists rather than the dense one alone.
///
/// `Npy` is the third: a raw NumPy array with no framework tensor names at all, `weights::npy` reads it as one
/// unnamed tensor rather than through a `VarBuilder`. `Qdrant/minicoil-v1` ships its sparse head this way; no
/// entry declares `Npy` yet, only the reader and this case of the enum do.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightsFormat {
  Safetensors,
  Pickle,
  Npy,
}

/// The weight format of a registered id, dense or sparse; an id in neither registry is assumed to publish
/// safetensors. `candding-cli`'s `fetch` command keys its include patterns off this function alone (it has no
/// reason to know which registry an id lives in), so a sparse-only id that fell through to the dense-only
/// fallback would silently choose the wrong include patterns and fetch a snapshot that looks complete and
/// cannot load — the exact failure `prithivida/Splade_PP_en_v1` hit before this function learned to check
/// `sparse::lookup` too. A third fallback, `sparse::head_source_format`, answers for an id that is neither
/// registry's own entry id at all but the second repository one entry's head reads its extra files from —
/// `Qdrant/minicoil-v1`, which `SparseEntry::head_source` names beside `jinaai/jina-embeddings-v2-small-en`'s own
/// entry — so fetching that id directly still chooses the include patterns its files actually need instead of
/// the safetensors default, which would fetch nothing this port can read at all.
pub fn weights_format(id: &str) -> WeightsFormat {
  entry_for(id)
    .map(|entry| entry.weights)
    .or_else(|| sparse::lookup(id).map(|d| d.weights))
    .or_else(|| sparse::head_source_format(id))
    .unwrap_or(WeightsFormat::Safetensors)
}

/// The registry's own spelling of an id it carries, and the single place ids are compared. The hub cache keys a
/// repository by its directory name, which is case-sensitive, while this match is not: a caller's variant
/// spelling has to be replaced with the canonical one before anything resolves or downloads, or the variant
/// fetches a second copy of a repository the cache already holds.
pub fn canonical_id(id: &str) -> Option<&'static str> {
  entry_for(id).map(|entry| entry.id)
}

fn entry_for(id: &str) -> Option<&'static Entry> {
  entries().find(|entry| entry.id.eq_ignore_ascii_case(id))
}

/// Whether a registered id computes `dtype` correctly only on an accelerator. `DtypeSupport` is per dtype and
/// `Support` is per device with no cross product between them, so this is the one combination neither can express;
/// an id outside the registry has no entry to consult and is assumed fine, exactly as `weights_format` assumes
/// safetensors.
pub fn dtype_needs_accelerator(id: &str, dtype: DType) -> bool {
  entry_for(id).is_some_and(|entry| entry.accel_only_dtypes.contains(&dtype))
}

/// Whether a model's output has been checked on a backend or in a dtype with the golden or parity suites.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Support {
  Verified,
  Pending,
  Untested,
  /// Checked and found not to work: the run missed the tolerance or the combination cannot execute.
  Unsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendSupport {
  pub cpu: Support,
  pub metal: Support,
  pub cuda: Support,
}

impl BackendSupport {
  /// Descriptors built from a snapshot rather than the registry start unverified everywhere.
  pub fn untested() -> Self {
    Self {
      cpu: Support::Untested,
      metal: Support::Untested,
      cuda: Support::Untested,
    }
  }
}

/// Per-dtype verification status; the golden suite runs each Phase 1 model in every dtype candle can load.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DtypeSupport {
  pub f32: Support,
  pub f16: Support,
  pub bf16: Support,
}

impl DtypeSupport {
  pub const fn untested() -> Self {
    Self {
      f32: Support::Untested,
      f16: Support::Untested,
      bf16: Support::Untested,
    }
  }

  /// A new entry before its first golden run; `registry/tests/mod.rs` asserts unconditionally that no entry is left this way, so a milestone's last task fails loudly if it forgot a flip.
  pub const fn pending() -> Self {
    Self {
      f32: Support::Pending,
      f16: Support::Pending,
      bf16: Support::Pending,
    }
  }

  /// Every dtype measured against the reference: the BERT, Qwen3, XLM-RoBERTa, MPNet, JinaBERT, NomicBERT and ModernBERT entries.
  pub const fn verified() -> Self {
    Self {
      f32: Support::Verified,
      f16: Support::Verified,
      bf16: Support::Verified,
    }
  }

  pub fn status(&self, dtype: DType) -> Support {
    match dtype {
      DType::F16 => self.f16,
      DType::BF16 => self.bf16,
      _ => self.f32,
    }
  }
}

/// `DType` as the lowercase name the CLI, the JSON and the docs use; only the three float dtypes are descriptor values.
mod dtype_serde {
  use candle_core::DType;
  use serde::Deserialize;
  use serde::Deserializer;
  use serde::Serializer;

  pub fn serialize<S: Serializer>(dtype: &DType, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(dtype.as_str())
  }

  pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<DType, D::Error> {
    let name = String::deserialize(deserializer)?;
    match name.as_str() {
      "f32" => Ok(DType::F32),
      "f16" => Ok(DType::F16),
      "bf16" => Ok(DType::BF16),
      other => Err(serde::de::Error::custom(format!(
        "unsupported model dtype `{other}`; expected f32, f16 or bf16"
      ))),
    }
  }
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
  pub dtypes: DtypeSupport,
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
