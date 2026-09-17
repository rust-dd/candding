//! Compact static form of a sparse catalog entry, and its public runtime form.

use candle_core::DType;
use serde::Deserialize;
use serde::Serialize;

use crate::models::SparseHead;
use crate::registry::BackendSupport;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;

/// Compact static form of a sparse catalog entry, parallel to `registry::Entry`: no pooling, no templates and no
/// `dense_dirs`, because a sparse head's own forward pass is the whole postprocessing step — there is no separate
/// pooling stage outside it to describe.
pub(crate) struct SparseEntry {
  pub id: &'static str,
  pub family: Family,
  pub head: SparseHead,
  pub vocab_size: usize,
  pub default_max_length: usize,
  pub cpu: Support,
  pub metal: Support,
  pub cuda: Support,
  pub dtypes: DtypeSupport,
  pub license: &'static str,
  pub size_gb: f32,
  pub phase: u8,
  pub weights: WeightsFormat,
  pub gated: bool,
  /// Dtypes this checkpoint computes correctly on an accelerator and not on the CPU, the sparse counterpart of
  /// `registry::Entry::accel_only_dtypes`: `DtypeSupport` is per dtype and `Support` is per device, with no cross
  /// product between them, so this is the one combination neither can say on its own. Off `SparseDescriptor` for
  /// the same reason `registry::Entry`'s own field is off `ModelDescriptor` — the JSON schema, the website types
  /// and the generated table do not change for one model, and no second sparse entry needs it yet.
  ///
  /// The case it exists for is `BAAI/bge-m3`'s own F16: candle's CPU F16 matmul accumulates in F16 where the
  /// Metal path does not, and this checkpoint's CPU run panics on the `long` fixture while its Metal run clears
  /// every non-whitespace fixture. Marking F16 `Unsupported` outright would refuse the Metal runs that pass, so
  /// the registry keeps F16 `Verified` on the accelerator's evidence and the builder refuses the one combination.
  pub accel_only_dtypes: &'static [DType],
  /// A second repository id this head's own extra files live in, beyond `id`'s own encoder weights and config —
  /// `None` for every entry whose head shares its encoder's repository (`sparse_linear.pt` sits beside
  /// `BAAI/bge-m3`'s own encoder weights; `SpladeMlm` and `SpladeTied` own no extra file at all). `Qdrant/minicoil-v1`
  /// is the one entry that needs this: its per-word matrix, vocabulary and stopword list are published under that
  /// id, not under `jinaai/jina-embeddings-v2-small-en`, the encoder repository this entry's own `id` names.
  /// `embed::sparse::SparseTextEmbeddingBuilder::build` resolves it as a second `hub::resolve` call, gated on
  /// `head == SparseHead::MiniCoil`; `candding-cli fetch phase:<n>` folds it into the same phase's id list so a
  /// caller fetching a phase gets both repositories, not only the encoder's.
  pub head_source: Option<&'static str>,
}

impl SparseEntry {
  pub fn descriptor(&self) -> SparseDescriptor {
    SparseDescriptor {
      id: self.id.to_string(),
      family: self.family,
      head: self.head,
      vocab_size: self.vocab_size,
      default_max_length: self.default_max_length,
      backends: BackendSupport {
        cpu: self.cpu,
        metal: self.metal,
        cuda: self.cuda,
      },
      dtypes: self.dtypes,
      license: self.license.to_string(),
      size_gb: self.size_gb,
      phase: self.phase,
      weights: self.weights,
      gated: self.gated,
      head_source: self.head_source.map(str::to_string),
    }
  }
}

/// Everything the library knows about a sparse model beyond its weights, parallel to `ModelDescriptor` but with no
/// `dim`, `pooling` or `normalize`: a sparse row's width is `vocab_size`, and its head decides what pooled and
/// normalized mean, which is not the mean-then-unit-norm pipeline `ModelDescriptor` otherwise describes.
///
/// Derives `Serialize`/`Deserialize` the way `ModelDescriptor` does, so `candding-cli`'s `describe --json` builds
/// this side of its output the same way it builds the dense one, from one derive rather than a hand-rolled
/// field-by-field `serde_json::Map` that the two shapes could quietly drift out of step with each other.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SparseDescriptor {
  pub id: String,
  pub family: Family,
  pub head: SparseHead,
  pub vocab_size: usize,
  pub default_max_length: usize,
  pub backends: BackendSupport,
  pub dtypes: DtypeSupport,
  pub license: String,
  pub size_gb: f32,
  pub phase: u8,
  pub weights: WeightsFormat,
  pub gated: bool,
  /// See `SparseEntry::head_source`. `None` for every entry today except `Qdrant/minicoil-v1`'s.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub head_source: Option<String>,
}
