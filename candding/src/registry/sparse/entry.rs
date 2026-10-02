//! Compact static form of a sparse catalog entry, and its public runtime form.

use candle_core::DType;
use serde::Deserialize;
use serde::Serialize;

use crate::models::SparseHead;
use crate::registry::BackendSupport;
use crate::registry::DtypeBackendSupport;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;

/// Whether a sparse head is a real forward pass over a loaded encoder, or pure scalar and string arithmetic with
/// no model at all. Every entry through `Bm42` is `Encoded`: each one's own `family` names the architecture its
/// `SparseModel::forward` runs, and its `cpu`/`metal`/`cuda`/`dtypes` describe real, checkable verification axes.
/// `Qdrant/bm25` is the one entry that is `Computed`: it has no `family` to name (`SparseEntry::family` is `None`
/// for it, not a placeholder architecture), no device it runs on and no numeric format it runs in, so its own
/// `cpu`/`metal`/`cuda`/`dtypes` are all `Support::NotApplicable` and its `weights` is `WeightsFormat::NoWeights`
/// rather than any of those fields reading as a checked, verified value they never earned. This field is the one
/// place that distinction is named directly, so `describe`, `list-models` and `fetch` can each branch on it
/// rather than re-deriving "this entry has no weights" from noticing `weights == NoWeights` independently three
/// times — the registry says which models are computed rather than encoded, and every other consumer reads that
/// answer instead of guessing at it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SparseComputation {
  Encoded,
  Computed,
}

/// Compact static form of a sparse catalog entry, parallel to `registry::Entry`: no pooling, no templates and no
/// `dense_dirs`, because a sparse head's own forward pass is the whole postprocessing step — there is no separate
/// pooling stage outside it to describe.
pub(crate) struct SparseEntry {
  pub id: &'static str,
  /// The encoder architecture this head's `SparseModel::forward` runs, or `None` for a `Computed` entry, which
  /// has no encoder at all — not merely an unspecified one. `Family` describes "an architecture the `Encoder`
  /// trait can load," a question `Qdrant/bm25` has no answer to, rather than one this port declined to answer.
  pub family: Option<Family>,
  pub head: SparseHead,
  /// `0` for a `Computed` entry: `fastembed`'s own catalog record for `Qdrant/bm25` declares `vocab_size=0`
  /// explicitly, since there is no dense vocabulary, only an unbounded hash space — `describe`/`list-models`
  /// render this case as `n/a` rather than the bare number, which would read as a real, and wrong, count.
  pub vocab_size: usize,
  /// `usize::MAX` for a `Computed` entry: the reference imposes no length cap at all, and this is the
  /// conventional Rust sentinel for "no upper bound" rather than a number this port invented — `describe`/
  /// `list-models` render this case as `n/a`/"unbounded" rather than the literal value, which would print as
  /// `18446744073709551615` and read as a bug. `SparseDescriptor`'s own JSON form still serializes the raw
  /// number for this one field; nothing parses `default_max_length` out of a sparse descriptor's JSON today
  /// (`describe.rs`'s own doc comment: `gen_reference.py --sparse` takes a hand-authored descriptor, never this
  /// command's own sparse shape), so there is no consumer this would silently mislead.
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
  /// product between them, so this is the one combination neither can say on its own. Off `SparseDescriptor`,
  /// which carries the row `DtypeBackendSupport::derive` builds from this and `dtypes` instead.
  ///
  /// `BAAI/bge-m3`'s own F16 and the MiniCOIL entry's are the two cases: candle's CPU F16 matmul accumulates in
  /// F16 where the Metal path does not, and both checkpoints' CPU F16 runs miss the half-precision tolerance while
  /// their Metal runs clear it. Marking F16 `Unsupported` outright would refuse the Metal runs that pass, so the
  /// registry keeps F16 `Verified` on the accelerator's evidence and the builder refuses the one combination.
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
  /// `head_source`'s own commit, mirroring the reference generator's `MINICOIL_SOURCE_REVISION` rather than
  /// leaving the second repository tracked by branch: `head::MiniCoilSparse::new`'s shape guard refuses a matrix
  /// grown large enough to collide the dense and hashed index ranges, but it cannot see a same-shape retrain or a
  /// reordered vocabulary, either of which would pass that guard and quietly disagree with whatever commit the
  /// committed golden fixture was generated against. Pinning `head_source` to the exact commit the fixture came
  /// from closes that gap the same way `code_revision` already closes it for a remote-code encoder: a port that
  /// resolves this id resolves the same files every time, rather than whatever `main` happens to hold today.
  /// `None` for every entry whose own `head_source` is also `None` — nothing to pin when there is no second
  /// repository — and left `None` rather than defaulting to `"main"` here so `resolve_minicoil_side`'s own
  /// `unwrap_or("main")` stays the one place that default is spelled out.
  pub head_revision: Option<&'static str>,
  /// See `SparseComputation`'s own doc comment. `Encoded` for every entry through `Bm42`; `Computed` only for
  /// `Qdrant/bm25`.
  pub computation: SparseComputation,
}

impl SparseEntry {
  pub fn descriptor(&self) -> SparseDescriptor {
    let backends = BackendSupport {
      cpu: self.cpu,
      metal: self.metal,
      cuda: self.cuda,
    };
    SparseDescriptor {
      id: self.id.to_string(),
      family: self.family,
      head: self.head,
      vocab_size: self.vocab_size,
      default_max_length: self.default_max_length,
      backends,
      dtype_backends: DtypeBackendSupport::derive(backends, self.dtypes, self.accel_only_dtypes),
      license: self.license.to_string(),
      size_gb: self.size_gb,
      phase: self.phase,
      weights: self.weights,
      gated: self.gated,
      head_source: self.head_source.map(str::to_string),
      head_revision: self.head_revision.map(str::to_string),
      computation: self.computation,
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
#[non_exhaustive]
pub struct SparseDescriptor {
  pub id: String,
  /// See `SparseEntry::family`: `None` for a `Computed` entry, which has no encoder to name one for.
  pub family: Option<Family>,
  pub head: SparseHead,
  /// See `SparseEntry::vocab_size`: `0` for a `Computed` entry.
  pub vocab_size: usize,
  /// See `SparseEntry::default_max_length`: `usize::MAX` for a `Computed` entry.
  pub default_max_length: usize,
  pub backends: BackendSupport,
  /// Per-dtype support broken down by device, the same shape `ModelDescriptor::dtype_backends` carries.
  pub dtype_backends: DtypeBackendSupport,
  pub license: String,
  pub size_gb: f32,
  pub phase: u8,
  pub weights: WeightsFormat,
  pub gated: bool,
  /// See `SparseEntry::head_source`. `None` for every entry today except `Qdrant/minicoil-v1`'s.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub head_source: Option<String>,
  /// See `SparseEntry::head_revision`. `None` for every entry today except `Qdrant/minicoil-v1`'s, and always
  /// `None` when `head_source` is, since there is nothing to pin without a second repository to pin it in.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub head_revision: Option<String>,
  /// See `SparseComputation`'s own doc comment. Always present, unlike `head_source`/`head_revision`: every
  /// entry has an answer to "is this encoded or computed," where most have no second repository to name at all.
  pub computation: SparseComputation,
}

impl SparseDescriptor {
  /// An encoded head's four facts with no safe default; the rest defaults as in `ModelDescriptor::new`, with
  /// safetensors weights and no second repository.
  pub fn new(id: impl Into<String>, family: Family, head: SparseHead, vocab_size: usize) -> Self {
    Self {
      id: id.into(),
      family: Some(family),
      head,
      vocab_size,
      default_max_length: 512,
      backends: BackendSupport::untested(),
      dtype_backends: DtypeBackendSupport::untested(),
      license: "unknown".to_string(),
      size_gb: 0.0,
      phase: u8::MAX,
      weights: WeightsFormat::Safetensors,
      gated: false,
      head_source: None,
      head_revision: None,
      computation: SparseComputation::Encoded,
    }
  }
}
