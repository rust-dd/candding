//! Compact static form of a multi-vector catalog entry, and its public runtime form — parallel to
//! `registry::sparse::entry`, with different shape fields: a multi-vector row has no `vocab_size` (nothing here
//! indexes a shared vocabulary) and no `dim`/`pooling`/`normalize` in the dense sense (a checkpoint's shape is a
//! projection with an input width, an output width and a bias, not one pooled number), so this does not reuse
//! either existing descriptor's fields wholesale.

use candle_core::DType;
use serde::Deserialize;
use serde::Serialize;

use crate::models::MultiVectorHead;
use crate::models::xlm_roberta_flash::PositionScheme;
use crate::multi_vector::MaskedRowFill;
use crate::multi_vector::ScoreReduction;
use crate::registry::BackendSupport;
use crate::registry::CellException;
use crate::registry::DtypeBackendSupport;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::multi_vector::conventions::HeadConventions;

/// Compact static form of a multi-vector catalog entry. It names no second repository, since every checkpoint keeps
/// its projection beside its encoder, and has no `vocab_size` or pooling: the projection fields below are its shape.
pub(crate) struct MultiVectorEntry {
  pub id: &'static str,
  pub family: Family,
  pub head: MultiVectorHead,
  pub default_max_length: usize,
  /// Whether the classification row survives the head: `BAAI/bge-m3` drops it, the ColBERT-style checkpoints keep it.
  pub keeps_cls_row: bool,
  /// The encoder hidden size this checkpoint's projection reads, before the projection runs. Not derivable from
  /// `family` alone: `Family::Bert` names two different hidden sizes across the two Stanford-ColBERT-style
  /// checkpoints (768, 384) — and not necessarily equal to `projection_out`, which `BAAI/bge-m3` is the one
  /// entry today where the two happen to coincide (1024 to 1024). Checked, not merely stored: both heads' own
  /// `load` refuse to start when this disagrees with the encoder's real hidden size, so a typo here fails loudly
  /// at load rather than silently publishing a wrong number on the catalog page.
  pub projection_in: usize,
  /// The row width every `MultiVectorEmbedding` this checkpoint produces carries. `BAAI/bge-m3` projects 1024 to
  /// 1024, `colbert-ir/colbertv2.0` 768 to 128, `answerdotai/answerai-colbert-small-v1` 384 to 96 — three
  /// different numbers, none derivable from `projection_in` or from either other checkpoint's own.
  pub projection_out: usize,
  /// Whether the projection's `Linear` carries a bias term. `BAAI/bge-m3`'s `colbert_linear.pt` does (`weight`
  /// and `bias` both present, read from the pickle directly); both Stanford-ColBERT-style checkpoints' root
  /// `linear.weight` do not (no `linear.bias` published beside either one's `model.safetensors`). Both heads'
  /// own `load` read this before touching a bias tensor at all: `true` reads one and builds a `Linear` with it,
  /// `false` reads none and builds a bias-free one, so this is the fact that decides, not a per-head constant.
  pub projection_bias: bool,
  /// Whether the head L2-normalizes every row after the projection; `true` for every entry.
  pub normalize: bool,
  /// How the checkpoint's reference reduces the MaxSim sum: divided by the query length for `BAAI/bge-m3`, plain
  /// otherwise.
  pub score_reduction: ScoreReduction,
  /// The prefix a query gets before tokenizing, registered as a special token so it stays one piece; `None` for
  /// `BAAI/bge-m3`.
  pub query_marker: Option<&'static str>,
  /// The text prepended before a document is tokenized — `"[unused1] "` for both Stanford-ColBERT-style
  /// checkpoints, `None` for `BAAI/bge-m3`. See `query_marker`'s own doc for why this is text, not a raw token
  /// id, and why it is registered as a special token before use.
  pub document_marker: Option<&'static str>,
  /// The fixed row count a query is padded or truncated to with the mask token, a contract of the checkpoint rather
  /// than a `max_length`; `None` for `BAAI/bge-m3`.
  pub query_length: Option<usize>,
  /// Whether the encoder's self-attention sees a query's mask-token padding: `true` for `jinaai/jina-colbert-v2` alone.
  pub attends_to_mask_tokens: bool,
  /// Which value replaces a masked-out document row before `late_interaction_score`'s per-query-row maximum —
  /// the third per-checkpoint convention this catalog carries as data, beside `keeps_cls_row` and
  /// `score_reduction`. `MaskedRowFill::Zero` for `BAAI/bge-m3` alone (`FlagEmbedding`'s own convention);
  /// `MaskedRowFill::DtypeMinimum` for the three checkpoints that load through `sentence-transformers`'s own
  /// `HF_ColBERT` pipeline instead. See `MaskedRowFill`'s own doc for the two references this was measured from
  /// and why they disagree; unreachable through today's one real call site
  /// (`multi_vector::late_interaction_score_for` takes no mask — see its own doc), the same reason `score_
  /// reduction`/`keeps_cls_row` were unreachable before this catalog's first golden fixture existed, not a reason
  /// to leave it a shared constant instead of checkpoint data.
  pub masked_document_row_fill: MaskedRowFill,
  /// How a `Family::XlmRobertaFlash` checkpoint numbers its tokens, the one encoder here whose two implementation
  /// repositories disagree on it (`models::xlm_roberta_flash::PositionScheme`): `Some(Rotary)` for
  /// `jinaai/jina-colbert-v2`, `None` for every other family. `models::multi_vector::jina_colbert::JinaColbert::load`
  /// hands it to the encoder, whose load refuses a `config.json` that names another scheme.
  pub position_scheme: Option<PositionScheme>,
  pub cpu: Support,
  pub metal: Support,
  pub cuda: Support,
  pub dtypes: DtypeSupport,
  pub license: &'static str,
  pub size_gb: f32,
  pub phase: u8,
  pub weights: WeightsFormat,
  pub gated: bool,
  pub accel_only_dtypes: &'static [DType],
  /// Cells a run decided that the derivation cannot state, written over its rows (`CellException`).
  pub cell_exceptions: &'static [CellException],
}

impl MultiVectorEntry {
  pub fn descriptor(&self) -> MultiVectorDescriptor {
    let backends = BackendSupport {
      cpu: self.cpu,
      metal: self.metal,
      cuda: self.cuda,
    };
    MultiVectorDescriptor {
      id: self.id.to_string(),
      family: self.family,
      head: self.head,
      default_max_length: self.default_max_length,
      keeps_cls_row: self.keeps_cls_row,
      projection_in: self.projection_in,
      projection_out: self.projection_out,
      projection_bias: self.projection_bias,
      normalize: self.normalize,
      score_reduction: self.score_reduction,
      query_marker: self.query_marker.map(str::to_string),
      document_marker: self.document_marker.map(str::to_string),
      query_length: self.query_length,
      attends_to_mask_tokens: self.attends_to_mask_tokens,
      masked_document_row_fill: self.masked_document_row_fill,
      position_scheme: self.position_scheme,
      backends,
      dtype_backends: DtypeBackendSupport::derive(backends, self.dtypes, self.accel_only_dtypes)
        .with_exceptions(self.cell_exceptions),
      license: self.license.to_string(),
      size_gb: self.size_gb,
      phase: self.phase,
      weights: self.weights,
      gated: self.gated,
    }
  }

  /// This entry as `registry::support::rules` reads it.
  #[cfg(test)]
  pub(crate) fn cells(&self) -> crate::registry::support::rules::Cells<'static> {
    let descriptor = self.descriptor();
    crate::registry::support::rules::Cells {
      id: self.id,
      backends: descriptor.backends,
      dtypes: self.dtypes,
      accel_only: self.accel_only_dtypes,
      exceptions: self.cell_exceptions,
      rows: descriptor.dtype_backends,
    }
  }
}

/// Everything the library knows about a multi-vector model beyond its weights; `new` builds one for a head outside
/// the registry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MultiVectorDescriptor {
  pub id: String,
  pub family: Family,
  pub head: MultiVectorHead,
  pub default_max_length: usize,
  /// Whether the classification position survives as a row; `false` for `BAAI/bge-m3`.
  pub keeps_cls_row: bool,
  pub projection_in: usize,
  pub projection_out: usize,
  pub projection_bias: bool,
  /// Whether every row is L2-normalized; the builder's `normalize` overrides it.
  pub normalize: bool,
  /// How `late_interaction_score_for` reduces the MaxSim sum.
  pub score_reduction: ScoreReduction,
  /// The prefix a query gets before tokenizing, such as `[unused0] `.
  pub query_marker: Option<String>,
  /// The prefix a document gets before tokenizing, such as `[unused1] `.
  pub document_marker: Option<String>,
  /// The fixed row count a query is padded to with the mask token; `None` when there is none.
  pub query_length: Option<usize>,
  /// Whether a query's mask-token padding takes part in attention, as for `jinaai/jina-colbert-v2`.
  pub attends_to_mask_tokens: bool,
  /// The value a masked document row takes before the maximum.
  pub masked_document_row_fill: MaskedRowFill,
  /// How a flash XLM-RoBERTa encoder numbers tokens, `rotary` or `absolute`; `null` for every other family.
  pub position_scheme: Option<PositionScheme>,
  pub backends: BackendSupport,
  /// Per-dtype support broken down by device, the same shape `ModelDescriptor::dtype_backends` carries.
  pub dtype_backends: DtypeBackendSupport,
  pub license: String,
  pub size_gb: f32,
  pub phase: u8,
  pub weights: WeightsFormat,
  pub gated: bool,
}

impl MultiVectorDescriptor {
  /// The facts no default can stand for; what the head decides comes from `head`, and a flash encoder takes rotary
  /// positions, which its load checks against `config.json`. Rows are unit-length, the rest as in `ModelDescriptor::new`.
  pub fn new(
    id: impl Into<String>,
    family: Family,
    head: MultiVectorHead,
    projection_in: usize,
    projection_out: usize,
  ) -> Self {
    let conventions = HeadConventions::of(head);
    Self {
      id: id.into(),
      family,
      head,
      default_max_length: 512,
      keeps_cls_row: conventions.keeps_cls_row,
      projection_in,
      projection_out,
      projection_bias: conventions.projection_bias,
      normalize: true,
      score_reduction: conventions.score_reduction,
      query_marker: conventions.query_marker.map(str::to_string),
      document_marker: conventions.document_marker.map(str::to_string),
      query_length: conventions.query_length,
      attends_to_mask_tokens: conventions.attends_to_mask_tokens,
      masked_document_row_fill: conventions.masked_document_row_fill,
      position_scheme: (family == Family::XlmRobertaFlash).then_some(PositionScheme::Rotary),
      backends: BackendSupport::untested(),
      dtype_backends: DtypeBackendSupport::untested(),
      license: "unknown".to_string(),
      size_gb: 0.0,
      phase: u8::MAX,
      weights: conventions.weights,
      gated: false,
    }
  }
}
