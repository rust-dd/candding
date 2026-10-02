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
use crate::registry::DtypeBackendSupport;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::multi_vector::conventions::HeadConventions;

/// Compact static form of a multi-vector catalog entry, parallel to `registry::Entry`/
/// `registry::sparse::SparseEntry`.
///
/// Carries no `head_source`/`head_revision`: those exist on `SparseEntry` only for `Qdrant/minicoil-v1`'s own
/// per-word matrix, vocabulary and stopword list, published under a second repository. Every checkpoint this
/// phase's own facts file measured keeps its projection in the same repository as its encoder (`BAAI/bge-m3`'s
/// `colbert_linear.pt` beside its own `pytorch_model.bin`; both Stanford-ColBERT-style checkpoints' own
/// `linear.weight` at the root of the same `model.safetensors` their encoder reads), so there is no second
/// repository either field would name yet. Carries no `vocab_size` (a multi-vector row indexes nothing shared)
/// and no `pooling`/dense-style `normalize` (a checkpoint's own shape is the four fields below, not one pooled
/// vector's width) — see each field's own doc for what replaces them.
pub(crate) struct MultiVectorEntry {
  pub id: &'static str,
  pub family: Family,
  pub head: MultiVectorHead,
  pub default_max_length: usize,
  /// Whether the classification row (`bert`/`xlm-roberta`'s own position 0) survives this checkpoint's head —
  /// the fact the two conventions this milestone covers disagree on, in opposite directions. `BAAI/bge-m3` drops
  /// it (`_colbert_embedding`'s own `last_hidden_state[:, 1:]`); both Stanford-ColBERT-style checkpoints keep it
  /// (`answerdotai/answerai-colbert-small-v1`'s own live run: an input tokenizing to exactly three positions
  /// returns three rows, not two). A shared "always drop position 0" or "always keep it" rule would silently
  /// produce a matrix one row off for whichever half of the catalog disagrees with it, so this is a per-entry
  /// fact a checkpoint states, not a `Family` or `MultiVectorHead` branch decides.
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
  /// Whether this checkpoint L2-normalizes every row after the projection. Measured `true` for every checkpoint
  /// this milestone covers today (`BAAI/bge-m3`'s own live run; both Stanford-ColBERT-style checkpoints' shared
  /// `Normalize` pipeline module) — still a per-entry field rather than a milestone-wide constant, the same
  /// reason `registry::Entry::normalize`'s dense counterpart is per entry rather than assumed crate-wide. Both
  /// heads' own projection reads this value and skips the L2 normalization step when it is `false`.
  pub normalize: bool,
  /// How this checkpoint's own reference reduces `late_interaction_score`'s sum into the score it reports —
  /// `BAAI/bge-m3`'s own embedder divides by the real query length by default, where the libraries serving both
  /// Stanford-ColBERT-style checkpoints default to the plain sum (`multi_vector::ScoreReduction`'s own doc names
  /// the exact reference calls this was measured from). The second divergence this milestone's own brief singles
  /// out by name, carried the same way as `keeps_cls_row`: per-checkpoint data a caller reads and applies through
  /// `multi_vector::late_interaction_score_for`, not a branch on `Family` or `MultiVectorHead` baked into the
  /// scoring function itself.
  pub score_reduction: ScoreReduction,
  /// The text prepended before a query is tokenized, role-marking convention both Stanford-ColBERT-style
  /// checkpoints carry and `BAAI/bge-m3` does not (`None` for it). `"[unused0] "` for both — a reserved WordPiece
  /// vocabulary slot, not ordinary text: `embed::multi_vector` registers it as a special token before
  /// prepending it, or the literal string would shatter across `BertPreTokenizer`'s own punctuation splitting
  /// (`.superpowers/sdd/phase-4-facts.md` §1.2). Carried per entry rather than assumed equal to
  /// `document_marker`, even though today's two values happen to differ only in their final digit: nothing here
  /// derives one from the other.
  pub query_marker: Option<&'static str>,
  /// The text prepended before a document is tokenized — `"[unused1] "` for both Stanford-ColBERT-style
  /// checkpoints, `None` for `BAAI/bge-m3`. See `query_marker`'s own doc for why this is text, not a raw token
  /// id, and why it is registered as a special token before use.
  pub document_marker: Option<&'static str>,
  /// The fixed row count a query is padded (or truncated) to, filled with `[MASK]` past its own real content —
  /// `Some(32)` for both Stanford-ColBERT-style checkpoints, measured (`.superpowers/sdd/phase-4-facts.md`
  /// §1.2/§2.2, and a live run for the smaller one: `query_embeddings.shape == (32, 96)`), `None` for
  /// `BAAI/bge-m3`, whose own head marks no such contract. This is the model's own contract, not an
  /// implementation convenience, which is why the pipeline builds a dedicated query tokenizer from it rather
  /// than treating it as an ordinary `max_length` a caller could override.
  pub query_length: Option<usize>,
  /// Whether this checkpoint's own encoder self-attention can see the `[MASK]`-expansion positions a padded
  /// query carries past its real content — `true` for `jinaai/jina-colbert-v2`, `false` for both `colbert-ir/
  /// colbertv2.0` and `answerdotai/answerai-colbert-small-v1` (`.superpowers/sdd/phase-4-facts.md` §1.2 vs §3.2:
  /// `attend_to_mask_tokens` in each checkpoint's own training metadata). A fourth fact this catalog carries as
  /// per-entry data rather than a rule either `Family` or `MultiVectorHead` decides, the same reason
  /// `keeps_cls_row`/`score_reduction` already are: `models::multi_vector::jina_colbert::JinaColbert` is the one
  /// head that reads this field today, in `forward_query` alone, before its own encoder ever runs.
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
      dtype_backends: DtypeBackendSupport::derive(backends, self.dtypes, self.accel_only_dtypes),
      license: self.license.to_string(),
      size_gb: self.size_gb,
      phase: self.phase,
      weights: self.weights,
      gated: self.gated,
    }
  }
}

/// Everything the library knows about a multi-vector model beyond its weights, parallel to `ModelDescriptor` and
/// `SparseDescriptor`. Derives `Serialize`/`Deserialize` the same way both do, so a future `describe --json`
/// builds this side of its output from the derive alone, the same as the other two — true of the deserialize
/// half specifically because `query_marker`/`document_marker` are `Option<String>` here rather than
/// `Option<&'static str>`: serde's derive reacts to a `'static`-bound field by emitting `impl Deserialize<'static>`
/// rather than `impl<'de> Deserialize<'de>`, which compiles but is not `DeserializeOwned` — unreachable from
/// `serde_json::from_str`/`from_value`, both of which `MultiVectorTextEmbeddingBuilder::descriptor`'s own public
/// override entry point needs to work, the same way it already does for `ModelDescriptor`/`SparseDescriptor`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MultiVectorDescriptor {
  pub id: String,
  pub family: Family,
  pub head: MultiVectorHead,
  pub default_max_length: usize,
  pub keeps_cls_row: bool,
  pub projection_in: usize,
  pub projection_out: usize,
  pub projection_bias: bool,
  pub normalize: bool,
  pub score_reduction: ScoreReduction,
  pub query_marker: Option<String>,
  pub document_marker: Option<String>,
  pub query_length: Option<usize>,
  pub attends_to_mask_tokens: bool,
  pub masked_document_row_fill: MaskedRowFill,
  /// `MultiVectorEntry::position_scheme`, serialized as `rotary` or `absolute`, `null` for every other family.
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
  /// The facts no default can stand for; what the head decides follows `head`, and a flash encoder takes rotary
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
