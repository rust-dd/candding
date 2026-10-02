//! Compact static form of a rerank catalog entry, and its public runtime form — parallel to
//! `registry::multi_vector::entry`/`registry::sparse::entry`, with different shape fields again: a rerank entry
//! has no dimension, no vocabulary and no projected width, because a rerank head's whole output is one number,
//! never a vector whose width could vary per checkpoint the way a multi-vector row's does.

use candle_core::DType;
use serde::Deserialize;
use serde::Serialize;

use crate::models::RerankHead;
use crate::models::jina_bert::AlibiSlopeVariant;
use crate::models::xlm_roberta_flash::PositionScheme;
use crate::registry::BackendSupport;
use crate::registry::CellException;
use crate::registry::DtypeBackendSupport;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::rerank::RerankInput;
use crate::registry::support::dtype_serde;
use crate::rerank::ScoreActivation;

/// Compact static form of a rerank catalog entry, parallel to `registry::Entry`/`registry::sparse::SparseEntry`/
/// `registry::multi_vector::MultiVectorEntry`.
///
/// Carries no `dim`, no `vocab_size`, no `projection_in`/`projection_out`/`projection_bias`: a rerank head's own
/// final projection always reads the encoder's own real hidden size and always writes exactly one number, both
/// already fixed by whichever `RerankHead` variant `head` names together with the encoder `family` already
/// loads — unlike `MultiVectorEntry::projection_in`/`projection_out`, there is no second file (a
/// `colbert_linear.pt`-style separate projection) whose own declared width could ever disagree with the encoder
/// underneath it for any registered checkpoint: every classifier/pooler tensor measured in Phase 5a lives
/// inside the same `model.safetensors` the encoder itself reads, at a fixed name
/// (`.superpowers/sdd/phase-5-facts.md` §1.2/§2.2/§3.2/§4.2), and `RerankHead::LogitScore` reads two rows of the
/// unembedding matrix the decoder already carries (`.superpowers/sdd/phase-5b-facts.md` §7), so there is nothing
/// here for a stored width to guard against the way `MultiVectorEntry::projection_in` guards a genuinely
/// separate file's own shape.
pub(crate) struct RerankEntry {
  pub id: &'static str,
  pub family: Family,
  pub head: RerankHead,
  pub default_max_length: usize,
  /// Which of `ScoreActivation`'s two variants this checkpoint's own reported score carries — the second of the
  /// three per-checkpoint facts Phase 5's four checkpoints disagree on. See `ScoreActivation`'s own doc for what
  /// each variant means and `.superpowers/sdd/phase-5-facts.md` §1.2 (`Identity`, confirmed by a live forward
  /// pass), §2.2/§3.2 (genuinely ambiguous between two real reference libraries that can load the same
  /// checkpoint, resolved here by this port's own stated choice rather than left to a family-wide default) and
  /// §4.2 (`jinaai/jina-reranker-v1-tiny-en`, read there as no activation and corrected to `Sigmoid` by a live
  /// run in Phase 5a Part 2 (`.superpowers/sdd/phase-5a-part-2-report.md`); that entry's own doc has the run) for the measurements behind it. `TextCrossEncoderBuilder::build` hands it to `models::load_rerank`, each
  /// head applies it once in `forward` through `ScoreActivation::apply`, and the golden suite checks it against
  /// each reference fixture's own `score_activation` before comparing any score.
  pub score_activation: ScoreActivation,
  /// What the model reads for a (query, document) pair. For Phase 5a's four checkpoints it is a segment pair, and
  /// its truncation policy is the third per-checkpoint fact they disagree on: how a pair over
  /// `default_max_length` is cut down to fit. `TextCrossEncoder::rerank` and `pair_token_count` pass the policy
  /// to `crate::tokenizer::TextTokenizer::encode_pairs` on every call, whose own tests pin both variants, and the
  /// golden suite checks the whole input against each reference fixture's own `input`. See
  /// `PairTruncationPolicy`'s own doc for what each variant does and `.superpowers/sdd/phase-5-facts.md` §1.3
  /// (measured live, an artificially long pair truncated to a near-even split) versus §2.3/§3.3 (read from the
  /// installed `FlagEmbedding` reference's own source: the query capped at three quarters of the budget, only the
  /// document ever truncated after that) for the measurements behind it.
  pub input: RerankInput,
  /// Which `Family::JinaBert` ALiBi slope formula this checkpoint's own reference code computes — see
  /// `models::jina_bert::AlibiSlopeVariant`'s own doc for what each variant means and the measured evidence
  /// behind it. `None` for every `Family::Bert` entry (plain BERT has no ALiBi at all, so the question does not
  /// apply) and for any future `Family::JinaBert` entry that turns out to match the family's own canonical
  /// default; `Some(HalvedInterpolatedTail)` is `jinaai/jina-reranker-v1-tiny-en` alone today, a fact this crate
  /// had shipped as an unexplained `8e-2` tolerance before it was root-caused
  /// (`.superpowers/sdd/jina-bert-narrow-head-report.md`).
  pub alibi_variant: Option<AlibiSlopeVariant>,
  /// How a `Family::XlmRobertaFlash` checkpoint numbers its tokens (`models::xlm_roberta_flash::PositionScheme`),
  /// `None` for every other family, the way `alibi_variant` is `None` outside `Family::JinaBert`.
  /// `TextCrossEncoderBuilder::build` hands it to `models::load_rerank`, and the flash encoder's load refuses a
  /// checkpoint whose `config.json` names another scheme, or none: the family's two implementation repositories
  /// default `position_embedding_type` differently, so the entry states it.
  pub position_scheme: Option<PositionScheme>,
  /// The dtype `TextCrossEncoderBuilder::build` loads when the caller sets none, through the same
  /// `resolve_dtype` the dense builder calls, so a BF16 default on the CPU loads F32 instead.
  pub default_dtype: DType,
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
  /// The cells a run decided that `DtypeBackendSupport::derive`'s rules cannot state, written over the derived rows,
  /// each with the run that decided it (`CellException`'s own doc). Empty for every entry today.
  pub cell_exceptions: &'static [CellException],
}

impl RerankEntry {
  pub fn descriptor(&self) -> RerankDescriptor {
    let backends = BackendSupport {
      cpu: self.cpu,
      metal: self.metal,
      cuda: self.cuda,
    };
    RerankDescriptor {
      id: self.id.to_string(),
      family: self.family,
      head: self.head,
      default_max_length: self.default_max_length,
      score_activation: self.score_activation,
      input: self.input.clone(),
      alibi_variant: self.alibi_variant,
      position_scheme: self.position_scheme,
      default_dtype: self.default_dtype,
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

  /// Whether this entry computes `dtype` correctly only on an accelerator: `BackendSupport::needs_accelerator` over
  /// its descriptor's final `dtype_backends` row, cell exceptions included. The builder refuses from that same row,
  /// so `registry::rerank::dtype_needs_accelerator`, which answers with this, cannot disagree with it.
  pub fn needs_accelerator(&self, dtype: DType) -> bool {
    self
      .descriptor()
      .dtype_backends
      .row(dtype)
      .needs_accelerator()
  }
}

/// Everything the library knows about a rerank model beyond its weights, parallel to `ModelDescriptor`,
/// `SparseDescriptor` and `MultiVectorDescriptor`. Derives `Serialize`/`Deserialize` the same way all three do,
/// so `describe --json` and `list-models --json` build this side of their output from the derive alone, the same
/// as the others.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RerankDescriptor {
  pub id: String,
  pub family: Family,
  pub head: RerankHead,
  pub default_max_length: usize,
  pub score_activation: ScoreActivation,
  /// `RerankEntry::input`; its serialized form is the `kind`-tagged object `RerankInput`'s own doc names.
  pub input: RerankInput,
  pub alibi_variant: Option<AlibiSlopeVariant>,
  /// `RerankEntry::position_scheme`, serialized as `rotary` or `absolute`, `null` for every other family.
  pub position_scheme: Option<PositionScheme>,
  /// `RerankEntry::default_dtype`, serialized as `f32`, `f16` or `bf16` like `ModelDescriptor::default_dtype`.
  #[serde(with = "dtype_serde")]
  pub default_dtype: DType,
  pub backends: BackendSupport,
  /// Per-dtype support broken down by device, the same shape `ModelDescriptor::dtype_backends` carries.
  pub dtype_backends: DtypeBackendSupport,
  pub license: String,
  pub size_gb: f32,
  pub phase: u8,
  pub weights: WeightsFormat,
  pub gated: bool,
}

impl RerankDescriptor {
  /// The facts that decide a reranker's score. A JinaBERT reranker takes the halved ALiBi tail both published ones
  /// bundle, a flash one absolute positions, which its load checks; the rest as in `ModelDescriptor::new`.
  pub fn new(
    id: impl Into<String>,
    family: Family,
    head: RerankHead,
    score_activation: ScoreActivation,
    input: RerankInput,
  ) -> Self {
    Self {
      id: id.into(),
      family,
      head,
      default_max_length: 512,
      score_activation,
      input,
      alibi_variant: (family == Family::JinaBert)
        .then_some(AlibiSlopeVariant::HalvedInterpolatedTail),
      position_scheme: (family == Family::XlmRobertaFlash).then_some(PositionScheme::Absolute),
      default_dtype: DType::F32,
      backends: BackendSupport::untested(),
      dtype_backends: DtypeBackendSupport::untested(),
      license: "unknown".to_string(),
      size_gb: 0.0,
      phase: u8::MAX,
      weights: WeightsFormat::Safetensors,
      gated: false,
    }
  }
}
