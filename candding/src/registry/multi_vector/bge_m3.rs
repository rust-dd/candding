use crate::models::MultiVectorHead;
use crate::multi_vector::ScoreReduction;
use crate::registry::DtypeSupport;
use crate::registry::Family;
use crate::registry::Support;
use crate::registry::WeightsFormat;
use crate::registry::multi_vector::entry::MultiVectorEntry;

/// A third row for `BAAI/bge-m3`'s repository id, beside the untouched dense entry in `xlm_roberta.rs` and the
/// sparse one in `registry::sparse::bge_m3`: one set of encoder weights, three independently statused catalog
/// entries, the shape this repository actually has. The head is `colbert_linear.pt` (2 100 674 bytes,
/// `Linear(1024, 1024)` with bias, published as float16), loaded the way `models::multi_vector::m3_colbert`
/// documents; `default_max_length` matches the dense and sparse entries' own 8192.
///
/// `keeps_cls_row: false` — measured live, `.superpowers/sdd/phase-4-facts.md` §5.2: `_colbert_embedding`'s own
/// `last_hidden_state[:, 1:]` drops the classification row before the projection ever runs, and the reference's
/// own `_process_colbert_vecs` then trims to `tokens_num - 1` real rows. An input that tokenizes to nothing but
/// `<s></s>` (the `empty` fixture) still yields exactly one row, not zero — the end token survives even though
/// the classification token does not. Both Stanford-ColBERT-style checkpoints Part 3 adds later keep the row this
/// one drops; see that field's own doc on `MultiVectorEntry` for why this has to be data a checkpoint states
/// rather than a rule either family or head branches on.
///
/// `score_reduction: ScoreReduction::MeanByQueryLength` — measured from the installed `FlagEmbedding`'s own
/// `colbert_score`, `.superpowers/sdd/phase-4-facts.md` §5.3: `scores = torch.sum(scores) / q_reps.size(0)`,
/// dividing by the real query length rather than reporting the plain MaxSim sum. `sentence-transformers`' own
/// `maxsim`, the reference the two later ColBERT checkpoints are scored through, defaults to the unscaled sum
/// instead — the second divergence this milestone's own brief names, carried the same way as `keeps_cls_row`.
///
/// `whitespace` (`"   \n\t  "`) is a documented, expected disagreement here too, the identical root cause
/// `registry::sparse::BGE_M3_SPARSE`'s own doc names for its sparse sibling: the published `tokenizer.json`
/// candding replays gives it three ids where the reference's own `AutoTokenizer` gives two, so the two sides'
/// row counts disagree by one (two rows against one) for a structural reason no numeric tolerance closes. Carried
/// as fixture data (`multi_vector_meta.json`'s own `expected_divergence`), not papered over.
pub(super) const BGE_M3_MULTI_VECTOR: MultiVectorEntry = MultiVectorEntry {
  id: "BAAI/bge-m3",
  family: Family::XlmRoberta,
  head: MultiVectorHead::M3Colbert,
  default_max_length: 8192,
  keeps_cls_row: false,
  projection_in: 1024,
  projection_out: 1024,
  projection_bias: true,
  normalize: true,
  score_reduction: ScoreReduction::MeanByQueryLength,
  cpu: Support::Pending,
  metal: Support::Pending,
  cuda: Support::Untested,
  dtypes: DtypeSupport::pending(),
  license: "MIT",
  size_gb: 2.27,
  phase: 4,
  weights: WeightsFormat::Pickle,
  gated: false,
  accel_only_dtypes: &[],
};
