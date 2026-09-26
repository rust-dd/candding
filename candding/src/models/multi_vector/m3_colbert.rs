//! `BAAI/bge-m3`'s multi-vector head: `colbert_linear.pt`'s `Linear(1024, 1024)` with bias, applied to every
//! position after the classification row, which this head drops — the opposite of both Stanford-ColBERT-style
//! checkpoints (`.superpowers/sdd/phase-4-facts.md` §5.2 vs §1.2/§2.2). Every row is then L2-normalized and
//! trimmed to the input's own real length, mirroring `models::sparse::m3::M3Sparse`'s own shape for reading a
//! second small pickle beside an already-large, already-cached encoder. `MultiVectorConventions` carries
//! `keeps_cls_row`, `projection_bias` and `normalize` in from the registry entry rather than any of the three
//! being a rule this file could silently assume for every checkpoint that reaches it.

use std::path::Path;

use candle_core::DType;
use candle_core::Tensor;
use candle_core::pickle::PthTensors;
use candle_nn::Linear;
use candle_nn::Module;
use candle_nn::VarBuilder;

use crate::error::CanddingError;
use crate::error::Result;
use crate::models::Encoder;
use crate::models::EncoderInput;
use crate::models::MultiVectorConventions;
use crate::models::MultiVectorModel;
use crate::models::multi_vector::l2_normalize_rows;
use crate::models::xlm_roberta::XlmRobertaConfig;
use crate::models::xlm_roberta::XlmRobertaModel;
use crate::multi_vector::MultiVectorEmbedding;

/// `BAAI/bge-m3`'s multi-vector head, built on `xlm_roberta::XlmRobertaModel`.
#[derive(Debug)]
pub struct M3Colbert {
  encoder: XlmRobertaModel,
  /// `colbert_linear.pt`'s `weight`, `(1024, 1024)` — already `(out_features, in_features)`, `candle_nn::Linear`'s
  /// own convention, so `forward` uses it as read, the same as `M3Sparse::weight`.
  weight: Tensor,
  /// `colbert_linear.pt`'s `bias`, `(1024,)` when `MultiVectorConventions::projection_bias` says this checkpoint
  /// carries one — true for `BAAI/bge-m3` today, unlike `M3Sparse`'s headless sibling and unlike either
  /// Stanford-ColBERT-style checkpoint's own root `linear.weight`, which publishes none.
  bias: Option<Tensor>,
  /// The row width every `MultiVectorEmbedding` this head returns carries — read from `weight`'s own shape at
  /// load time (its first dimension, `candle_nn::Linear`'s `out_features`), not hardcoded, so a checkpoint whose
  /// head projects to a different width still reports the width it actually computes.
  dim: usize,
  /// Whether every row is L2-normalized after the projection, read from `MultiVectorConventions::normalize`
  /// rather than assumed — see `MultiVectorEntry::normalize`'s own doc for why this stays per-entry data even
  /// though every checkpoint measured so far sets it `true`.
  normalize: bool,
  /// Whether the classification row (position 0) survives this head's own narrow, read from
  /// `MultiVectorConventions::keeps_cls_row` — `false` for `BAAI/bge-m3` today, the opposite of both
  /// Stanford-ColBERT-style checkpoints. See `MultiVectorEntry::keeps_cls_row`'s own doc for the measured fact
  /// this states and why it has to be per-entry data a checkpoint declares rather than a constant this head
  /// bakes in for every entry that reaches it.
  keeps_cls_row: bool,
}

/// One named tensor out of a `PthTensors` archive, or `CanddingError::MissingTensor` naming both the tensor and
/// the file — mirrors `models::sparse::m3::read_tensor`, which is private to that module and so not reused here.
fn read_tensor(pth: &PthTensors, name: &str, file: &Path) -> Result<Tensor> {
  pth.get(name)?.ok_or_else(|| CanddingError::MissingTensor {
    file: file.to_path_buf(),
    name: name.to_string(),
  })
}

impl M3Colbert {
  /// Reads `colbert_linear.pt`'s `weight (1024, 1024)` through candle's pickle reader — f16 on disk,
  /// `.superpowers/sdd/phase-4-facts.md` §5.1 — and its `bias (1024,)` too when `conventions.projection_bias`
  /// says this checkpoint carries one, then hands them to `from_raw_head` for the dtype cast and the encoder
  /// build. A missing file errors by name, the same defense `M3Sparse::load`'s own doc explains: FlagEmbedding's
  /// own loader hides exactly this case by silently constructing a randomly initialized head instead
  /// (`runner.py:90-97`, gated on `os.path.exists(sparse_model_path) and os.path.exists(colbert_model_path)` —
  /// the same guard covers both of this checkpoint's side heads at once, so a caller that reaches this function
  /// with a path that does not exist is exactly the state that guard treats as "neither head is real").
  pub fn load(
    config: XlmRobertaConfig,
    vb: VarBuilder,
    colbert_linear: &Path,
    conventions: MultiVectorConventions,
  ) -> Result<Self> {
    if !colbert_linear.is_file() {
      return Err(CanddingError::MissingFile(colbert_linear.to_path_buf()));
    }
    let pth = PthTensors::new(colbert_linear, None)?;
    let weight = read_tensor(&pth, "weight", colbert_linear)?;
    let bias = if conventions.projection_bias {
      Some(read_tensor(&pth, "bias", colbert_linear)?)
    } else {
      None
    };
    Self::from_raw_head(config, vb, weight, bias, conventions)
  }

  /// Checks `weight`'s own real input width against `conventions.projection_in` before anything else runs —
  /// the guard `MultiVectorEntry::projection_in`'s own doc names as the reason a typo there cannot silently
  /// publish a wrong number on the catalog page — then casts `weight` and `bias` to the run's own dtype
  /// (`vb.dtype()`) and builds the XLM-RoBERTa encoder under `config`, split out from the `colbert_linear.pt`
  /// read the same way `M3Sparse::from_raw_head` is, so a test can drive it with hand-built tensors instead of a
  /// fixture file candle's pickle module cannot write.
  fn from_raw_head(
    config: XlmRobertaConfig,
    vb: VarBuilder,
    weight: Tensor,
    bias: Option<Tensor>,
    conventions: MultiVectorConventions,
  ) -> Result<Self> {
    let actual_in = weight.dim(1)?;
    if actual_in != conventions.projection_in {
      return Err(CanddingError::ProjectionInMismatch {
        declared: conventions.projection_in,
        actual: actual_in,
      });
    }
    let dim = weight.dim(0)?;
    let dtype = vb.dtype();
    let weight = weight.to_dtype(dtype)?.to_device(vb.device())?;
    let bias = bias
      .map(|b| -> Result<Tensor> { Ok(b.to_dtype(dtype)?.to_device(vb.device())?) })
      .transpose()?;
    let encoder = XlmRobertaModel::load(config, vb)?;
    Ok(Self {
      encoder,
      weight,
      bias,
      dim,
      normalize: conventions.normalize,
      keeps_cls_row: conventions.keeps_cls_row,
    })
  }

  /// `normalize(linear(hidden))`, narrowed first to drop position 0 unless `self.keeps_cls_row` says to keep it
  /// (`false` for `BAAI/bge-m3` today), then trimmed per row to its own real length minus whatever it dropped —
  /// `_colbert_embedding`/`_process_colbert_vecs` transcribed by hand for that convention
  /// (`.superpowers/sdd/phase-4-facts.md` §5.2): the reference multiplies by the attention mask before trimming,
  /// which this function skips, since trimming to the real length already discards every position that mask
  /// would have zeroed — the two are equivalent for a right-padded batch, and skipping the multiply avoids
  /// building a mask tensor this function has no other use for. Normalization is skipped the same conditional
  /// way when `self.normalize` says to (`true` for every checkpoint measured so far).
  ///
  /// `seq.min(drop)` as the narrow start, rather than a bare `drop`, only matters for a `seq` of `0`, which no
  /// real caller ever produces (the batch's own tokenizer always emits at least one column once any text reaches
  /// this function at all) but which would otherwise underflow `seq - drop` before `narrow` ever ran; a `seq` of
  /// `0` then narrows to a start of `0` and a width of `0`, the same empty result dropping a classification row
  /// that does not exist would have to mean.
  fn project_rows(&self, hidden: &Tensor, lengths: &[usize]) -> Result<Vec<MultiVectorEmbedding>> {
    let seq = hidden.dim(1)?;
    let drop = if self.keeps_cls_row { 0 } else { 1 };
    let width = seq.saturating_sub(drop);
    let narrowed = hidden.narrow(1, seq.min(drop), width)?;
    let linear = Linear::new(self.weight.clone(), self.bias.clone());
    let projected_raw = linear.forward(&narrowed)?;
    let projected = if self.normalize {
      l2_normalize_rows(&projected_raw)?
    } else {
      projected_raw
    };
    let batch = projected
      .to_dtype(candle_core::DType::F32)?
      .to_vec3::<f32>()?;
    Ok(
      batch
        .into_iter()
        .zip(lengths)
        .map(|(rows, &len)| {
          let real_rows = len.saturating_sub(drop).min(rows.len());
          MultiVectorEmbedding::from_rows(self.dim, rows.into_iter().take(real_rows))
        })
        .collect(),
    )
  }
}

impl MultiVectorModel for M3Colbert {
  fn forward(&self, input: &EncoderInput) -> Result<Vec<MultiVectorEmbedding>> {
    let hidden = self.encoder.forward(input)?;
    self.project_rows(&hidden, input.lengths)
  }

  /// Identical to `forward`: `.superpowers/sdd/phase-4-facts.md` §5.3 measured no fixed-length query-padding or
  /// marker-token step anywhere in this checkpoint's own pipeline, unlike both Stanford-ColBERT-style checkpoints
  /// Part 3 adds later, so there is no distinct query formula here to implement.
  fn forward_query(&self, input: &EncoderInput) -> Result<Vec<MultiVectorEmbedding>> {
    self.forward(input)
  }

  fn dim(&self) -> usize {
    self.dim
  }

  fn max_position_embeddings(&self) -> usize {
    self.encoder.max_position_embeddings()
  }

  fn weights_dtype(&self) -> DType {
    self.encoder.weights_dtype()
  }
}

#[cfg(test)]
mod tests;
