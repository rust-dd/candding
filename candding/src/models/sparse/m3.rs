//! `BAAI/bge-m3`'s sparse head: `sparse_linear.pt`'s `Linear(1024, 1)` produces one logit per position; each
//! position's own input id names the output column its logit scatters into, keeping the larger logit where two
//! positions share an id. Unlike SPLADE's head, no position ever reaches more than one column, so there is no
//! `(batch, seq, vocab)` tensor to avoid in the first place: the scatter runs host-side, over the `Vec<(u32,
//! f32)>` pairs `SparseEmbedding::from_pairs` folds by maximum — what stands in for candle's missing
//! `scatter_reduce`. The reference's training branch, a real `(batch, seq, vocab)` one-hot scatter (7.63 GiB for
//! one row at 8192 positions), is deliberately not transcribed; only the inference branch (`modeling.py:143-156`)
//! is.

use std::path::Path;

use candle_core::DType;
use candle_core::Module;
use candle_core::Tensor;
use candle_core::pickle::PthTensors;
use candle_nn::Linear;
use candle_nn::VarBuilder;

use crate::error::CanddingError;
use crate::error::Result;
use crate::models::Encoder;
use crate::models::EncoderInput;
use crate::models::SparseModel;
use crate::models::xlm_roberta::XlmRobertaConfig;
use crate::models::xlm_roberta::XlmRobertaModel;
use crate::sparse::SparseEmbedding;

/// `<s>`, `</s>`, `<pad>`, `<unk>` — the four ids the reference zeros after the scatter: cls, eos, pad, unk = 0,
/// 2, 1, 3 (`facts.md` section 4.2, `modeling.py:152-156`).
const DROPPED: [u32; 4] = [0, 2, 1, 3];

/// `BAAI/bge-m3`'s sparse head, built on `xlm_roberta::XlmRobertaModel`.
#[derive(Debug)]
pub struct M3Sparse {
  encoder: XlmRobertaModel,
  /// `sparse_linear.pt`'s `weight`, `(1, 1024)` — already `(out_features, in_features)`, `candle_nn::Linear`'s
  /// own convention, so `forward` uses it as read. Unlike SPLADE's tied decoder weight, this was never an
  /// embedding table, so there is no transpose to get right.
  weight: Tensor,
  /// `sparse_linear.pt`'s `bias`, `(1,)`.
  bias: Tensor,
  vocab_size: usize,
  /// Always `DROPPED`; kept on the instance rather than read as a free constant so `scatter_rows` takes no extra
  /// parameter of its own.
  dropped: [u32; 4],
}

/// One named tensor out of a `PthTensors` archive, or `CanddingError::MissingTensor` naming both the tensor and
/// the file — `PthTensors::get` itself only says whether the name was found, not where it looked.
fn read_tensor(pth: &PthTensors, name: &str, file: &Path) -> Result<Tensor> {
  pth.get(name)?.ok_or_else(|| CanddingError::MissingTensor {
    file: file.to_path_buf(),
    name: name.to_string(),
  })
}

impl M3Sparse {
  /// Reads `sparse_linear.pt`'s `weight (1, 1024)` and `bias (1,)` through candle's pickle reader — both f16 on
  /// disk — then hands them to `from_raw_head` for the dtype cast and the encoder build. A missing file errors by
  /// name: FlagEmbedding's own loader hides exactly this case by silently constructing a randomly initialized
  /// head instead (`runner.py:90-97`, gated on `os.path.exists(sparse_model_path) and
  /// os.path.exists(colbert_model_path)`).
  ///
  /// `PthTensors::get` re-opens the file and re-parses the zip archive on every call, with no cache or memory map
  /// behind it, so reading `weight` and `bias` separately is two full re-reads of `sparse_linear.pt`, not one
  /// read shared between them. At 3516 bytes total this costs nothing measurable, but it is a real second read,
  /// not a free second view of the first.
  pub fn load(config: XlmRobertaConfig, vb: VarBuilder, sparse_linear: &Path) -> Result<Self> {
    if !sparse_linear.is_file() {
      return Err(CanddingError::MissingFile(sparse_linear.to_path_buf()));
    }
    let pth = PthTensors::new(sparse_linear, None)?;
    let weight = read_tensor(&pth, "weight", sparse_linear)?;
    let bias = read_tensor(&pth, "bias", sparse_linear)?;
    Self::from_raw_head(config, vb, weight, bias)
  }

  /// Casts `weight` and `bias` to the run's own dtype (`vb.dtype()`) and builds the XLM-RoBERTa encoder under
  /// `config` — exactly the type `XlmRobertaModel::load` itself takes, with nothing invented. An earlier version
  /// of this function took a bare `BertConfig`, which carries only the fields BERT and XLM-RoBERTa share, and
  /// hardcoded `pad_token_id` and `position_embedding_type` to the values `BAAI/bge-m3`'s own `config.json`
  /// happens to declare; that was silently wrong the moment a second `M3Linear` checkpoint declared different
  /// ones, since `XlmRobertaModel::load`'s own `ensure_supported` only checks the value this function would have
  /// just hardcoded two lines above it. Taking `XlmRobertaConfig` directly removes the hardcode instead of
  /// guarding it. `load` is the only real caller; the cast is split out from the `sparse_linear.pt` read so a test
  /// can drive it with hand-built tensors instead of a fixture file — candle's pickle module can only read a
  /// torch archive, not write one, so there is no cheap way to put a real `sparse_linear.pt` on disk from this
  /// crate alone.
  fn from_raw_head(
    config: XlmRobertaConfig,
    vb: VarBuilder,
    weight: Tensor,
    bias: Tensor,
  ) -> Result<Self> {
    let vocab_size = config.bert.vocab_size;
    let dtype = vb.dtype();
    let weight = weight.to_dtype(dtype)?.to_device(vb.device())?;
    let bias = bias.to_dtype(dtype)?.to_device(vb.device())?;
    let encoder = XlmRobertaModel::load(config, vb)?;
    Ok(Self {
      encoder,
      weight,
      bias,
      vocab_size,
      dropped: DROPPED,
    })
  }

  /// `relu(h · weightᵀ + bias)`: `Linear` already computes `h · weightᵀ + bias`, so only the `relu` is left to
  /// apply. The result is `(batch, seq, 1)`, squeezed to `(batch, seq)` and read back to the host with
  /// `to_vec2`, alongside `input_ids` the same way — nothing here has a vocabulary-sized axis, so nothing here
  /// scales with `vocab_size`.
  ///
  /// Each row is truncated to its own `lengths[row]` before the fold, so a padded position's id never reaches
  /// `from_pairs` regardless of what id the padding happens to carry, and the four ids in `dropped` are filtered
  /// out alongside it: both are real ids the model would otherwise score, dropped because the reference always
  /// drops them (`modeling.py:152-156`). What remains per row folds through `SparseEmbedding::from_pairs`, which
  /// owns the maximum-by-duplicate-id and exact-zero-drop rules; `relu` never produces a negative value for this
  /// head to lose, so the two rules read the same here as they always have.
  fn scatter_rows(
    &self,
    hidden: &Tensor,
    input_ids: &Tensor,
    lengths: &[usize],
  ) -> Result<Vec<SparseEmbedding>> {
    let linear = Linear::new(self.weight.clone(), Some(self.bias.clone()));
    let logits = linear
      .forward(hidden)?
      .relu()?
      .squeeze(2)?
      .to_dtype(DType::F32)?;
    let weights = logits.to_vec2::<f32>()?;
    let ids = input_ids.to_vec2::<u32>()?;
    Ok(
      weights
        .into_iter()
        .zip(ids)
        .zip(lengths)
        .map(|((row_weights, row_ids), &len)| {
          SparseEmbedding::from_pairs(
            row_ids
              .into_iter()
              .zip(row_weights)
              .take(len)
              .filter(|(id, _)| !self.dropped.contains(id)),
          )
        })
        .collect(),
    )
  }
}

impl SparseModel for M3Sparse {
  fn forward(&self, input: &EncoderInput) -> Result<Vec<SparseEmbedding>> {
    let hidden = self.encoder.forward(input)?;
    self.scatter_rows(&hidden, input.input_ids, input.lengths)
  }

  fn vocab_size(&self) -> usize {
    self.vocab_size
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
