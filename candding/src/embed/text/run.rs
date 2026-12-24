use candle_core::DType;

use super::TextEmbedding;
use super::input::Input;
use super::input::SelectedAdapter;
use crate::embed::METAL_FORWARD_LOCK;
use crate::embed::batching;
use crate::embed::postprocess;
use crate::error::CanddingError;
use crate::error::Result;
use crate::models::EncoderInput;

impl TextEmbedding {
  pub(super) fn run<S: AsRef<str>>(
    &self,
    texts: &[S],
    role: Input,
    dim: Option<usize>,
    batch_size: Option<usize>,
  ) -> Result<Vec<Vec<f32>>> {
    if dim.is_some() && !self.descriptor.mrl {
      return Err(CanddingError::MrlUnsupported(self.descriptor.id.clone()));
    }
    if let Some(dim) = dim
      && let Some(encoder) = self.encoder.task_encoder()
      && !encoder.matryoshka_dimensions().contains(&dim)
    {
      return Err(CanddingError::UnsupportedMatryoshkaDimension {
        model: self.descriptor.id.clone(),
        requested: dim,
        supported: encoder.matryoshka_dimensions().to_vec(),
      });
    }
    let (texts, adapter) = self.prepare(texts, role)?;
    if texts.is_empty() {
      return Ok(Vec::new());
    }
    let batch_size = batch_size.unwrap_or(self.batch_size).max(1);
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let lengths = self.tokenizer.count(&refs)?;
    let order = batching::sorted_indices(&lengths);
    let mut rows = Vec::with_capacity(texts.len());
    for chunk in order.chunks(batch_size) {
      let chunk_texts: Vec<&str> = chunk.iter().map(|i| refs[*i]).collect();
      rows.extend(self.embed_chunk(&chunk_texts, dim, adapter)?);
    }
    Ok(batching::restore(&order, rows))
  }

  /// Pools, upcasts to F32, applies Dense, the optional layer norm, truncation and normalization; on Metal the
  /// whole body holds `METAL_FORWARD_LOCK`, since every op allocates from the shared buffer pool.
  fn embed_chunk(
    &self,
    texts: &[&str],
    dim: Option<usize>,
    adapter: Option<SelectedAdapter>,
  ) -> Result<Vec<Vec<f32>>> {
    let _guard = self.device.is_metal().then(|| {
      METAL_FORWARD_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
    });
    let batch = self.tokenizer.encode(texts, &self.device)?;
    let input = EncoderInput {
      input_ids: &batch.input_ids,
      attention_mask: &batch.attention_mask,
      token_type_ids: &batch.token_type_ids,
      lengths: &batch.lengths,
    };
    let pooled = match adapter {
      Some((model, index)) => {
        model.forward_pooled_with_task(&input, self.descriptor.pooling, index)?
      }
      None => self
        .encoder
        .forward_pooled(&input, self.descriptor.pooling)?,
    }
    .to_dtype(DType::F32)?;
    let pooled = self
      .dense
      .iter()
      .try_fold(pooled, |xs, dense| dense.forward(&xs))?;
    let pooled = if self.descriptor.layer_norm_after_pooling {
      postprocess::layer_norm(&pooled, 1e-5)?
    } else {
      pooled
    };
    let pooled = match dim {
      Some(dim) => postprocess::truncate_dim(&pooled, dim)?,
      None => pooled,
    };
    let pooled = if self.descriptor.normalize {
      postprocess::normalize(&pooled)?
    } else {
      pooled
    };
    postprocess::to_rows(&pooled)
  }
}
