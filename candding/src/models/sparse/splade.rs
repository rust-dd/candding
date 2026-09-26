//! `prithivida/Splade_PP_en_v1`'s sparse head: a BERT masked-language-model head pooled by max over the sequence.
//! `1_SpladePooling/config.json`'s `activation_function: "relu"` names only the pooling's own nonlinearity —
//! `relu` and `log1p` both apply to every logit, unconditionally, before the max.

use candle_core::DType;
use candle_core::Module;
use candle_core::Tensor;
use candle_nn::Linear;
use candle_nn::VarBuilder;
use candle_nn::linear;

use crate::error::Result;
use crate::layers::activation::Activation;
use crate::layers::layer_norm::LayerNorm;
use crate::models::Encoder;
use crate::models::EncoderInput;
use crate::models::SparseModel;
use crate::models::bert::BertConfig;
use crate::models::bert::BertModel;
use crate::sparse::SparseEmbedding;

/// Positions per fold of the running `(batch, vocab)` maximum the head keeps instead of ever materializing
/// `(batch, seq, vocab)`. The sparse pipeline drives this head at its own default batch of 8
/// (`embed::sparse::DEFAULT_BATCH_SIZE`), not the dense builder's 32: at 8 and SPLADE's 512-position cap, that
/// full tensor would be `8 × 512 × 30522 × 4 = 500 072 448` bytes (476.9 MiB) of F32; the running maximum this
/// head keeps instead is `8 × 30522 × 4 = 976 704` bytes (953.8 KiB) — still a 512× reduction, one row of `vocab`
/// per input row rather than one per position, whatever the batch. `CHUNK = 64` keeps one chunk's own logits at
/// `8 × 64 × 30522 × 4 = 62 509 056` bytes (59.6 MiB), eight chunks over a full 512-token sequence. A caller can
/// still ask this pipeline to batch as large as the dense builder's own default, the ceiling `embed::sparse`
/// documents: at 32 the full tensor would be `32 × 512 × 30522 × 4 = 2 000 289 792` bytes (1.86 GiB) and one
/// chunk `32 × 64 × 30522 × 4 = 250 036 224` bytes (238 MiB), still small enough to leave headroom on this
/// project's 36 GiB shared machine, the reason this head chunks at all.
const CHUNK: usize = 64;

/// `prithivida/Splade_PP_en_v1`'s sparse head, built on `bert::BertModel`.
pub struct SpladeSparse {
  bert: BertModel,
  transform: Linear,
  transform_norm: LayerNorm,
  /// `(vocab, hidden)`. The published pickle ties this to `bert.embeddings.word_embeddings.weight` — same
  /// storage, not a separately trained matrix — so `load` reads it once, through `BertModel::embed_tokens`, the
  /// accessor that hands back the tensor `bert` already holds, rather than reading that name a second time from
  /// the checkpoint's own `VarBuilder`. `Linear`'s own weight convention is already `(out, in)`, so decoding
  /// transposes this, never uses it as read.
  decoder_weight: Tensor,
  /// Read from `cls.predictions.bias`. `cls.predictions.decoder.bias` is tied to the same storage in the
  /// published pickle; either name reads the same values, and this is the one `BertLMPredictionHead` itself owns.
  decoder_bias: Tensor,
  vocab_size: usize,
  chunk: usize,
}

impl SpladeSparse {
  /// Builds the BERT encoder at `bert.` and the MLM head's own tensors at `cls.predictions.`.
  pub fn load(config: BertConfig, vb: VarBuilder) -> Result<Self> {
    let hidden_size = config.hidden_size;
    let vocab_size = config.vocab_size;
    let eps = config.layer_norm_eps;
    let bert = BertModel::load(config, vb.pp("bert"))?;
    let transform_vb = vb.pp("cls").pp("predictions").pp("transform");
    let transform = linear(hidden_size, hidden_size, transform_vb.pp("dense"))?;
    let transform_norm = LayerNorm::load(transform_vb.pp("LayerNorm"), hidden_size, eps)?;
    let decoder_weight = bert.embed_tokens().clone();
    let decoder_bias = vb.pp("cls").pp("predictions").get(vocab_size, "bias")?;
    Ok(Self {
      bert,
      transform,
      transform_norm,
      decoder_weight,
      decoder_bias,
      vocab_size,
      chunk: CHUNK,
    })
  }

  /// `transform_norm(gelu_erf(transform(h))) · decoder_weightᵀ + decoder_bias` — the MLM head's own logits, before
  /// any masking or pooling.
  fn chunk_logits(&self, h_chunk: &Tensor) -> Result<Tensor> {
    let t = self.transform.forward(h_chunk)?;
    let t = Activation::Gelu.forward(&t)?;
    let t = self.transform_norm.forward(&t)?;
    let decoder = Linear::new(self.decoder_weight.clone(), Some(self.decoder_bias.clone()));
    Ok(decoder.forward(&t)?)
  }

  /// Chunks `hidden` over its sequence axis and folds a running `(batch, vocab)` maximum with `broadcast_maximum`
  /// instead of ever materializing `(batch, seq, vocab)` — see `CHUNK`'s own doc for the byte counts. Each chunk's
  /// logits are masked to 0 before `relu`, not after: a padded position's logit can be any sign, and masking after
  /// `relu` would floor it at 0 only by coincidence rather than by construction.
  fn pool_logits(&self, hidden: &Tensor, attention_mask: &Tensor) -> Result<Vec<SparseEmbedding>> {
    let (_, seq, _) = hidden.dims3()?;
    let mut pooled: Option<Tensor> = None;
    let mut start = 0;
    while start < seq {
      let len = self.chunk.min(seq - start);
      let h_chunk = hidden.narrow(1, start, len)?;
      let mask_chunk = attention_mask
        .narrow(1, start, len)?
        .to_dtype(hidden.dtype())?
        .unsqueeze(2)?;
      let masked = self.chunk_logits(&h_chunk)?.broadcast_mul(&mask_chunk)?;
      // candle has no `log1p`; `affine(1.0, 1.0)` then `log` is one fused multiply-add and one `log`, always after
      // `relu`. The rewrite's own cost is negligible here: at SPLADE's smallest surviving weight this port
      // measured (x ≈ 0.006472), `(1.0 + x).ln()` differs from an accurate `ln_1p(x)` by about 8.4e-9 in F32
      // (1.3e-6 relative to the log1p value) and 3.3e-17 in F64 — far under any tolerance this crate compares
      // against.
      let weight = masked.relu()?.affine(1.0, 1.0)?.log()?;
      let chunk_max = weight.max(1)?;
      pooled = Some(match pooled {
        Some(prev) => prev.broadcast_maximum(&chunk_max)?,
        None => chunk_max,
      });
      start += len;
    }
    let pooled =
      pooled.expect("hidden carries at least one position: every EncoderInput has a CLS token");
    let rows = pooled.to_dtype(DType::F32)?.to_vec2::<f32>()?;
    Ok(
      rows
        .into_iter()
        .map(|row| {
          SparseEmbedding::from_pairs(row.into_iter().enumerate().map(|(i, v)| (i as u32, v)))
        })
        .collect(),
    )
  }
}

impl SparseModel for SpladeSparse {
  fn forward(&self, input: &EncoderInput) -> Result<Vec<SparseEmbedding>> {
    let hidden = self.bert.forward(input)?;
    self.pool_logits(&hidden, input.attention_mask)
  }

  fn vocab_size(&self) -> usize {
    self.vocab_size
  }

  fn max_position_embeddings(&self) -> usize {
    self.bert.max_position_embeddings()
  }

  fn weights_dtype(&self) -> DType {
    self.bert.weights_dtype()
  }
}

#[cfg(test)]
mod tests;
