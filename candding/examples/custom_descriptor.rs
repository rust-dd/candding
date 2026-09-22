//! Load a BERT checkpoint that is not in the registry by supplying its descriptor.

use candding::BackendSupport;
use candding::DType;
use candding::DtypeBackendSupport;
use candding::Family;
use candding::ModelDescriptor;
use candding::Pooling;
use candding::TextEmbedding;

fn main() -> candding::Result<()> {
  let descriptor = ModelDescriptor {
    id: "sentence-transformers/all-MiniLM-L12-v2".to_string(),
    family: Family::Bert,
    dim: 384,
    default_max_length: 128,
    pooling: Pooling::Mean,
    normalize: true,
    query_template: None,
    passage_template: None,
    default_instruction: None,
    dense_dirs: Vec::new(),
    mrl: false,
    layer_norm_after_pooling: false,
    license: "Apache-2.0".to_string(),
    size_gb: 0.13,
    gated: false,
    phase: 0,
    backends: BackendSupport::untested(),
    default_dtype: DType::F32,
    dtype_backends: DtypeBackendSupport::untested(),
  };
  let model = TextEmbedding::builder(descriptor.id.clone())
    .descriptor(descriptor)
    .build()?;
  let rows = model.embed(&["a sentence outside the registry"], None)?;
  println!(
    "dim {} norm {:.4}",
    rows[0].len(),
    rows[0].iter().map(|v| v * v).sum::<f32>().sqrt()
  );
  Ok(())
}
