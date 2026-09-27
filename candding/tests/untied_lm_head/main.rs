//! An untied reranker reads its `lm_head.weight` whole on the processor to take two rows, and must not keep the
//! matrix afterwards: `Qwen/Qwen3-Reranker-8B`'s is 151 669 × 4096, 1.24 GB at BF16, and the head keeps 2 × 4096 of
//! it. This binary counts every heap allocation, so its tests take one lock and run one at a time.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

use candding::BackendSupport;
use candding::DType;
use candding::Device;
use candding::DtypeBackendSupport;
use candding::Family;
use candding::RerankHead;
use candding::ScoreActivation;
use candding::TextCrossEncoder;
use candding::Unembedding;
use candding::WeightsFormat;
use candding::registry::rerank::RerankDescriptor;
use candding::registry::rerank::RerankInput;
use candding::tokenizer::PromptTemplate;
use candle_core::Tensor;

mod heap;

use heap::SERIAL;
use heap::heap_use_of;

const VOCAB: usize = 151_669;
const HIDDEN: usize = 64;
const MODULES: &str = r#"[{"idx":0,"name":"0","path":"","type":"sentence_transformers.base.modules.transformer.Transformer"},{"idx":1,"name":"1","path":"1_LogitScore","type":"sentence_transformers.cross_encoder.modules.logit_score.LogitScore"}]"#;

fn tensor(shape: &[usize], seed: usize) -> Tensor {
  let count = shape.iter().product::<usize>();
  let values = (0..count)
    .map(|i| ((i * 31 + seed * 17) as f32 * 0.013).sin() * 0.4)
    .collect::<Vec<_>>();
  Tensor::from_vec(values, shape, &Device::Cpu).unwrap()
}

/// A one-layer untied Qwen3 reranker whose embedding table and `lm_head.weight` are each `VOCAB × HIDDEN` F32, so
/// either matrix left live after a build is plain in the heap count.
fn untied_checkpoint() -> tempfile::TempDir {
  let dir = tempfile::tempdir().unwrap();
  let config = format!(
    r#"{{"model_type":"qwen3","vocab_size":{VOCAB},"hidden_size":{HIDDEN},"num_hidden_layers":1,
    "num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"intermediate_size":128,
    "max_position_embeddings":512,"rms_norm_eps":1e-6,"tie_word_embeddings":false}}"#
  );
  fs::write(dir.path().join("config.json"), config).unwrap();
  fs::write(dir.path().join("modules.json"), MODULES).unwrap();
  let tokenizer = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    .join("tests/fixtures/tiny_tokenizer_qwen3_reranker.json");
  fs::copy(tokenizer, dir.path().join("tokenizer.json")).unwrap();
  let layer = "model.layers.0";
  let shapes: [(String, Vec<usize>); 14] = [
    ("model.embed_tokens.weight".into(), vec![VOCAB, HIDDEN]),
    ("lm_head.weight".into(), vec![VOCAB, HIDDEN]),
    (format!("{layer}.self_attn.q_proj.weight"), vec![64, HIDDEN]),
    (format!("{layer}.self_attn.k_proj.weight"), vec![32, HIDDEN]),
    (format!("{layer}.self_attn.v_proj.weight"), vec![32, HIDDEN]),
    (format!("{layer}.self_attn.o_proj.weight"), vec![HIDDEN, 64]),
    (format!("{layer}.mlp.gate_proj.weight"), vec![128, HIDDEN]),
    (format!("{layer}.mlp.up_proj.weight"), vec![128, HIDDEN]),
    (format!("{layer}.mlp.down_proj.weight"), vec![HIDDEN, 128]),
    ("model.norm.weight".into(), vec![HIDDEN]),
    (format!("{layer}.input_layernorm.weight"), vec![HIDDEN]),
    (
      format!("{layer}.post_attention_layernorm.weight"),
      vec![HIDDEN],
    ),
    (format!("{layer}.self_attn.q_norm.weight"), vec![32]),
    (format!("{layer}.self_attn.k_norm.weight"), vec![32]),
  ];
  let tensors: HashMap<String, Tensor> = shapes
    .into_iter()
    .enumerate()
    .map(|(seed, (name, shape))| (name, tensor(&shape, seed)))
    .collect();
  candle_core::safetensors::save(&tensors, dir.path().join("model.safetensors")).unwrap();
  dir
}

/// The descriptor of an untied Qwen3 reranker: `LogitScore` with the three sizes' ids reading `lm_head.weight`, the
/// prompt input, F32 by default.
fn descriptor() -> RerankDescriptor {
  RerankDescriptor {
    id: "synthetic/untied-qwen3-reranker".to_string(),
    family: Family::Qwen3,
    head: RerankHead::LogitScore {
      true_token_id: 9693,
      false_token_id: 2152,
      unembedding: Unembedding::Untied,
    },
    default_max_length: 8192,
    score_activation: ScoreActivation::Identity,
    input: RerankInput::Prompt {
      template: PromptTemplate::Qwen3Reranker,
      default_instruction: Cow::Borrowed("instruction"),
    },
    alibi_variant: None,
    position_scheme: None,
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

/// On the processor the encoder's embedding table stays in the heap, so a build keeps about one `VOCAB × HIDDEN`
/// matrix. The untied `lm_head.weight` is read whole and its two rows taken before the encoder loads, so the build
/// never holds both matrices at once: its peak is about one matrix too. A head that kept the second matrix, or a
/// view into it, would keep two; one that read it after the encoder would peak at two.
#[test]
fn an_untied_build_takes_its_two_rows_before_the_encoder_and_keeps_only_them() {
  let _serial = SERIAL
    .lock()
    .unwrap_or_else(|poisoned| poisoned.into_inner());
  let dir = untied_checkpoint();
  let matrix = VOCAB * HIDDEN * 4;
  let (model, heap) = heap_use_of(|| {
    TextCrossEncoder::builder(dir.path().to_str().unwrap())
      .descriptor(descriptor())
      .device(Device::Cpu)
      .build()
      .expect("the synthetic checkpoint loads")
  });
  eprintln!(
    "matrix {matrix} bytes; build peak {} bytes, kept {} bytes",
    heap.peak, heap.kept
  );
  assert!(
    heap.kept < matrix + matrix / 4,
    "the build kept {} bytes, more than the embedding table's {matrix} and a quarter",
    heap.kept
  );
  assert!(
    heap.peak >= matrix,
    "the build never read a whole matrix: peak {} bytes against a {matrix}-byte matrix",
    heap.peak
  );
  assert!(
    heap.peak < matrix + matrix / 2,
    "the build held {} bytes at once, both matrices of {matrix}",
    heap.peak
  );
  let scores = model.rerank("query", &["document"], None).unwrap();
  assert!(scores[0].value().is_finite());
}

/// `Qwen/Qwen3-Reranker-8B`'s own tensors, at BF16 on the accelerator, through a one-layer view of its cached snapshot
/// at the commit its reference fixture was generated from, under a descriptor this test builds, so it needs no
/// registry entry: every file linked unchanged but `config.json`, which says `num_hidden_layers: 1`, so the
/// encoder reads layer 0 and the head reads the checkpoint's real 151 669 × 4096 `lm_head.weight`, the same code path
/// the whole model takes. The matrix is read whole on the processor before any encoder weight is resident and only
/// its two rows reach the device, so the heap never holds more than about one such matrix and keeps none of it: every
/// other tensor passes through the heap on its way to the device, and what stays is the tokenizer. Prints the
/// figures, the tokenizer's own heap among them, under `--nocapture`.
#[test]
#[cfg_attr(
  not(all(feature = "model-tests", any(feature = "metal", feature = "cuda"))),
  ignore
)]
fn the_8b_reads_its_lm_head_whole_and_keeps_none_of_it_in_the_heap() {
  let _serial = SERIAL
    .lock()
    .unwrap_or_else(|poisoned| poisoned.into_inner());
  let id = "Qwen/Qwen3-Reranker-8B";
  let descriptor = RerankDescriptor {
    id: id.to_string(),
    default_dtype: DType::BF16,
    ..descriptor()
  };
  let snapshot = candding::hub::resolve(
    &candding::hub::ModelSource::parse(id, "77d193c791ed757ca307ee72715aa132723da912"),
    descriptor.weights,
  )
  .expect("the cached snapshot");
  let view = tempfile::tempdir().unwrap();
  for file in fs::read_dir(&snapshot).unwrap() {
    let path = file.unwrap().path();
    let name = path.file_name().unwrap().to_owned();
    if name != "config.json" {
      std::os::unix::fs::symlink(&path, view.path().join(name)).unwrap();
    }
  }
  let mut config: serde_json::Value =
    serde_json::from_str(&fs::read_to_string(snapshot.join("config.json")).unwrap()).unwrap();
  assert_eq!(config["tie_word_embeddings"], false);
  config["num_hidden_layers"] = serde_json::json!(1);
  fs::write(view.path().join("config.json"), config.to_string()).unwrap();
  let device = candding::device::auto().expect("a device");
  assert!(
    !device.is_cpu(),
    "{id} at its BF16 default needs an accelerator"
  );
  let matrix = 151_669 * 4096 * 2;
  let (tokenizer, tokenizer_heap) =
    heap_use_of(|| tokenizers::Tokenizer::from_file(snapshot.join("tokenizer.json")).unwrap());
  drop(tokenizer);
  let (model, heap) = heap_use_of(|| {
    TextCrossEncoder::builder(view.path().to_str().unwrap())
      .descriptor(descriptor)
      .device(device)
      .build()
      .expect("the one-layer view loads")
  });
  eprintln!(
    "{id}, one layer, {:?}: lm_head.weight {matrix} bytes; build peak {} bytes, kept {} bytes; the published \
     tokenizer alone keeps {} bytes",
    model.dtype(),
    heap.peak,
    heap.kept,
    tokenizer_heap.kept
  );
  assert_eq!(model.dtype(), DType::BF16);
  assert!(
    heap.kept < matrix / 16,
    "the build kept {} bytes in the heap",
    heap.kept
  );
  assert!(
    heap.peak >= matrix,
    "the build never read a whole matrix: {} bytes",
    heap.peak
  );
  assert!(
    heap.peak < matrix + matrix / 2,
    "the build held {} bytes at once",
    heap.peak
  );
  let scores = model.rerank("query", &["document"], None).unwrap();
  assert!(scores[0].value().is_finite());
}
