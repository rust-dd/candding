//! `load_sparse`'s own short-circuit for a `SparseHead::M3Linear` resolved with no `sparse_linear.pt` path at all — distinct from `M3Sparse::load`'s file-existence guard one layer down, which `models::sparse::m3::tests::a_missing_sparse_linear_file_is_a_named_load_error` drives with a `Some` path that happens not to exist on disk. Nothing in the workspace exercised `load_sparse` itself reaching a `None`, so this is the missing branch, not a duplicate of that test.

use candle_core::DType;
use candle_core::Device;
use candle_nn::VarBuilder;
use candle_nn::VarMap;

use super::*;

/// The `BertConfig` fields `XlmRobertaConfig` flattens in, with no `pad_token_id` or `position_embedding_type` — both default. Never actually parsed by the mutation this test guards: `load_sparse`'s `None` short-circuit returns before `config_json` is read at all, so any well-formed JSON would do, and this is real `XlmRobertaConfig` shape rather than a placeholder, in case a future change reorders the two steps.
const MINIMAL_XLM_ROBERTA: &str = r#"{"vocab_size":8,"hidden_size":4,"num_hidden_layers":1,"num_attention_heads":1,"intermediate_size":4,"max_position_embeddings":8}"#;

/// Proves `load_sparse(SparseHead::M3Linear, .., None)` errors by name naming `sparse_linear.pt`, without ever
/// reaching `M3Sparse::load`. This is the branch at `models/mod.rs`'s own `sparse_linear.ok_or_else(..)?`, which
/// fires when the resolved snapshot carried no `sparse_linear.pt` at all — a different case from a path that is
/// present as a value but missing on disk, which is what the M3-level test above already covers.
#[test]
fn load_sparse_refuses_a_resolved_head_with_no_sparse_linear_path() {
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
  // `Box<dyn SparseModel>` is not `Debug`, so `Result::unwrap_err` cannot be called directly — matched instead,
  // the same way `embed::sparse::tests::an_unregistered_id_is_refused_by_name` handles the same `Ok` type.
  match load_sparse(
    SparseHead::M3Linear,
    MINIMAL_XLM_ROBERTA,
    vb,
    Path::new("unused"),
    None,
    None,
  ) {
    Err(CanddingError::MissingFile(path)) => {
      assert_eq!(path, PathBuf::from("sparse_linear.pt"));
    }
    Ok(_) => panic!("a resolved head with no sparse_linear path must be refused"),
    Err(other) => panic!("unexpected error: {other}"),
  }
}

/// `load_sparse`'s own `SparseHead::Bm25` arm: no in-crate caller reaches it today
/// (`embed::sparse::SparseTextEmbeddingBuilder::build` refuses a `Computed` descriptor before ever calling
/// `load_sparse`, and `Qdrant/bm25` is the only registered entry with this head), but the function is `pub` and
/// the arm exists for a caller who reaches it some other way — a hand-built `SparseDescriptor` with `head:
/// SparseHead::Bm25` and `computation: Encoded`, say. Every argument but `head` is ignored by that arm, so this
/// passes the same unused placeholders `load_sparse_refuses_a_resolved_head_with_no_sparse_linear_path` above
/// does. Untested, this five-line arm was one refactor away from returning the wrong error or being deleted as
/// dead code with nothing here to notice.
#[test]
fn load_sparse_refuses_bm25_by_name_with_no_encoder_to_build() {
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
  match load_sparse(SparseHead::Bm25, "", vb, Path::new("unused"), None, None) {
    Err(CanddingError::ComputedSparseModel { hint }) => {
      assert_eq!(hint, "Bm25TextEmbedding::builder()");
    }
    Ok(_) => panic!("SparseHead::Bm25 must be refused, not built"),
    Err(other) => panic!("unexpected error: {other}"),
  }
}
