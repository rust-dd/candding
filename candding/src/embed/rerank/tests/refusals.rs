//! What `TextCrossEncoderBuilder::build` refuses before it reads a single file.

use tempfile::tempdir;

use super::*;

/// A dtype the registry refuses on the CPU is refused by `build` before it resolves or reads anything. The spec is
/// an empty directory and the descriptor `BAAI/bge-reranker-v2-m3`'s registered one, whose F16 is accelerator-only:
/// `hub::resolve` accepts a local directory without a fetch, and `loader::discover` fails on the missing
/// `config.json` the moment it runs, so a refusal moved below either one surfaces as `CanddingError::MissingFile`
/// instead of `UnsupportedOnDevice`. That order is what keeps a refused CPU F16 request for the real id from
/// downloading its weights first, which a cached snapshot of the id would hide.
#[test]
fn a_dtype_the_registry_refuses_is_refused_before_anything_is_fetched() {
  let dir = tempdir().unwrap();
  let spec = dir.path().to_str().unwrap();
  let descriptor = crate::registry::rerank::lookup("BAAI/bge-reranker-v2-m3").expect("registered");
  match TextCrossEncoder::builder(spec)
    .descriptor(descriptor)
    .device(Device::Cpu)
    .dtype(DType::F16)
    .build()
  {
    Err(CanddingError::UnsupportedOnDevice { model, device, op }) => {
      assert_eq!(model, spec);
      assert_eq!(device, "cpu");
      assert!(op.contains("accelerator-only"), "{op}");
    }
    Ok(_) => panic!("a CPU F16 request against a dtype the row refuses must be refused"),
    Err(other) => panic!("unexpected error: {other}"),
  }
}

/// `registry::rerank::lookup` recognizes four ids; this id matches none of them, so `build` refuses it before
/// ever touching the network.
#[test]
fn an_unregistered_id_is_refused_by_name() {
  match TextCrossEncoder::builder("org/definitely-not-registered").build() {
    Err(CanddingError::UnregisteredRerankModel(id)) => {
      assert_eq!(id, "org/definitely-not-registered");
    }
    Ok(_) => panic!("an unregistered id must be refused"),
    Err(other) => panic!("unexpected error: {other}"),
  }
}
