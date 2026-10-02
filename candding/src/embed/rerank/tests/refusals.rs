//! What `TextCrossEncoderBuilder::build` refuses before it reads a single file.

use tempfile::tempdir;

use super::*;
use crate::registry::Backend;
use crate::registry::Catalog;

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
    Err(err @ CanddingError::UnsupportedOnDevice { .. }) => {
      assert!(err.to_string().contains("accelerator-only"), "{err}");
      let CanddingError::UnsupportedOnDevice {
        model,
        backend,
        dtype,
      } = err
      else {
        unreachable!()
      };
      assert_eq!(
        (model.as_str(), backend, dtype),
        (spec, Backend::Cpu, DType::F16)
      );
    }
    Ok(_) => panic!("a CPU F16 request against a dtype the row refuses must be refused"),
    Err(other) => panic!("unexpected error: {other}"),
  }
}

/// `registry::rerank::lookup` recognizes only the registered rerank ids; this id matches none of them, so `build`
/// refuses it before ever touching the network.
#[test]
fn an_unregistered_id_is_refused_by_name() {
  match TextCrossEncoder::builder("org/definitely-not-registered").build() {
    Err(CanddingError::UnregisteredModel { id, catalog }) => {
      assert_eq!(id, "org/definitely-not-registered");
      assert_eq!(catalog, Catalog::Rerank);
    }
    Ok(_) => panic!("an unregistered id must be refused"),
    Err(other) => panic!("unexpected error: {other}"),
  }
}

/// A pair entry has no instruction slot, so an instruction is refused by name, for scoring and for counting alike,
/// before any row reaches the model and even when there is no document to score.
#[test]
fn a_pair_entry_refuses_an_instruction_by_name() {
  let model = stub_model(Box::new(PanicsIfCalled), 512, 8);
  let empty: [&str; 0] = [];
  let refusals = [
    model
      .rerank_with_instruction("a", &["a b"], "judge it", None)
      .err(),
    model.rerank_with_instruction("a", &empty, "", None).err(),
    model
      .pair_token_count_with_instruction("a", &["a b"], "judge it")
      .err(),
  ];
  for refused in refusals {
    match refused {
      Some(err @ CanddingError::InstructionOnPairInput { .. }) => {
        let message = err.to_string();
        assert!(message.contains("stub/rerank"), "{message}");
        assert!(message.contains("instruction"), "{message}");
      }
      other => panic!("expected an instruction refusal, got {other:?}"),
    }
  }
  assert_eq!(model.pair_token_count("a", &["a b"]).unwrap(), [6]);
}
