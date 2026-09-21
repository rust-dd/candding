use candle_core::DType;
use candle_core::Device;
use candle_nn::VarBuilder;
use candle_nn::VarMap;

use super::*;
use crate::error::CanddingError;

/// `XlmRobertaFlashConfig::ensure_supported` is unit-tested directly in `config.rs`; this proves the refusal
/// actually reaches `XlmRobertaFlashModel::load` (called first, before any tensor is requested) rather than being
/// a check nothing on the load path calls.
#[test]
fn a_non_rotary_position_scheme_is_refused_at_load() {
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
  let mut config = tiny_config();
  config.position_embedding_type = "absolute".to_string();
  assert!(matches!(
    XlmRobertaFlashModel::load(config, vb).unwrap_err(),
    CanddingError::UnsupportedArchitecture(_)
  ));
}
