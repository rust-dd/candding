use candle_core::DType;
use candle_core::Device;
use candle_nn::VarBuilder;
use candle_nn::VarMap;

use super::*;

/// Post-norm ends every block with an unconditional `norm2(mlp_out + residual)`; under a fresh `VarMap`,
/// `candle_nn::layer_norm`'s own default init gives every LayerNorm weight 1 and bias 0
/// (`candle-nn-0.11.0/src/layer_norm.rs`: `Init::Const(1.)` / `Init::Const(0.)`), so the stack's final output
/// must have, per token, zero mean and unit variance across the hidden dimension, exactly — a structural fact
/// about where the last norm sits, true regardless of what the (randomly initialised, genuinely non-trivial)
/// attention and feed-forward weights compute. Pre-norm's last op is a residual add with no norm after it, so a
/// several-layer stack's output would instead be the raw, generally unbounded running residual: nothing pins it
/// near unit variance, and a real pre-norm stack's own residual stream grows with every layer that adds to it.
#[test]
fn blocks_are_post_norm_so_the_final_output_is_exactly_normalized() {
  let varmap = VarMap::new();
  let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
  let mut config = tiny_config();
  config.num_hidden_layers = 4;
  let model = XlmRobertaFlashModel::load(config, vb, Some(PositionScheme::Rotary)).unwrap();
  let out = run(&model, &[vec![2, 5, 7, 9]]);
  for token in &out[0] {
    let n = token.len() as f32;
    let mean: f32 = token.iter().sum::<f32>() / n;
    let variance: f32 = token.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n;
    assert!(
      mean.abs() < 1e-3,
      "post-norm output must be centred: mean {mean}"
    );
    assert!(
      (variance - 1.0).abs() < 1e-2,
      "post-norm output must have unit variance: {variance}"
    );
  }
}
