use candle_nn::VarBuilder;

/// `encoder.layer.0.attention.self.layer_norm_q.weight`: present in `base-es` and `base-code`.
#[allow(
  dead_code,
  reason = "read by Variant::probe; probe's first caller is JinaBertModel::load in Task 5"
)]
const QK_MARKER: &str = "encoder.layer.0.attention.self.layer_norm_q.weight";
/// `encoder.layer.0.layer_norm_1.weight`: present in `base-code` alone.
#[allow(
  dead_code,
  reason = "read by Variant::probe; probe's first caller is JinaBertModel::load in Task 5"
)]
const SPLIT_MARKER: &str = "encoder.layer.0.layer_norm_1.weight";

/// Which of the three block shapes a checkpoint carries. It is not readable from `config.json`: the `-es` and
/// `-code` configs differ from their siblings only in which implementation repository `auto_map` names, and
/// candding must not follow `auto_map`. The safetensors header is the evidence, through the same
/// `contains_tensor` mechanism `BertModel::load` already uses for the `bert.` prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(
  dead_code,
  reason = "constructed by Variant::probe, whose first caller is JinaBertModel::load in Task 5"
)]
pub struct Variant {
  /// A LayerNorm over the full-width query and key projections, applied before the heads are split. The value
  /// projection is not normalized.
  pub qk_norm: bool,
  /// `layer_norm_1` and `layer_norm_2` in the layer, and an `up_gated_layer`/`down_layer` feed-forward with no
  /// norm and no residual of its own, whose activated half is the second rather than the first.
  pub split_norms: bool,
}

impl Variant {
  /// Both probes are conservative in the right direction: a probe that wrongly says *present* fails the load
  /// loudly on a missing tensor, and a probe that wrongly says *absent* is caught by the golden run, which prices
  /// it at cosine -0.093 for `base-es` and 0.196 for `base-code`. Both markers are read from layer 0, which
  /// answers for the whole encoder because every layer of every one of the six either carries them or none does.
  #[allow(
    dead_code,
    reason = "this family's first caller is JinaBertModel::load in Task 5"
  )]
  pub fn probe(vb: &VarBuilder) -> Self {
    Self {
      qk_norm: vb.contains_tensor(QK_MARKER),
      split_norms: vb.contains_tensor(SPLIT_MARKER),
    }
  }
}

#[cfg(test)]
mod tests {
  use std::collections::HashMap;

  use candle_core::DType;
  use candle_core::Device;
  use candle_core::Tensor;

  use super::*;

  fn probe_with(names: &[&str]) -> Variant {
    let one = Tensor::ones(4, DType::F32, &Device::Cpu).unwrap();
    let map: HashMap<String, Tensor> = names
      .iter()
      .map(|n| ((*n).to_string(), one.clone()))
      .collect();
    Variant::probe(&VarBuilder::from_tensors(map, DType::F32, &Device::Cpu))
  }

  /// All four combinations, three of which are real checkpoints. The header is the only evidence: the `-es` and
  /// `-code` configs differ from their siblings only in which implementation repository `auto_map` names, and
  /// candding must not follow `auto_map`.
  #[test]
  fn the_header_selects_the_block_shape() {
    assert_eq!(
      probe_with(&[]),
      Variant {
        qk_norm: false,
        split_norms: false
      },
      "small-en, base-en, base-de and base-zh"
    );
    assert_eq!(
      probe_with(&[QK_MARKER]),
      Variant {
        qk_norm: true,
        split_norms: false
      },
      "base-es"
    );
    assert_eq!(
      probe_with(&[QK_MARKER, SPLIT_MARKER]),
      Variant {
        qk_norm: true,
        split_norms: true
      },
      "base-code"
    );
    assert_eq!(
      probe_with(&[SPLIT_MARKER]),
      Variant {
        qk_norm: false,
        split_norms: true
      },
      "no published checkpoint, recorded so the probe's answer is defined rather than accidental"
    );
  }

  /// The markers are read from layer 0 only, and that is a claim about the checkpoints rather than a shortcut:
  /// every layer of every one of the six either carries these or none does. A header that disagreed between
  /// layers would fail the load loudly on the first layer that did.
  #[test]
  fn the_markers_name_layer_zero() {
    assert_eq!(
      QK_MARKER,
      "encoder.layer.0.attention.self.layer_norm_q.weight"
    );
    assert_eq!(SPLIT_MARKER, "encoder.layer.0.layer_norm_1.weight");
    assert_eq!(
      probe_with(&[
        "encoder.layer.1.attention.self.layer_norm_q.weight",
        "encoder.layer.1.layer_norm_1.weight",
      ]),
      Variant {
        qk_norm: false,
        split_norms: false
      },
      "the probe reads layer 0 and nothing else"
    );
  }
}
