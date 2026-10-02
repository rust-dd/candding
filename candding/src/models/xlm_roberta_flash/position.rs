//! Which positions a `Family::XlmRobertaFlash` checkpoint reads. The family's two implementation repositories default
//! `position_embedding_type` differently, `rotary` in `jinaai/xlm-roberta-flash-implementation`'s configuration class
//! and `absolute` in `jinaai/jina-reranker-v2-base-multilingual`'s own, so a checkpoint's scheme is stated by its
//! registry entry and checked against what its `config.json` names, never taken from a default.

use serde::Deserialize;
use serde::Serialize;

use crate::error::CanddingError;
use crate::error::Result;

/// How a flash checkpoint numbers its tokens, spelled as `config.json`'s `position_embedding_type` spells it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum PositionScheme {
  /// Rotary angles on the query and the key inside attention, at positions `0..seq`, with no position table:
  /// `jinaai/jina-colbert-v2`.
  Rotary,
  /// A learned table added to the token embeddings, numbered from `pad_token_id + 1` as `models::xlm_roberta`
  /// numbers it, so `max_position_embeddings - pad_token_id - 1` positions are usable:
  /// `jinaai/jina-reranker-v2-base-multilingual`, whose table is `[1026, 768]`. Skipping the table moves that
  /// checkpoint's logit by up to 4.45 and numbering it from 0 by up to 0.76 (`.superpowers/sdd/phase-5c-facts.md`
  /// §4).
  Absolute,
}

impl PositionScheme {
  /// The serde name, the `position_embedding_type` value that states this scheme.
  pub fn name(self) -> &'static str {
    match self {
      PositionScheme::Rotary => "rotary",
      PositionScheme::Absolute => "absolute",
    }
  }

  /// The scheme a `position_embedding_type` value names; `None` for one this family does not implement, the
  /// reference configuration class's third value, `alibi`, among them.
  #[doc(hidden)]
  pub fn from_config(value: &str) -> Option<Self> {
    [PositionScheme::Rotary, PositionScheme::Absolute]
      .into_iter()
      .find(|scheme| scheme.name() == value)
  }

  /// The scheme a load runs: `declared`, the registry entry's, when `config.json` names the same one. An entry that
  /// declares none, a `config.json` that names none and a disagreement are each refused, since the two
  /// implementation repositories' defaults differ and neither side can stand for the other.
  #[doc(hidden)]
  pub fn resolve(declared: Option<Self>, config: Option<&str>) -> Result<Self> {
    match declared {
      Some(scheme) if config == Some(scheme.name()) => Ok(scheme),
      _ => Err(CanddingError::PositionSchemeDisagreesWithConfig {
        declared: declared.map_or("none", PositionScheme::name).to_string(),
        config: config.unwrap_or("none").to_string(),
      }),
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// The serde spelling is the `config.json` one, which `resolve` compares against and every surface prints.
  #[test]
  fn each_scheme_serializes_as_the_config_value_that_names_it() {
    for scheme in [PositionScheme::Rotary, PositionScheme::Absolute] {
      let json = serde_json::to_value(scheme).unwrap();
      assert_eq!(json, serde_json::Value::String(scheme.name().to_string()));
      assert_eq!(PositionScheme::from_config(scheme.name()), Some(scheme));
    }
    assert_eq!(PositionScheme::from_config("alibi"), None);
    assert_eq!(PositionScheme::from_config("relative_key"), None);
  }

  #[test]
  fn resolve_keeps_the_declared_scheme_when_the_config_names_it() {
    for scheme in [PositionScheme::Rotary, PositionScheme::Absolute] {
      assert_eq!(
        PositionScheme::resolve(Some(scheme), Some(scheme.name())).unwrap(),
        scheme
      );
    }
  }

  /// A disagreement, a missing declaration and a missing config value are each refused, naming both sides.
  #[test]
  fn resolve_refuses_a_disagreement_and_either_side_missing() {
    for (declared, config, expected) in [
      (
        Some(PositionScheme::Absolute),
        Some("rotary"),
        ("absolute", "rotary"),
      ),
      (
        Some(PositionScheme::Rotary),
        Some("absolute"),
        ("rotary", "absolute"),
      ),
      (None, Some("absolute"), ("none", "absolute")),
      (Some(PositionScheme::Absolute), None, ("absolute", "none")),
      (
        Some(PositionScheme::Rotary),
        Some("alibi"),
        ("rotary", "alibi"),
      ),
    ] {
      match PositionScheme::resolve(declared, config) {
        Err(CanddingError::PositionSchemeDisagreesWithConfig { declared, config }) => {
          assert_eq!((declared.as_str(), config.as_str()), expected)
        }
        other => panic!("{declared:?} against {config:?}: {other:?}"),
      }
    }
  }
}
