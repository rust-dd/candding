//! Pooling of per-token hidden states into one vector per sequence.

use serde::Deserialize;
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pooling {
  Cls,
  Mean,
  LastToken,
}
