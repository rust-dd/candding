//! The sparse embedding output: a row of `(index, positive weight)` pairs over a model's own output space,
//! disjoint from `Encoder`'s dense `(batch, seq, hidden)` tensor.

use std::cmp::Ordering;
use std::collections::BTreeMap;

/// A sparse row: ascending indices, each paired with one nonzero weight. What an index names is head-specific —
/// a vocabulary id for one head, a hashed term for another — so nothing here assumes a meaning beyond "fits in a
/// `u32`". Nor does anything here assume a sign: `SPLADE_PP_en_v1`, `bge-m3` and `splade-code-06B` each rectify
/// their own output before it reaches this type, so every value they ever hand in is already non-negative, but
/// `minicoil` applies a hyperbolic tangent and hands in real negative components too. This type carries whatever
/// its head computed; a head that wants only non-negative output enforces that itself, upstream of here.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseEmbedding {
  pub indices: Vec<u32>,
  pub values: Vec<f32>,
}

impl SparseEmbedding {
  /// Folds duplicate indices by maximum — two occurrences of one index are one term with one weight, not a summed
  /// one — and drops every exact zero, since a zero is a term the model did not choose. A negative value is kept:
  /// dropping it would be right for a rectified head, where negative cannot occur anyway, and wrong for
  /// `minicoil`'s signed one, where it is a real, chosen component. The result is ascending by index, so `dot` can
  /// merge rather than search.
  pub fn from_pairs(pairs: impl IntoIterator<Item = (u32, f32)>) -> Self {
    let mut folded: BTreeMap<u32, f32> = BTreeMap::new();
    for (index, value) in pairs {
      if value == 0.0 {
        continue;
      }
      let kept = folded.entry(index).or_insert(value);
      if value > *kept {
        *kept = value;
      }
    }
    let (indices, values): (Vec<u32>, Vec<f32>) = folded.into_iter().unzip();
    Self { indices, values }
  }

  pub fn len(&self) -> usize {
    self.indices.len()
  }

  pub fn is_empty(&self) -> bool {
    self.indices.is_empty()
  }

  /// The dot product over the shared indices only, the scoring rule both references declare. An index present on
  /// one side and not the other contributes nothing; both sides are ascending, so this is a merge, not a search.
  pub fn dot(&self, other: &Self) -> f32 {
    let mut sum = 0.0;
    let (mut i, mut j) = (0, 0);
    while i < self.indices.len() && j < other.indices.len() {
      match self.indices[i].cmp(&other.indices[j]) {
        Ordering::Less => i += 1,
        Ordering::Greater => j += 1,
        Ordering::Equal => {
          sum += self.values[i] * other.values[j];
          i += 1;
          j += 1;
        }
      }
    }
    sum
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// `from_pairs` is where every head's host-side fold lands: duplicates reduced by maximum (not sum — two
  /// occurrences of one token are one term with one weight), exact zeros dropped (a zero is a term the model did
  /// not choose), and ascending index order so a dot product is a merge. A negative value is kept, not dropped:
  /// index 11 below survives at -0.5, which is the behaviour `minicoil` needs from its own signed `tanh` output;
  /// index 9's exact 0.0 is the only value this fold ever removes. An empty result is valid: `bge-m3` really
  /// returns it for the empty fixture (the whitespace fixture is not empty on candding's side — it returns one
  /// entry, index 6, weight ≈0.0273 — see `ExpectedDivergence`).
  #[test]
  fn from_pairs_folds_duplicates_by_maximum_and_drops_only_exact_zero() {
    let s =
      SparseEmbedding::from_pairs([(7u32, 0.5f32), (3, 0.25), (7, 1.5), (9, 0.0), (11, -0.5)]);
    assert_eq!(s.indices, vec![3, 7, 11]);
    assert_eq!(s.values, vec![0.25, 1.5, -0.5]);
    assert!(SparseEmbedding::from_pairs([]).is_empty());
  }

  /// The dot product is the scoring rule both references declare, over the shared keys only.
  #[test]
  fn dot_multiplies_the_shared_keys_only() {
    let a = SparseEmbedding::from_pairs([(1u32, 2.0f32), (5, 3.0)]);
    let b = SparseEmbedding::from_pairs([(5u32, 4.0f32), (9, 100.0)]);
    assert_eq!(a.dot(&b), 12.0);
    assert_eq!(a.dot(&SparseEmbedding::from_pairs([])), 0.0);
  }
}
