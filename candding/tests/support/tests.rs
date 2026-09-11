//! The helpers' own tests; the module's callers are the golden suites.

use super::*;

#[test]
fn spearman_handles_ties_like_scipy() {
  let a = [1.0, 2.0, 2.0, 4.0];
  let b = [1.0, 3.0, 2.0, 4.0];
  assert!((spearman(&a, &b) - 0.9486833).abs() < 1e-6);
  assert!((spearman(&a, &a) - 1.0).abs() < 1e-12);
}
