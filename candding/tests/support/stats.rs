//! Rank correlation, split out so the module stays inside the file-size rule.

/// Spearman rank correlation with average ranks for ties, matching scipy.
pub fn spearman(a: &[f64], b: &[f64]) -> f64 {
  pearson(&ranks(a), &ranks(b))
}

fn ranks(xs: &[f64]) -> Vec<f64> {
  let mut order: Vec<usize> = (0..xs.len()).collect();
  order.sort_by(|i, j| xs[*i].partial_cmp(&xs[*j]).expect("finite"));
  let mut ranks = vec![0.0; xs.len()];
  let mut start = 0;
  while start < order.len() {
    let mut end = start;
    while end + 1 < order.len() && xs[order[end + 1]] == xs[order[start]] {
      end += 1;
    }
    let average = (start + end) as f64 / 2.0 + 1.0;
    for slot in &order[start..=end] {
      ranks[*slot] = average;
    }
    start = end + 1;
  }
  ranks
}

fn pearson(a: &[f64], b: &[f64]) -> f64 {
  let n = a.len() as f64;
  let mean_a = a.iter().sum::<f64>() / n;
  let mean_b = b.iter().sum::<f64>() / n;
  let cov: f64 = a
    .iter()
    .zip(b)
    .map(|(x, y)| (x - mean_a) * (y - mean_b))
    .sum();
  let var_a: f64 = a.iter().map(|x| (x - mean_a).powi(2)).sum();
  let var_b: f64 = b.iter().map(|y| (y - mean_b).powi(2)).sum();
  cov / (var_a * var_b).sqrt()
}
