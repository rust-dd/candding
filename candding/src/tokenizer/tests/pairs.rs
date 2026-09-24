//! `TextTokenizer::encode_pairs` and `count_pairs`, split out of `tests/mod.rs` the same way `markers.rs` already is.

use candle_core::Device;

use super::tiny;
use crate::tokenizer::PairTruncationPolicy;

/// Builds `n` single-token words from the fixture's own one-token vocabulary (`a`, `b`, `c`, `d`), so a test can
/// name an exact real-token count directly rather than counting subwords by hand.
fn words(n: usize) -> String {
  ["a", "b", "c", "d"]
    .iter()
    .cycle()
    .take(n)
    .copied()
    .collect::<Vec<_>>()
    .join(" ")
}

/// `(query_real, document_real)`, recovered from a single-row batch's own `token_type_ids`: `[CLS] query [SEP]`
/// is the `0` run (two positions of fixed overhead), `document [SEP]` is the `1` run (one position of fixed
/// overhead) — the `BertProcessing` post-processor's own layout, confirmed directly against the vendored
/// `tokenizers` crate source (`processors/bert.rs`) rather than assumed.
fn query_and_document_real_lengths(type_ids: &[u32]) -> (usize, usize) {
  let zeros = type_ids.iter().filter(|&&t| t == 0).count();
  let ones = type_ids.iter().filter(|&&t| t == 1).count();
  (zeros - 2, ones - 1)
}

/// Proves a pair is encoded as a real two-segment pair, not string concatenation run through the single-sequence
/// path — distinguished by something a concatenation would get wrong, not merely by a different token count.
/// `.superpowers/sdd/phase-5-facts.md` §1.3 measures exactly this shape live: `token_type_ids` reads
/// `[0,0,...,0,1,1,...,1]` for a real pair. Concatenation has no concept of a second segment at all, so it is
/// structurally incapable of producing anything but an all-zero `token_type_ids` row, regardless of what text it
/// is given — that is the property this test checks, not a coincidence of these particular words.
#[test]
fn a_pair_encodes_as_a_pair_not_a_concatenation() {
  let tokenizer = tiny(64);
  let pair = tokenizer
    .encode_pairs(
      &[("a b", "c d")],
      PairTruncationPolicy::LongestFirst,
      &Device::Cpu,
    )
    .unwrap();
  let pair_types = pair.token_type_ids.to_vec2::<u32>().unwrap()[0].clone();
  assert!(
    pair_types.contains(&1),
    "a real pair's document segment must carry type id 1: {pair_types:?}"
  );
  assert_eq!(
    pair.input_ids.dims(),
    &[1, 7],
    "[CLS] a b [SEP] c d [SEP] — two SEPs, one closing each segment"
  );

  let concatenated = tokenizer.encode(&["a b c d"], &Device::Cpu).unwrap();
  let concat_types = concatenated.token_type_ids.to_vec2::<u32>().unwrap()[0].clone();
  assert!(
    concat_types.iter().all(|&t| t == 0),
    "plain concatenation as one sequence can only ever produce an all-zero token_type_ids row: {concat_types:?}"
  );
  assert_eq!(
    concatenated.input_ids.dims(),
    &[1, 6],
    "[CLS] a b c d [SEP] — one SEP; concatenation has no second segment to close"
  );
}

/// `LongestFirst` truncates the side it claims: whichever side is *currently* longer, not a fixed side. A query
/// far longer than its document is the side that shrinks here, proving this policy does not special-case the
/// query the way `PreserveQueryToThreeQuarters` does.
#[test]
fn longest_first_trims_whichever_side_is_currently_longer() {
  let tokenizer = tiny(10);
  let query = words(10);
  let document = words(2);
  let batch = tokenizer
    .encode_pairs(
      &[(query.as_str(), document.as_str())],
      PairTruncationPolicy::LongestFirst,
      &Device::Cpu,
    )
    .unwrap();
  let type_ids = &batch.token_type_ids.to_vec2::<u32>().unwrap()[0];
  assert_eq!(
    query_and_document_real_lengths(type_ids),
    (5, 2),
    "the 10-token query is the longer side and is the one trimmed, down to 5; \
     the already-short 2-token document is untouched"
  );
}

/// `PreserveQueryToThreeQuarters` truncates the side it claims: the query is capped at exactly three quarters of
/// `max_length` and never reduced further, no matter how much the document still has to give up after that.
#[test]
fn preserve_query_to_three_quarters_only_trims_the_document() {
  let tokenizer = tiny(20);
  let query = words(16);
  let document = words(10);
  let batch = tokenizer
    .encode_pairs(
      &[(query.as_str(), document.as_str())],
      PairTruncationPolicy::PreserveQueryToThreeQuarters,
      &Device::Cpu,
    )
    .unwrap();
  let type_ids = &batch.token_type_ids.to_vec2::<u32>().unwrap()[0];
  assert_eq!(
    query_and_document_real_lengths(type_ids),
    (15, 2),
    "the 16-token query is capped at three quarters of 20 (15) and never reduced further; \
     the document gives up the rest of the budget, trimmed from 10 down to 2"
  );
}

/// The truncation policy is read from its own argument on every call, not fixed once and reused: the identical
/// over-long pair produces two different, policy-correct outcomes depending on which `PairTruncationPolicy` is
/// passed. This is the failure this test exists to catch: a `RerankEntry::pair_truncation` value silently
/// ignored, or one checkpoint's entry accidentally reading another's, would make this call produce the *same*
/// outcome for both policies instead of two different ones.
#[test]
fn swapping_the_policy_swaps_which_side_survives_truncation() {
  let tokenizer = tiny(20);
  let query = words(16);
  let document = words(10);

  let longest_first = tokenizer
    .encode_pairs(
      &[(query.as_str(), document.as_str())],
      PairTruncationPolicy::LongestFirst,
      &Device::Cpu,
    )
    .unwrap();
  let preserve_query = tokenizer
    .encode_pairs(
      &[(query.as_str(), document.as_str())],
      PairTruncationPolicy::PreserveQueryToThreeQuarters,
      &Device::Cpu,
    )
    .unwrap();

  let longest_first_lengths =
    query_and_document_real_lengths(&longest_first.token_type_ids.to_vec2::<u32>().unwrap()[0]);
  let preserve_query_lengths =
    query_and_document_real_lengths(&preserve_query.token_type_ids.to_vec2::<u32>().unwrap()[0]);

  assert_ne!(
    longest_first_lengths, preserve_query_lengths,
    "the same over-long pair must truncate differently under the two policies: \
     LongestFirst {longest_first_lengths:?}, PreserveQueryToThreeQuarters {preserve_query_lengths:?}"
  );
  assert_eq!(longest_first_lengths, (9, 8));
  assert_eq!(preserve_query_lengths, (15, 2));
}

/// `count_pairs` returns `encode_pairs`'s own lengths for a batch of unequal pairs, several of them cut to the
/// budget, under both policies, while `encode_pairs` pads every row to the longest one: the counts are each
/// pair's real tokens, not the batch width. The long query against `a` counts 20 under `LongestFirst` and 19
/// under `PreserveQueryToThreeQuarters`, so a count that ignored the policy would differ from the batch.
#[test]
fn count_pairs_equals_the_lengths_of_the_padded_batch_under_both_policies() {
  let tokenizer = tiny(20);
  let long = words(24);
  let pairs = [
    ("a", "a"),
    ("", ""),
    (long.as_str(), "a"),
    ("a b", long.as_str()),
    (long.as_str(), long.as_str()),
  ];
  for policy in [
    PairTruncationPolicy::LongestFirst,
    PairTruncationPolicy::PreserveQueryToThreeQuarters,
  ] {
    let counts = tokenizer.count_pairs(&pairs, policy).unwrap();
    let batch = tokenizer
      .encode_pairs(&pairs, policy, &Device::Cpu)
      .unwrap();
    assert_eq!(counts, batch.lengths, "{policy:?}");
    assert_eq!(
      batch.input_ids.dims()[1],
      *counts.iter().max().unwrap(),
      "{policy:?}: the batch is padded to its longest pair"
    );
    assert!(
      counts.iter().min() < counts.iter().max(),
      "{policy:?}: {counts:?}"
    );
  }
  assert_eq!(
    tokenizer
      .count_pairs(&pairs[2..3], PairTruncationPolicy::LongestFirst)
      .unwrap(),
    vec![20]
  );
  assert_eq!(
    tokenizer
      .count_pairs(
        &pairs[2..3],
        PairTruncationPolicy::PreserveQueryToThreeQuarters
      )
      .unwrap(),
    vec![19]
  );
}
