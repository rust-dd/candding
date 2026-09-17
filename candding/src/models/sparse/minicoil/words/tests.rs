use super::*;

fn tokens(strs: &[&str]) -> Vec<String> {
  strs.iter().map(|s| s.to_string()).collect()
}

/// A word made of a single token carries no continuation at all: text and span are exactly that one token.
#[test]
fn a_single_token_is_its_own_whole_word() {
  let words = reconstruct(&tokens(&["hello"]));
  assert_eq!(
    words,
    vec![Word {
      text: "hello".to_string(),
      tokens: 0..1,
    }]
  );
}

/// A word split into three pieces: the first token starts it and each `##`-prefixed continuation is appended
/// with its marker stripped, so `un` + `##believ` + `##able` becomes one word, `unbelievable`, spanning all
/// three input positions.
#[test]
fn a_word_split_into_three_pieces_rejoins_into_one() {
  let words = reconstruct(&tokens(&["un", "##believ", "##able"]));
  assert_eq!(
    words,
    vec![Word {
      text: "unbelievable".to_string(),
      tokens: 0..3,
    }]
  );
}

/// Two words in one sequence, one plain and one split, prove a new non-continuation token closes the previous
/// word rather than being folded into it.
#[test]
fn a_non_continuation_token_starts_a_new_word() {
  let words = reconstruct(&tokens(&["the", "cat", "##s"]));
  assert_eq!(
    words,
    vec![
      Word {
        text: "the".to_string(),
        tokens: 0..1,
      },
      Word {
        text: "cats".to_string(),
        tokens: 1..3,
      },
    ]
  );
}

/// A `##`-prefixed token with nothing before it is not something a real tokenizer emits, but this function
/// still has to do something other than panic: it starts its own word, marker stripped.
#[test]
fn a_leading_continuation_token_starts_its_own_word_instead_of_panicking() {
  let words = reconstruct(&tokens(&["##oops"]));
  assert_eq!(
    words,
    vec![Word {
      text: "oops".to_string(),
      tokens: 0..1,
    }]
  );
}

#[test]
fn no_tokens_reconstruct_into_no_words() {
  assert_eq!(reconstruct(&[]), Vec::<Word>::new());
}
