//! `Qdrant/bm25`'s own text splitting — a tokenizer that is not a model tokenizer: the other five sparse heads in
//! this catalog split text with an encoder's own WordPiece or BPE vocabulary, already built by the `tokenizers`
//! crate from a published `tokenizer.json`; this head has no encoder and no vocabulary, so it splits text itself,
//! transcribed from the reference's own two functions rather than approximated from a general description of
//! "tokenize on whitespace."
//!
//! Two functions, kept separate because the reference keeps them separate and calls them in this order:
//! `fastembed.common.utils.remove_non_alphanumeric` (`re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)`) runs
//! first, over the raw document; `fastembed.sparse.utils.tokenizer.SimpleTokenizer.tokenize`
//! (`re.sub(r"[^\w]", " ", text.lower())`, then `re.sub(r"\s+", " ", text)`, then `text.strip().split()`) runs
//! second, over that result. The two regexes differ by one character class (`[^\w\s]` keeps existing whitespace
//! verbatim, `[^\w]` blanks it too), which does not change the final token set — a whitespace character survives
//! the first pass only to be blanked by the second either way — but this module keeps both steps as the reference
//! wrote them rather than fusing them into the one pass they are provably equivalent to, so a future reader can
//! still match each function here to the one line of Python it transcribes, and so a change to either regex
//! upstream has exactly one function here to update.
//!
//! Python's `\w` under the `re.UNICODE` flag (the default for a `str` pattern) means "alphanumeric or underscore,"
//! Unicode-aware; this module's own `is_word` reads `char::is_alphanumeric() || c == '_'`, which is close but not
//! proven identical across the whole of Unicode — Python's definition additionally reaches a handful of
//! characters with a Unicode numeric value that are not in general category Nd/Nl/No (some CJK and Roman-numeral
//! forms), and it does not admit the combining marks Rust's own definition of alphabetic quietly excludes either
//! way, so the two are not proven to diverge, only not proven to agree everywhere. Every fixture measured for this
//! milestone — English, Hungarian, Japanese and French text, digits, underscores and ASCII punctuation — produced
//! byte-identical tokens against a real run of the reference's own two regexes (`scripts/.venv`'s stdlib `re`,
//! no package installed for this half of the port), so this is a documented, bounded risk at the margins of
//! Unicode, not an untested guess.

/// `remove_non_alphanumeric`: a character survives unchanged if it is a Unicode word character or whitespace;
/// everything else — ASCII and Unicode punctuation and symbols alike — becomes a literal space. Run once, over
/// the raw document, before `tokenize`.
pub(crate) fn remove_non_alphanumeric(text: &str) -> String {
  text
    .chars()
    .map(|c| {
      if is_word(c) || c.is_whitespace() {
        c
      } else {
        ' '
      }
    })
    .collect()
}

/// `SimpleTokenizer.tokenize`: lowercase, blank every non-word character (including whitespace — this is the one
/// character class this function's own regex treats differently from `remove_non_alphanumeric`'s), then split on
/// whitespace. `str::to_lowercase` and `str::split_whitespace` are both Unicode-aware, matching Python's own
/// `str.lower()` and `str.split()` with no argument.
pub(crate) fn tokenize(text: &str) -> Vec<String> {
  text
    .to_lowercase()
    .chars()
    .map(|c| if is_word(c) { c } else { ' ' })
    .collect::<String>()
    .split_whitespace()
    .map(str::to_string)
    .collect()
}

/// Python's `\w`: alphanumeric or underscore, Unicode-aware. See this module's own doc comment for the one
/// documented gap between this and Python's exact definition.
fn is_word(c: char) -> bool {
  c.is_alphanumeric() || c == '_'
}

#[cfg(test)]
mod tests {
  use super::*;

  /// Pinned against a real run of the reference's own two regexes in this session (`scripts/.venv`'s stdlib
  /// `re`, no package needed for either function): `"The quick brown fox jumps over the lazy dog."` tokenizes to
  /// exactly these nine lowercase words, the trailing period dropped as a separator rather than surviving as a
  /// token of its own.
  #[test]
  fn tokenizes_a_short_english_sentence() {
    let cleaned = remove_non_alphanumeric("The quick brown fox jumps over the lazy dog.");
    let tokens = tokenize(&cleaned);
    assert_eq!(
      tokens,
      vec![
        "the", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog"
      ]
    );
  }

  /// `fastembed.sparse.utils.tokenizer.SimpleTokenizer.tokenize` turns every character outside `\w` into a space
  /// (`re.sub(r"[^\w]", " ", ...)`), and `_` is a `\w` character, so a lone underscore survives tokenization as its
  /// own one-character token and is dropped later, by the punctuation filter, not by this module. An independent
  /// re-run of that pipeline reproduced the case (`.superpowers/sdd/phase-3d-review.md`, "Independent re-run of the
  /// bm25 reference").
  #[test]
  fn a_lone_underscore_is_its_own_token() {
    let cleaned = remove_non_alphanumeric("hello _ world");
    assert_eq!(tokenize(&cleaned), vec!["hello", "_", "world"]);
  }

  /// Non-word, non-whitespace punctuation and symbols vanish entirely rather than becoming their own tokens —
  /// unlike `bm42`'s WordPiece input, where a pre-tokenizer isolates a symbol into its own token first, this
  /// tokenizer's own regex erases a bare symbol before a token is ever formed around it. Measured against the
  /// `code` fixture's own reference run: none of `<`, `>`, `=`, `(`, `)`, `{`, `}`, `:`, `;`, `!`, `"`, `.`, `,`
  /// survive as a token of their own anywhere in that fixture.
  #[test]
  fn bare_punctuation_and_symbols_vanish_rather_than_becoming_tokens() {
    let text = "fn main() { let xs: Vec<f32> = (0..10).map(|i| i as f32 * 0.5).collect(); }";
    let cleaned = remove_non_alphanumeric(text);
    let tokens = tokenize(&cleaned);
    for symbol in ["<", ">", "=", "(", ")", "{", "}", ":", ";", "!", ".", ","] {
      assert!(
        !tokens.contains(&symbol.to_string()),
        "{symbol} in {tokens:?}"
      );
    }
    assert_eq!(
      tokens,
      vec![
        "fn", "main", "let", "xs", "vec", "f32", "0", "10", "map", "i", "i", "as", "f32", "0", "5",
        "collect"
      ]
    );
  }

  /// Non-Latin, non-whitespace-delimited scripts are a real, documented limitation of this reference's own
  /// tokenizer, not something this port introduces: Japanese has no spaces between words, and a run of Unicode
  /// word characters with nothing but word characters between them is one token regardless of how many
  /// linguistic words it spells. Measured directly against the reference: `"東京タワーは高いです"` (which reads,
  /// word by word, roughly "Tokyo tower is tall") tokenizes to one single, undivided token, not five.
  #[test]
  fn a_whitespace_free_script_is_one_undivided_token() {
    let cleaned = remove_non_alphanumeric("東京タワーは高いです。");
    assert_eq!(tokenize(&cleaned), vec!["東京タワーは高いです"]);
  }

  /// Accented Latin script lowercases and tokenizes correctly (Hungarian `ű`/`ő`/`á` are Unicode alphabetic, so
  /// `is_word` keeps them, and `to_lowercase` is Unicode-aware) — measured against the reference's own run on
  /// the same text.
  #[test]
  fn accented_latin_words_lowercase_and_tokenize_as_single_words() {
    let cleaned = remove_non_alphanumeric("Árvíztűrő tükörfúrógép");
    assert_eq!(tokenize(&cleaned), vec!["árvíztűrő", "tükörfúrógép"]);
  }

  #[test]
  fn empty_and_whitespace_only_text_tokenizes_to_nothing() {
    assert!(tokenize(&remove_non_alphanumeric("")).is_empty());
    assert!(tokenize(&remove_non_alphanumeric("   \n\t  ")).is_empty());
  }

  /// A run of whitespace collapses to nothing between tokens regardless of how it is made up — spaces, tabs and
  /// newlines together produce the same split as a single space would.
  #[test]
  fn mixed_whitespace_runs_collapse_between_tokens() {
    let cleaned = remove_non_alphanumeric("a \t\n  b");
    assert_eq!(tokenize(&cleaned), vec!["a", "b"]);
  }
}
