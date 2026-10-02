//! The concept pages' Rust blocks compile here, so none can drift from the crate without failing the default suite.

mod snippets;

use std::fs;
use std::path::Path;

const SNIPPETS: &str = include_str!("snippets.rs");

/// The lines that carry code, trimmed, so indentation and blank lines do not decide a match.
fn code_lines(text: &str) -> Vec<&str> {
  text
    .lines()
    .map(str::trim)
    .filter(|line| !line.is_empty())
    .collect()
}

/// Every fenced Rust block of every concept page, with the page it is on.
fn concept_blocks() -> Vec<(String, String)> {
  let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../website/content/docs/concepts");
  let mut pages: Vec<_> = fs::read_dir(&dir)
    .unwrap()
    .map(|entry| entry.unwrap().path())
    .filter(|path| path.extension().is_some_and(|ext| ext == "mdx"))
    .collect();
  pages.sort();
  let mut blocks = Vec::new();
  for page in pages {
    let text = fs::read_to_string(&page).unwrap();
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
      if line.trim_end() == "```rust" {
        let block: Vec<&str> = lines
          .by_ref()
          .take_while(|l| l.trim_end() != "```")
          .collect();
        let name = page.file_name().unwrap().to_string_lossy().into_owned();
        blocks.push((name, block.join("\n")));
      }
    }
  }
  blocks
}

#[test]
fn every_rust_block_on_a_concept_page_is_compiled_here() {
  let blocks = concept_blocks();
  assert!(blocks.len() >= 7, "found {} blocks", blocks.len());
  let snippets = code_lines(SNIPPETS);
  for (page, block) in &blocks {
    let block = code_lines(block);
    assert!(
      snippets
        .windows(block.len())
        .any(|window| window == block.as_slice()),
      "{page}: a Rust block that tests/concept_snippets/snippets.rs does not hold verbatim:\n{}",
      block.join("\n")
    );
  }
}

#[test]
fn a_block_with_a_changed_line_is_not_matched() {
  let snippets = code_lines(SNIPPETS);
  let edited = code_lines("let query = model.query_embed(&[\"a slow fox\"], None)?;");
  assert!(
    !snippets
      .windows(edited.len())
      .any(|window| window == edited.as_slice())
  );
}
