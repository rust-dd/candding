//! A machine check for the convention `.superpowers/sdd/phase-4b-review.md` (M5) found was only hand-kept over the
//! workflow files: a non-commercial catalog entry must never be named in any file under `.github/workflows/`, since
//! no workflow's own model-fetching or golden-test steps check a licence before running — nothing in `ci.yml`,
//! `metal.yml` or `metal-dtype-smoke.yml`, which fetches models and runs golden modules on every push, would refuse to
//! download and score a non-commercial checkpoint's weights if one were ever added there. The directory is read
//! rather than a list of names, so a workflow added later is covered the day it lands
//! (`.superpowers/sdd/phase-5c-review.md` M2 found the smoke workflow outside a two-file list). A line whose first
//! non-blank character is `#` is a YAML comment and runs nothing, so it is not searched: `metal-dtype-smoke.yml`'s
//! header names `naver/splade-code-06B` in one to say why the workflow does not run it. Scans every dense,
//! sparse, multi-vector and rerank entry (`registry::all`/`registry::sparse::all`/`registry::multi_vector::all`/
//! `registry::rerank::all`), not only the three non-commercial ones registered today, so a future entry (the roadmap
//! already names `jinaai/jina-embeddings-v3`) is covered the moment it is registered, with no second place to
//! remember to update; `jinaai/jina-reranker-v2-base-multilingual` (CC-BY-NC-4.0) is the third, reached by the rerank
//! loop the day Phase 5c registered it. The fourth loop, over `registry::rerank`, is added by Phase 5a Part 3:
//! `.superpowers/sdd/phase-5-facts.md`'s own intro already named this exact gap ("there is no fourth loop over a
//! reranking registry, because none exists yet") before any rerank entry existed to be scanned; both entries this
//! part registers are permissively licensed (MIT, Apache-2.0), so this addition does not change
//! `checked_non_commercial`'s own count, only what the guard now actually reaches. Offline and feature-free: every
//! file is read from disk and the registry needs no network, so this runs in `cargo test --workspace` on every push.

use std::fs;
use std::path::Path;
use std::path::PathBuf;

use candding::registry;

/// `"non-commercial"` (case-insensitive) or a `-nc-`/`-nc` segment — matches both licence strings this catalog
/// carries today (`"CC-BY-NC-4.0"`, `"NAVER Non-Commercial (Splade-Code)"`) by their shared convention rather than
/// by hardcoding either literal, so a differently-worded future non-commercial licence that follows either
/// convention is still caught without editing this function.
fn is_non_commercial(license: &str) -> bool {
  let lower = license.to_lowercase();
  lower.contains("non-commercial") || lower.contains("-nc-") || lower.ends_with("-nc")
}

/// `text` without its comment lines. A comment after other text on its line stays, so an id beside a step is still
/// found.
fn without_comment_lines(text: &str) -> String {
  text
    .lines()
    .filter(|line| !line.trim_start().starts_with('#'))
    .collect::<Vec<_>>()
    .join("\n")
}

/// Every file under `dir`, at any depth, with its text less its comment lines, in path order.
fn files_under(dir: &Path) -> Vec<(PathBuf, String)> {
  let mut entries: Vec<PathBuf> = fs::read_dir(dir)
    .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
    .map(|entry| entry.unwrap().path())
    .collect();
  entries.sort();
  let mut files = Vec::new();
  for path in entries {
    if path.is_dir() {
      files.extend(files_under(&path));
    } else {
      let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
      files.push((path, without_comment_lines(&text)));
    }
  }
  files
}

#[test]
fn non_commercial_entries_are_named_in_no_workflow_file() {
  let workflows = files_under(
    &PathBuf::from(env!("CARGO_MANIFEST_DIR"))
      .join("..")
      .join(".github/workflows"),
  );
  assert!(
    !workflows.is_empty(),
    "no workflow file was read; the guard is inert"
  );
  let mut checked_total = 0;
  let mut checked_non_commercial = 0;
  // A closure rather than a free function so the workflow texts and the two counters stay local to this one test.
  let mut check = |id: &str, license: &str| {
    checked_total += 1;
    if !is_non_commercial(license) {
      return;
    }
    checked_non_commercial += 1;
    for (path, text) in &workflows {
      assert!(
        !text.contains(id),
        "{id} is non-commercial ({license}) and must not be named in {}",
        path.display()
      );
    }
  };
  for descriptor in registry::all() {
    check(&descriptor.id, &descriptor.license);
  }
  for descriptor in registry::sparse::all() {
    check(&descriptor.id, &descriptor.license);
  }
  for descriptor in registry::multi_vector::all() {
    check(&descriptor.id, &descriptor.license);
  }
  for descriptor in registry::rerank::all() {
    check(&descriptor.id, &descriptor.license);
  }
  assert!(
    checked_non_commercial >= 3,
    "expected at least the three known non-commercial entries (naver/splade-code-06B, \
     jinaai/jina-colbert-v2, jinaai/jina-reranker-v2-base-multilingual) to be found and checked; found \
     {checked_non_commercial} of {checked_total} total registered entries — this guard is inert if that count \
     ever drops to 0"
  );
}
