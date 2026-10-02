---
name: docs-writing
description: Use when adding or changing a page under website/content/docs/, when a new model family or model lands, or when public/models.json looks stale — covers the page templates, frontmatter contract, sidebar rules, generated data, compiled examples, prose rules and what the audit enforces.
---

# Docs writing — candding

The site lives in `website/` (Fumadocs + Next.js + MDX, built with Bun). Pages are `website/content/docs/<name>.mdx` or `<section>/<name>.mdx` with a `meta.json` sidebar per folder. `just docs-check` runs every check below; run it before committing docs.

## Trigger map

| Change in the repository | Docs work |
|---|---|
| New model family | `models/<family>.mdx` from the family template, `family` enum in `website/source.config.ts` and `website/scripts/lint-mdx.ts`, roadmap row from planned to verified, `just docs-models` |
| New model in an existing family | `just docs-models` only (the catalog regenerates); mention family-specific quirks on the family page if any |
| New concept (a pooling kind, a backend, a loader behaviour) | `concepts/<name>.mdx` plus the `concepts/meta.json` entry |
| New guide or CLI subcommand | `<name>.mdx` under Guides, or a section in `cli.mdx` |
| Public API change | the table in `api.mdx`, and every example under `candding/examples/` that uses it |
| Backend verification (parity passed on a new backend) | set `Support::Verified` in the registry entry, `just docs-models` |
| A golden run flips a status (dtype or backend) | `just docs-models`; the family page prose must not claim the status itself, the table does |

## Frontmatter

```yaml
---
title: <human-readable name>
description: <20 to 160 characters; the sitemap, llms.txt and search use it>
category: concept | guide | family | reference | comparison | roadmap
status: stable | experimental | planned
since: 0.1.0
family: bert            # family pages only
phase: 0                # family pages only
references:             # optional, rendered with <PaperRef />
  - author: Devlin
    year: 2018
    title: BERT
    arxiv: 1810.04805
---
```

`category` and `status` are required by the lint. A family page must carry `family` and `phase`.

## Page templates

Family page (`models/<family>.mdx`): What it is → How candding implements it → Pooling and templates → Supported models (`<ModelTable family="<family>" />`) → Pitfalls. The pitfalls list is the place for anything that produced plausible but wrong vectors during porting; references render automatically after the page body from frontmatter `references`, one `<PaperRef />` per entry, so do not add `<PaperRef />` elements to the page itself.

Concept page: one paragraph on what the concept is, then sections that each end in a table or a code block that shows the fact, and links to the pages that depend on it.

Guide page: a goal sentence, numbered or sectioned steps, each with the command or code, and a "Verify" section that tells the reader what output to expect.

Comparison page: a table with the alternatives as rows and Runtime, Language, Backends, Validation, Model surface, Serving as columns; every cell states a fact, never an adjective.

## Sidebar

`meta.json` lists pages in reading order; `---Section---` entries render separators. A flat page becomes a folder when it needs a second page: create `<section>/index.mdx`, move the content, add `<section>/meta.json`, delete the flat file. The audit fails on any page missing from its `meta.json` and on any `meta.json` entry without a page.

## Generated data

`website/public/models.json` is written by `just docs-models` from `candding list-models --json`. Never edit it by hand; the audit rejects drift. The README carries no generated table: the generator writes one only between `<!-- models:start -->` and `<!-- models:end -->`, and the README has neither marker. The catalog page and the family tables read `models.json`; the landing demo reads `website/public/demo.json`, which `just docs-demo` writes by embedding the demo texts with the CLI; regenerate it when the texts or the model change.

## Examples

Code that a reader is meant to copy lives in `candding/examples/<name>.rs` and is inlined with `<RustExample path="candding/examples/<name>.rs" />`. `cargo build --examples -p candding` runs in the docs workflow, so an example that no longer compiles fails CI. Inline fenced Rust is for fragments (a signature, a struct literal), never for a complete program.

## Prose

- English; one paragraph per line; no hard wraps.
- No version numbers in prose (they rot); `since` in frontmatter carries them.
- Numbers go in tables or code blocks, not sentences.
- No claim without a page or a test that backs it; no "fast", "easy", "simple" without a measurement or a code sample.
- No "TODO", "TBD" or "coming soon"; unfinished pages do not ship.

## What the audit enforces

`bun run audit` (part of `just docs-check`): frontmatter schema, required category and status, description length, a `since` no later than the workspace version, no hard-wrapped paragraph (two prose lines in a row outside code, tables, lists and JSX), `meta.json` coverage both ways, `RustExample` paths exist, `models.json` current, a family page per registry family with a matching `family` field, a roadmap row per registry phase, no banned words. `bun run links`, which `just docs-check` and the docs workflow run after the build, serves the build and fails on any internal href or `#anchor` that does not resolve; the build itself checks no links.
