---
name: commit-workflow
description: Use before every commit in candding — the message format, what must pass first, what never goes into a commit, and how the README model table travels with model commits.
---

# Commit workflow

## Before committing

```bash
cargo +nightly fmt --all
cargo clippy --all-targets --features model-tests -- -D warnings
cargo test --workspace
```

Model commits also run the golden tests for the touched models with `--features model-tests`.

Commits that touch `candding/src/registry/` also run `just docs-models` and include the regenerated README table and `website/public/models.json`; commits that touch `website/` run `just docs-check`.

## Message format

- `<type>: <imperative subject>` with type in `feat`, `fix`, `test`, `docs`, `chore`, `refactor`. No scope, no trailing period, under 60 characters.
- One logical change per commit. Fixtures ship with the code that needs them.
- No `Co-Authored-By`, no `Claude-Session`, no other trailers.
- Body only when the subject cannot explain a non-obvious decision.

## Never commit

- Anything under `docs/` (git-ignored), `.env`, tokens, `scripts/.venv/`, `*.snap.new`, model weights.
- A README model table or `website/public/models.json` that was edited by hand or is stale (`just docs-models` regenerates both).
