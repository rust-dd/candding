# candding

Pure candle embedding library for Rust. Read `docs/superpowers/specs/2026-09-08-candding-design.md` when it exists locally; the constraints below apply either way.

## Constraints

- No `candle-transformers`, no ONNX, no `println!` in the library (use `tracing`).
- Model code has no `#[cfg]`; backend branches live only in `layers::attention`.
- Rust files stay under 300 lines; `main.rs` holds only `main`.
- Default dtype F32 on every device; right padding for every model.
- `docs/` is git-ignored; specs and plans stay local. The README model table is the public status.

## Skills

- `porting-embedding-model` before adding any model or family.
- `golden-vector-testing` when generating or debugging references.
- `hf-model-download` for fetching and cache questions.
- `device-compat` for anything Metal, CUDA or dtype related.
- `commit-workflow` before every commit.

## Commands

- `just test`, `just test-models`, `just test-metal`, `just ci`
- `just fetch <id>`, `just golden <id>`
