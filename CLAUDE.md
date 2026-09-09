# candding

Pure candle embedding library. Read the design constraints below before changing anything.

- No `candle-transformers`, no ONNX, no `println!` in the library.
- Model code has no `#[cfg]`; backend branches live only in `layers::attention`.
- Rust files stay under 300 lines; split into submodules.
- `docs/` is git-ignored and holds local specs and plans.
- The README model table is updated in the same commit that lands a model.
