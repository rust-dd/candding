set shell := ["bash", "-cu"]

default:
    @just --list

fmt:
    cargo +nightly fmt --all

clippy:
    cargo clippy --all-targets --features model-tests -- -D warnings

test:
    cargo test --workspace

# golden_gte_new isolated at --test-threads=1: this family's `long` fixtures are 1246 and 1010 tokens, the
# longest in the catalog, and default parallelism holds every fixture's activations for every dtype module
# at once. The memory guard killed this suite at 29 of 49 tests on this machine at default parallelism
# during this family's first CPU run; serialized it ran clean at 49/49.
# golden_sparse isolated the same way: naver/splade-code-06B is now the heaviest model per token the catalog
# holds, since its head's own logits are vocabulary-wide (151936, 4.978x SPLADE_PP_en_v1's 30522) over a
# 596M-parameter, 28-layer backbone, and default parallelism would run its F32, F16 and BF16 modules, plus the
# two existing entries' own three each, on separate threads at once — several weight loads (438 MB, 2.27 GB,
# 1.19 GB) and several chunked `(batch, CHUNK, vocab)` logit buffers live simultaneously, the same shape of
# hazard this recipe already isolates gte_new for.
test-models:
    cargo test -p candding --features model-tests --test dispatch --test golden_bert --test golden_qwen3 --test golden_gemma3 --test golden_xlm_roberta --test golden_mpnet --test golden_jina_bert --test golden_nomic_bert --test golden_modernbert
    cargo test -p candding --features model-tests --test golden_gte_new -- --test-threads=1
    cargo test -p candding --features model-tests --test golden_sparse -- --test-threads=1

# Runs in parallel. `TextEmbedding::embed_chunk` serializes every Metal forward in the process behind one
# lock, closing the hazard candle's Metal allocator source describes (a buffer reused once its Arc count is
# 1, safe only when operation order is guaranteed) for every way a device can be shared, not only within one
# instance. No run in this harness ever caught that hazard failing for one instance alone, lock or no lock:
# `golden_jina_bert jina_embeddings_v2_base_de::` alone in parallel ran 11/11 three times with no lock at all
# and 11/11 three times with an earlier, per-instance version of this lock. What did fail, repeatedly, was the
# whole jina suite in parallel — corruption across several models at once (by construction each golden module
# builds its own device via its own `device::auto()` call, never a shared one), shaped as `single_matches_batch`,
# a reference comparison, `sts_smoke`, `deterministic` or `unit_norm_when_normalized`: 141/141 serially always;
# in parallel, one clean run and one with 8 failures at a commit before the 2026-09-12 bug-fix series, 9 then
# 11 failures at the commit after it; with the per-instance lock, 141/141 three times and 136/141 twice across
# two independent measurements (five failures each time). With this process-wide lock, the jina suite ran
# 141/141 in parallel three times, and this whole recipe ran fully green twice in a row — dispatch, golden_bert,
# golden_qwen3, golden_gemma3, golden_xlm_roberta, golden_mpnet, golden_jina_bert, golden_nomic_bert, parity,
# every one 0 failed both times — in 20:48.72 and 20:20.59, against the 21.7 minutes recorded serially for
# e07a0ff. `.github/workflows/metal.yml` dropped the flag too; `test-qwen3-large` keeps it, one module per
# process for memory.
# golden_gte_new isolated at --test-threads=1: this family's `long` fixtures are 1246 and 1010 tokens, the
# longest in the catalog, and default parallelism holds every fixture's activations for every dtype module
# at once. The memory guard killed this suite at 29 of 49 tests on this machine at default parallelism
# during this family's first CPU run; serialized it ran clean at 49/49 on both CPU and Metal.
# golden_sparse isolated the same way: naver/splade-code-06B is now the heaviest model per token the catalog
# holds (151936-wide logits over a 596M-parameter, 28-layer backbone, against SPLADE_PP_en_v1's 30522 over
# 110M and bge-m3's scatter-only head), and default parallelism would run its F32, F16 and BF16 modules, plus
# the two existing entries' own three each, on separate threads at once — several weight loads (438 MB,
# 2.27 GB, 1.19 GB) and several chunked `(batch, CHUNK, vocab)` logit buffers live simultaneously, the same
# shape of hazard this recipe already isolates gte_new for; on Metal, `splade_f16` and `splade_bf16` refuse
# outright, `bge_m3_f16` and `bge_m3_bf16` both actually compute (bge-m3's own F16 accelerator-only since
# Phase 3b Part 2), and `splade_code_f16`/`splade_code_bf16` both compute for real too but miss their own
# ceilings (Phase 3b Part 3, `Unsupported` on both devices).
# `--lib` runs the crate's own unit tests, including the two `#[cfg(feature = "metal")]` ones
# (`layers::mask::tests::every_mask_reaches_the_metal_kernel_as_a_broadcast_view` and
# `models::sparse::splade_tied::tests::empty::a_zero_length_row_among_real_rows_does_not_corrupt_the_real_row_on_metal`)
# that only exist in a build with the `metal` feature on. Every line above passes a `--test <name>` filter,
# which selects one integration-test binary each and never the library target, so neither test ever ran on
# Metal through any recipe before this line existed — the NaN-safety proof `registry::sparse::NAVER_SPLADE_CODE_06B`'s
# own comment cites was true but never executed. Isolated at `--test-threads=1` because both tests build their
# own `candle_core::Device::new_metal(0)` directly rather than through `device::auto()`, unlike every golden
# module above, so the parallel-Metal-device story this recipe's own lock exists for was never measured for
# them. `CANDDING_TEST_DEVICE` is not read here: it is `tests/support`'s own env var, and none of the library's
# unit tests consult it.
test-metal:
    CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests --test dispatch --test golden_bert --test golden_qwen3 --test golden_gemma3 --test golden_xlm_roberta --test golden_mpnet --test golden_jina_bert --test golden_nomic_bert --test golden_modernbert --test parity
    CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests --test golden_gte_new -- --test-threads=1
    CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests --test golden_sparse -- --test-threads=1
    cargo test -p candding --features metal --lib -- --test-threads=1

# This recipe runs the large models on the accelerator, one module per process. The 4B also passed a two-hour F32 run on CPU, which is why its cpu status is verified; the 8B does not fit in F32 at all.
test-qwen3-large:
    #!/usr/bin/env bash
    set -euo pipefail
    for module in qwen3_4b:: qwen3_4b_f32 qwen3_4b_f16 qwen3_4b_bf16; do
      CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests --test golden_qwen3_4b "$module" -- --test-threads=1
    done
    for module in qwen3_8b_bf16 qwen3_8b_f16; do
      CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests --test golden_qwen3_8b "$module" -- --test-threads=1
    done

parity:
    cargo test -p candding --features metal,model-tests --test parity

ci:
    cargo +nightly fmt --all --check
    cargo clippy --all-targets --features model-tests -- -D warnings
    cargo test --workspace

fetch target:
    cargo run -q -p candding-cli -- fetch {{target}}

fetch-phase phase:
    cargo run -q -p candding-cli -- fetch phase:{{phase}}

golden model dtype="float32" device="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    desc="$(mktemp -t candding-desc.XXXXXX)"
    trap 'rm -f "$desc"' EXIT
    cargo run -q -p candding-cli -- describe "{{model}}" --json > "$desc"
    uv run --project scripts scripts/gen_reference.py --descriptor "$desc" --dtype {{dtype}} --device {{device}}

# The six jina-embeddings-v2 repositories and the three NomicBERT repositories ship modelling code that predates
# transformers 5 or imports einops, so their references come from the second uv project rather than from
# scripts/.venv. The architecture is asserted after the load because a repository whose remote code cannot be
# imported falls back to a stock model without erroring.
golden-remote model architecture code_revision:
    #!/usr/bin/env bash
    set -euo pipefail
    desc="$(mktemp -t candding-desc.XXXXXX)"
    trap 'rm -f "$desc"' EXIT
    cargo run -q -p candding-cli -- describe "{{model}}" --json > "$desc"
    uv run --project scripts/remote-code scripts/gen_reference.py --descriptor "$desc" --trust-remote-code --architecture {{architecture}} --code-revision {{code_revision}}

inputs:
    uv run --project scripts scripts/write_inputs.py

sts-fixture:
    uv run --project scripts scripts/sts_fixture.py

rope-fixture:
    uv run --project scripts scripts/rope_fixture.py

pickle-fixture:
    uv run --project scripts scripts/pickle_fixture.py

docs-dev:
    cd website && bun run dev

docs-build:
    cd website && bun run build

docs-models:
    cd website && bun run models

docs-demo:
    cd website && bun run demo

docs-audit:
    cd website && bun run audit

docs-check:
    cd website && bun run models:check && bun run lint:mdx && bun run audit && bun run typecheck && bun run build
