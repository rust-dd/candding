set shell := ["bash", "-cu"]

default:
    @just --list

fmt:
    cargo +nightly fmt --all

clippy:
    cargo clippy --all-targets --features model-tests -- -D warnings

test:
    cargo test --workspace

test-models:
    cargo test -p candding --features model-tests --test dispatch --test golden_bert --test golden_qwen3 --test golden_gemma3 --test golden_xlm_roberta --test golden_mpnet --test golden_jina_bert --test golden_nomic_bert

# One test thread on Metal: a golden module's tests share one loaded model and its candle Metal device, whose allocator reuses a buffer as soon as its CPU reference count drops to one, so concurrent forwards on that device can read a buffer another forward has already reclaimed. Measured on the jina suite: 141/141 serially; in parallel, 8 failures out of two runs at a26600e before the bug-fix series and 9 then 11 after it, different members each time, so the race predates the series and the earlier green parallel runs were luck.
test-metal:
    CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests --test dispatch --test golden_bert --test golden_qwen3 --test golden_gemma3 --test golden_xlm_roberta --test golden_mpnet --test golden_jina_bert --test golden_nomic_bert --test parity -- --test-threads=1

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
