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
    cargo test -p candding --features model-tests

test-metal:
    CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests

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

golden model:
    #!/usr/bin/env bash
    set -euo pipefail
    desc="$(mktemp -t candding-desc.XXXXXX)"
    trap 'rm -f "$desc"' EXIT
    cargo run -q -p candding-cli -- describe "{{model}}" --json > "$desc"
    uv run --project scripts scripts/gen_reference.py --descriptor "$desc"

inputs:
    uv run --project scripts scripts/write_inputs.py

sts-fixture:
    uv run --project scripts scripts/sts_fixture.py
