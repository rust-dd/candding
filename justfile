set shell := ["bash", "-cu"]

# Each golden module caches its model in a `OnceLock` that lives as long as the test process, so the module lists
# below run one module per process to bound peak memory to one model's weights.
SPARSE_MODULES := "bge_m3:: bge_m3_f16:: bge_m3_bf16:: splade:: splade_f16:: splade_bf16:: splade_code:: splade_code_f16:: splade_code_bf16:: splade_code_batch_tolerance:: minicoil:: minicoil_f16:: minicoil_bf16:: bm42:: bm42_f16:: bm42_bf16:: support::"

# One module per process, as for `SPARSE_MODULES`; `jinaai/jina-colbert-v2`'s non-commercial licence keeps it out of
# CI but not out of this list.
MULTI_VECTOR_MODULES := "bge_m3:: bge_m3_f16:: bge_m3_bf16:: colbertv2:: colbertv2_f16:: colbertv2_bf16:: answerai_colbert_small:: answerai_colbert_small_f16:: answerai_colbert_small_bf16:: jina_colbert_v2:: jina_colbert_v2_f16:: jina_colbert_v2_bf16:: support::"

# One module per process, as for `SPARSE_MODULES`. The 4B's BF16 default runs on Metal from `RERANK_METAL_MODULES`,
# and the 16 GB loads (the 4B at F32, the 8B, the 4B default on the processor) run in `test-rerank-large`.
RERANK_MODULES := "ms_marco:: ms_marco_f16:: ms_marco_bf16:: jina_reranker_v1_tiny:: jina_reranker_v1_tiny_f16:: jina_reranker_v1_tiny_bf16:: bge_reranker_base:: bge_reranker_base_f16:: bge_reranker_base_bf16:: bge_reranker_v2_m3:: bge_reranker_v2_m3_f16:: bge_reranker_v2_m3_bf16:: jina_reranker_v2:: jina_reranker_v2_f16:: jina_reranker_v2_bf16:: qwen3_reranker_0_6b:: qwen3_reranker_0_6b_f16:: qwen3_reranker_0_6b_bf16:: qwen3_reranker_4b_f16:: qwen3_reranker_4b_bf16:: support::"
RERANK_METAL_MODULES := "qwen3_reranker_4b::"

default:
    @just --list

fmt:
    cargo +nightly fmt --all

clippy:
    cargo clippy --all-targets --features model-tests -- -D warnings

test:
    cargo test --workspace

# `golden_gte_new` runs at `--test-threads=1`: its long fixtures hold every dtype module's activations at once under
# default parallelism. The module-per-process loops are explained at `SPARSE_MODULES`.
test-models:
    #!/usr/bin/env bash
    set -euo pipefail
    cargo test -p candding --features model-tests --test dispatch --test golden_bert --test golden_qwen3 --test golden_gemma3 --test golden_xlm_roberta --test golden_mpnet --test golden_jina_bert --test golden_nomic_bert --test golden_modernbert
    cargo test -p candding --features model-tests --test golden_gte_new -- --test-threads=1
    # A module name that no longer matches anything in golden_sparse.rs (renamed, removed, or a typo added here)
    # makes a bare `cargo test .. "$module"` exit 0 on "0 passed; 0 failed; 0 ignored; 0 measured; N filtered out",
    # a green run that tested nothing. The check matches that summary alone: its first `0` must not follow a digit,
    # since `10 passed; 0 failed` ends in the same text, and `0 ignored` must follow it, since a module whose tests
    # are all ignored in this build did match them. `set +e`/`set -e` around the capture is deliberate: a plain
    # `output=$(cmd)` under `set -e` exits on a real test failure before the line below ever prints `$output`,
    # hiding exactly the failure output a developer needs to see; capturing the status by hand keeps both the
    # output and the fail-fast behavior.
    for module in {{SPARSE_MODULES}}; do
      set +e
      output="$(cargo test -p candding --features model-tests --test golden_sparse "$module" -- --test-threads=1 2>&1)"
      status=$?
      set -e
      echo "$output"
      if [ "$status" -ne 0 ]; then
        exit "$status"
      fi
      if grep -Eq '(^|[^0-9])0 passed; 0 failed; 0 ignored' <<<"$output"; then
        echo "error: sparse module filter '$module' matched zero tests — SPARSE_MODULES has drifted from golden_sparse.rs" >&2
        exit 1
      fi
    done
    # golden_multi_vector follows the same one-module-per-process shape; see MULTI_VECTOR_MODULES' own comment.
    for module in {{MULTI_VECTOR_MODULES}}; do
      set +e
      output="$(cargo test -p candding --features model-tests --test golden_multi_vector "$module" -- --test-threads=1 2>&1)"
      status=$?
      set -e
      echo "$output"
      if [ "$status" -ne 0 ]; then
        exit "$status"
      fi
      if grep -Eq '(^|[^0-9])0 passed; 0 failed; 0 ignored' <<<"$output"; then
        echo "error: multi-vector module filter '$module' matched zero tests — MULTI_VECTOR_MODULES has drifted from golden_multi_vector.rs" >&2
        exit 1
      fi
    done
    # golden_rerank follows the same one-module-per-process shape; see RERANK_MODULES' own comment.
    for module in {{RERANK_MODULES}}; do
      set +e
      output="$(cargo test -p candding --features model-tests --test golden_rerank "$module" -- --test-threads=1 2>&1)"
      status=$?
      set -e
      echo "$output"
      if [ "$status" -ne 0 ]; then
        exit "$status"
      fi
      if grep -Eq '(^|[^0-9])0 passed; 0 failed; 0 ignored' <<<"$output"; then
        echo "error: rerank module filter '$module' matched zero tests — RERANK_MODULES has drifted from golden_rerank.rs" >&2
        exit 1
      fi
    done

# Runs in parallel because `TextEmbedding::embed_chunk` serializes every Metal forward in the process behind one lock;
# `--lib` adds the crate's `metal`-only unit tests, serialized because they build their own Metal device.
test-metal:
    #!/usr/bin/env bash
    set -euo pipefail
    CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests --test dispatch --test golden_bert --test golden_qwen3 --test golden_gemma3 --test golden_xlm_roberta --test golden_mpnet --test golden_jina_bert --test golden_nomic_bert --test golden_modernbert --test parity
    CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests --test golden_gte_new -- --test-threads=1
    # See test-models' own comment on this same loop shape: a drifted module name must fail the recipe rather
    # than silently pass on "0 passed; 0 failed; 0 ignored", and `set +e`/`set -e` around the capture keeps a
    # real failure's own output visible instead of exiting silently on the assignment before it is ever printed.
    for module in {{SPARSE_MODULES}}; do
      set +e
      output="$(CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests --test golden_sparse "$module" -- --test-threads=1 2>&1)"
      status=$?
      set -e
      echo "$output"
      if [ "$status" -ne 0 ]; then
        exit "$status"
      fi
      if grep -Eq '(^|[^0-9])0 passed; 0 failed; 0 ignored' <<<"$output"; then
        echo "error: sparse module filter '$module' matched zero tests — SPARSE_MODULES has drifted from golden_sparse.rs" >&2
        exit 1
      fi
    done
    for module in {{MULTI_VECTOR_MODULES}}; do
      set +e
      output="$(CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests --test golden_multi_vector "$module" -- --test-threads=1 2>&1)"
      status=$?
      set -e
      echo "$output"
      if [ "$status" -ne 0 ]; then
        exit "$status"
      fi
      if grep -Eq '(^|[^0-9])0 passed; 0 failed; 0 ignored' <<<"$output"; then
        echo "error: multi-vector module filter '$module' matched zero tests — MULTI_VECTOR_MODULES has drifted from golden_multi_vector.rs" >&2
        exit 1
      fi
    done
    for module in {{RERANK_MODULES}} {{RERANK_METAL_MODULES}}; do
      set +e
      output="$(CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests --test golden_rerank "$module" -- --test-threads=1 2>&1)"
      status=$?
      set -e
      echo "$output"
      if [ "$status" -ne 0 ]; then
        exit "$status"
      fi
      if grep -Eq '(^|[^0-9])0 passed; 0 failed; 0 ignored' <<<"$output"; then
        echo "error: rerank module filter '$module' matched zero tests — RERANK_MODULES or RERANK_METAL_MODULES has drifted from golden_rerank.rs" >&2
        exit 1
      fi
    done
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

# The rerank loads `test-models` and `test-metal` leave out, one module per process, each needing 18 to 24 GiB
# available: on Metal the 4B at F32 and the 8B's three modules, then the 4B's BF16 default on the processor as F32.
test-rerank-large:
    #!/usr/bin/env bash
    set -euo pipefail
    for module in qwen3_reranker_4b_f32:: qwen3_reranker_8b:: qwen3_reranker_8b_f16:: qwen3_reranker_8b_bf16::; do
      set +e
      output="$(CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests --test golden_rerank "$module" -- --test-threads=1 2>&1)"
      status=$?
      set -e
      echo "$output"
      if [ "$status" -ne 0 ]; then
        exit "$status"
      fi
      if grep -Eq '(^|[^0-9])0 passed; 0 failed; 0 ignored' <<<"$output"; then
        echo "error: rerank module filter '$module' matched zero tests — test-rerank-large has drifted from golden_rerank.rs" >&2
        exit 1
      fi
    done
    for module in qwen3_reranker_4b::; do
      set +e
      output="$(CANDDING_TEST_DEVICE=cpu cargo test -p candding --features model-tests --test golden_rerank "$module" -- --test-threads=1 2>&1)"
      status=$?
      set -e
      echo "$output"
      if [ "$status" -ne 0 ]; then
        exit "$status"
      fi
      if grep -Eq '(^|[^0-9])0 passed; 0 failed; 0 ignored' <<<"$output"; then
        echo "error: rerank module filter '$module' matched zero tests — test-rerank-large has drifted from golden_rerank.rs" >&2
        exit 1
      fi
    done

parity:
    cargo test -p candding --features metal,model-tests --test parity

ci:
    cargo +nightly fmt --all --check
    cargo clippy --all-targets --features model-tests -- -D warnings
    just line-lengths
    cargo test --workspace

# The house rule keeps every Rust file under 300 lines, tests included; `wc -l` counts reliably because rustfmt
# guarantees the trailing newline.
line-lengths:
    #!/usr/bin/env bash
    set -euo pipefail
    over=0
    while IFS= read -r -d '' file; do
      count="$(wc -l < "$file" | tr -d ' ')"
      if [ "$count" -ge 300 ]; then
        echo "error: $file: $count lines, at or over the 300-line cap (the house rule is under 300)" >&2
        over=1
      fi
    done < <(find candding candding-cli -name '*.rs' -not -path '*/target/*' -print0)
    exit "$over"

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

# Regenerates one rerank fixture from its committed descriptor, `scripts/rerank/<org>__<name>.json`, which names
# the head, the architecture class the load must produce, the pinned revision and the uv project the reference runs
# in: `scripts` for three of the four, `scripts/remote-code` for jinaai/jina-reranker-v1-tiny-en, whose modelling
# code needs transformers 4, `--trust-remote-code` and a pinned `--code-revision`. Any further arguments go to the
# generator as they are, `--rerank-cache <dir>` among them, which lets a run the memory watchdog stopped resume.
golden-rerank model *extra:
    #!/usr/bin/env bash
    set -euo pipefail
    desc="scripts/rerank/$(printf '%s' '{{model}}' | sed 's|/|__|').json"
    if [ ! -f "$desc" ]; then
      echo "error: no rerank descriptor $desc" >&2
      exit 1
    fi
    field() { python3 -c 'import functools, json, sys; print(functools.reduce(lambda value, key: value.get(key, "") if isinstance(value, dict) else "", sys.argv[2].split("."), json.load(open(sys.argv[1]))))' "$desc" "$1"; }
    args=(--descriptor "$desc" --rerank --head "$(field head.kind)" --architecture "$(field architecture)" --revision "$(field revision)")
    if [ "$(field trust_remote_code)" = "True" ]; then
      args+=(--trust-remote-code --code-revision "$(field code_revision)")
    fi
    uv run --project "$(field environment)" scripts/gen_reference.py "${args[@]}" {{extra}}

# Checks the `reference_route` a rerank descriptor names against the plain load, bitwise, before that route's
# fixture is trusted: `scripts/gen_reference.py --route-check` scores the checkpoint `reference_route.check.model`
# names, whose plain load fits the machine, through both, for the float32 matrix and every half-precision
# configuration the descriptor measures, under the check's own budgets, and fails on any score that differs.
golden-rerank-route-check model:
    #!/usr/bin/env bash
    set -euo pipefail
    path() { printf 'scripts/rerank/%s.json' "$(printf '%s' "$1" | sed 's|/|__|')"; }
    field() { python3 -c 'import functools, json, sys; print(functools.reduce(lambda value, key: value.get(key, "") if isinstance(value, dict) else "", sys.argv[2].split("."), json.load(open(sys.argv[1]))))' "$1" "$2"; }
    routed="$(path '{{model}}')"
    if [ ! -f "$routed" ]; then
      echo "error: no rerank descriptor $routed" >&2
      exit 1
    fi
    desc="$(path "$(field "$routed" reference_route.check.model)")"
    if [ ! -f "$desc" ]; then
      echo "error: $routed names no reference_route.check.model with a descriptor" >&2
      exit 1
    fi
    uv run --project "$(field "$desc" environment)" scripts/gen_reference.py --descriptor "$desc" --rerank --head "$(field "$desc" head.kind)" --architecture "$(field "$desc" architecture)" --revision "$(field "$desc" revision)" --route-check "$routed"

inputs:
    uv run --project scripts scripts/write_inputs.py

sts-fixture:
    uv run --project scripts scripts/sts_fixture.py

rope-fixture:
    uv run --project scripts scripts/rope_fixture.py

pair-fixture:
    uv run --project scripts scripts/pair_fixture.py

# Writes `tiny_tokenizer_qwen3_reranker.json` and `prompt_truncation.json` from Qwen/Qwen3-Reranker-0.6B's cached
# snapshot; the script's own doc says what each holds and what it checks before writing.
prompt-fixture:
    uv run --project scripts scripts/prompt_fixture.py

# Writes `windowed_pairs.json` from jinaai/jina-reranker-v2-base-multilingual's own `reranker_tokenize_preproc`,
# imported from the checkpoint's remote code at its pinned commit without the weights, in `scripts/remote-code`, the
# one project whose transformers imports that code.
window-fixture:
    uv run --project scripts/remote-code scripts/window_fixture.py

pickle-fixture:
    uv run --project scripts scripts/pickle_fixture.py

hub-patterns-fixture:
    #!/usr/bin/env bash
    set -euo pipefail
    catalog="$(mktemp -t candding-catalog.XXXXXX)"
    trap 'rm -f "$catalog"' EXIT
    cargo run -q -p candding-cli -- list-models --json > "$catalog"
    uv run --project scripts scripts/hub_patterns_fixture.py --catalog "$catalog"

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

# The concept pages' Rust blocks must match `concept_snippets`, so a docs-only change cannot break that test unseen.
docs-check:
    cargo test -p candding --test concept_snippets
    cd website && bun run models:check && bun run lint:mdx && bun run audit && bun run typecheck && bun run build && bun run links
