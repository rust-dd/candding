set shell := ["bash", "-cu"]

# A golden module holds its model for the whole test process, so these lists run one module per process.
SPARSE_MODULES := "gte_multilingual:: gte_multilingual_f16:: gte_multilingual_bf16:: bge_m3:: bge_m3_f16:: bge_m3_bf16:: splade:: splade_f16:: splade_bf16:: splade_code:: splade_code_f16:: splade_code_bf16:: splade_code_batch_tolerance:: minicoil:: minicoil_f16:: minicoil_bf16:: bm42:: bm42_f16:: bm42_bf16:: support::"

# `jinaai/jina-colbert-v2`'s non-commercial licence keeps it out of CI, not out of this list.
MULTI_VECTOR_MODULES := "bge_m3:: bge_m3_f16:: bge_m3_bf16:: colbertv2:: colbertv2_f16:: colbertv2_bf16:: answerai_colbert_small:: answerai_colbert_small_f16:: answerai_colbert_small_bf16:: jina_colbert_v2:: jina_colbert_v2_f16:: jina_colbert_v2_bf16:: support::"

# The 4B's BF16 default runs from `RERANK_METAL_MODULES`, and the 16 GB loads from `test-rerank-large`.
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

# The goldens on the CPU; `golden_gte_new` runs single-threaded to bound the memory its long fixtures take.
test-models:
    #!/usr/bin/env bash
    set -euo pipefail
    cargo test -p candding --features model-tests --test dispatch --test fit_check --test golden_bert --test golden_qwen3 --test golden_gemma3 --test golden_xlm_roberta --test golden_mpnet --test golden_jina_bert --test golden_nomic_bert --test golden_modernbert
    cargo test -p candding --features model-tests --test golden_clip --test golden_colpali -- --test-threads=1
    cargo test -p candding --features model-tests --test golden_t5 --test golden_jina_v3 --test golden_qwen3_gguf -- --test-threads=1
    cargo test -p candding --features model-tests --test golden_gte_new -- --test-threads=1
    # A drifted module name passes on "0 passed; 0 failed; 0 ignored", which the grep turns into a failure.
    # `set +e` keeps a failing run's output printed before the recipe exits.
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

# The goldens on Metal, in parallel, since `TextEmbedding::embed_chunk` serializes Metal forwards behind one lock.
test-metal:
    #!/usr/bin/env bash
    set -euo pipefail
    CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests --test dispatch --test fit_check --test golden_bert --test golden_qwen3 --test golden_gemma3 --test golden_xlm_roberta --test golden_mpnet --test golden_jina_bert --test golden_nomic_bert --test golden_modernbert --test parity
    CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests --test golden_clip -- --test-threads=1
    CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests --test golden_t5 --test golden_jina_v3 --test golden_qwen3_gguf -- --test-threads=1
    CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests --test golden_gte_new -- --test-threads=1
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
    # The `metal`-only unit tests build their own device, so they run serialized.
    cargo test -p candding --features metal --lib -- --test-threads=1

# ColPali's F32 weights need 11.70 GB before the page activations.
test-colpali-metal:
    CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests --test golden_colpali -- --test-threads=1 --nocapture

# The Qwen3 4B and 8B goldens on the accelerator, one module per process; the 8B does not fit in F32.
test-qwen3-large:
    #!/usr/bin/env bash
    set -euo pipefail
    for module in qwen3_4b:: qwen3_4b_f32 qwen3_4b_f16 qwen3_4b_bf16; do
      CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests --test golden_qwen3_4b "$module" -- --test-threads=1
    done
    for module in qwen3_8b_bf16 qwen3_8b_f16; do
      CANDDING_TEST_DEVICE=auto cargo test -p candding --features metal,model-tests --test golden_qwen3_8b "$module" -- --test-threads=1
    done

# The rerank loads `test-models` and `test-metal` leave out, one module per process, each needing 18 to 24 GiB free.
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

# Fails on any Rust file of 300 lines or more; rustfmt's trailing newline keeps `wc -l` exact.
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
    done < <(find candding candding-cli candding-py -name '*.rs' -not -path '*/target/*' -print0)
    exit "$over"

fetch target:
    cargo run -q -p candding-cli -- fetch {{target}}

fetch-phase phase:
    cargo run -q -p candding-cli -- fetch phase:{{phase}}

golden model dtype="float32" device="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{model}}" in
      jinaai/jina-clip-v1) script=jina_clip_reference.py ;;
      jinaai/jina-embeddings-v3) script=jina_v3_reference.py ;;
      Qwen/Qwen3-Embedding-0.6B-GGUF) script=qwen_gguf_reference.py ;;
      vidore/colpali-v1.3|vidore/colpali-v1.3-merged) script=colpali_reference.py ;;
      *) script= ;;
    esac
    if [[ -n "$script" ]]; then
      if [[ "{{dtype}}" != float32 || "{{device}}" != cpu ]]; then
        echo "{{model}} uses a CPU float32 reference" >&2
        exit 1
      fi
      exec uv run --script "scripts/$script"
    fi
    desc="$(mktemp -t candding-desc.XXXXXX)"
    trap 'rm -f "$desc"' EXIT
    cargo run -q -p candding-cli -- describe "{{model}}" --json > "$desc"
    uv run --project scripts scripts/gen_reference.py --descriptor "$desc" --dtype {{dtype}} --device {{device}}

# References from `scripts/remote-code`; `architecture` catches the silent fallback to a stock model.
golden-remote model architecture code_revision:
    #!/usr/bin/env bash
    set -euo pipefail
    desc="$(mktemp -t candding-desc.XXXXXX)"
    trap 'rm -f "$desc"' EXIT
    cargo run -q -p candding-cli -- describe "{{model}}" --json > "$desc"
    uv run --project scripts/remote-code scripts/gen_reference.py --descriptor "$desc" --trust-remote-code --architecture {{architecture}} --code-revision {{code_revision}}

# One rerank fixture from `scripts/rerank/<org>__<name>.json`; extra arguments go to the generator.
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

# Checks a descriptor's `reference_route` against the plain load, bitwise, before that route's fixture is trusted.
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

# The Qwen3 reranker's prompt fixtures, from Qwen/Qwen3-Reranker-0.6B's cached snapshot.
prompt-fixture:
    uv run --project scripts scripts/prompt_fixture.py

# `windowed_pairs.json` from jina-reranker-v2-base-multilingual's own preprocessing, imported without the weights.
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

# Every docs check, plus `concept_snippets`, which the concept pages' Rust blocks must match.
docs-check:
    cargo test -p candding --test concept_snippets
    cd website && bun run models:check && bun run lint:mdx && bun run audit && bun run typecheck && bun run build && bun run links
