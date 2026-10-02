set shell := ["bash", "-cu"]

# Every `golden_sparse!`/`golden_sparse_dtype!` module caches its own loaded model in a `OnceLock` that lives
# for the whole test **process**, not for its own module's tests, so residency grows monotonically through the
# file rather than releasing between models: by the time `naver/splade-code-06B` (1.19 GB) loads, `BAAI/bge-m3`'s
# three dtype copies (F32 2.27 GB, F16, BF16), `prithivida/Splade_PP_en_v1`'s and `Qdrant/minicoil-v1`'s are all
# still resident in the same process, none of them freed, and `--test-threads=1` does nothing about this because
# the hazard is residency across the whole run, not concurrency within it. Measured directly on this machine: one
# process for the whole file was killed by the memory guard twice in a row, both times at the same point —
# `splade_code`'s own module boundary, where cumulative residency first crosses whatever is actually free. One
# module per process, the same shape `test-qwen3-large` already uses for the two large Qwen3 models and for the
# same reason, bounds peak residency to one module's own weights regardless of how many models this file carries.
# This is a symptom fix, not a cause fix — the cache living for the process is by design, and closing that touches
# every golden macro this file and every dense one share — so the next model landed in this file inherits the
# same monotonic growth and may need another name added below rather than a bigger single process.
SPARSE_MODULES := "bge_m3:: bge_m3_f16:: bge_m3_bf16:: splade:: splade_f16:: splade_bf16:: splade_code:: splade_code_f16:: splade_code_bf16:: splade_code_batch_tolerance:: minicoil:: minicoil_f16:: minicoil_bf16:: bm42:: bm42_f16:: bm42_bf16:: support::"

# `golden_multi_vector` follows the identical one-module-per-process shape `SPARSE_MODULES` already established,
# from the start rather than discovering the same memory hazard a second time: each `golden_multi_vector!`/
# `golden_multi_vector_dtype!` module caches its own loaded model in a process-lifetime `OnceLock`, so a single
# process for the whole file would grow residency monotonically across `bge_m3`'s own three dtype copies the same
# way `golden_sparse`'s did before that file was split. `colbert-ir/colbertv2.0` and `answerdotai/
# answerai-colbert-small-v1` (Phase 4a Part 3) land here in the same per-module shape. `jinaai/jina-colbert-v2`
# (Phase 4b Part 2) lands the same way: its licence is non-commercial, which keeps it out of
# `.github/workflows/ci.yml`/`metal.yml` (never edited for this entry) but not out of this recipe, the same
# `justfile`-reaches-it-locally shape `registry::sparse::NAVER_SPLADE_CODE_06B`'s own doc already states.
MULTI_VECTOR_MODULES := "bge_m3:: bge_m3_f16:: bge_m3_bf16:: colbertv2:: colbertv2_f16:: colbertv2_bf16:: answerai_colbert_small:: answerai_colbert_small_f16:: answerai_colbert_small_bf16:: jina_colbert_v2:: jina_colbert_v2_f16:: jina_colbert_v2_bf16:: support::"

# `golden_rerank` follows the identical one-module-per-process shape `SPARSE_MODULES`/`MULTI_VECTOR_MODULES`
# already establish, from the start rather than waiting to discover the same memory hazard a third time:
# `cross-encoder/ms-marco-MiniLM-L6-v2` and `jinaai/jina-reranker-v1-tiny-en` (Phase 5a Part 2) are both small
# enough that a combined process measured clean in this session (33/33 in 55.76s CPU, 5.19s Metal — see
# `.superpowers/sdd/phase-5a-part-2-report.md`), but `BAAI/bge-reranker-base` and `BAAI/bge-reranker-v2-m3`
# (Phase 5a Part 3, ~1.13 GB and ~2.27 GB) are exactly the scale that made `SPARSE_MODULES` necessary, so this
# list started in the shape that scales rather than one that would need rewriting the day a bigger entry landed
# — `bge-reranker-v2-m3`'s own CPU F32 module alone took 515.96s on this machine, and
# `Qwen/Qwen3-Reranker-0.6B`'s (Phase 5b Part 2) took 3168s at a peak resident size of 6.93 GiB while other jobs
# loaded the machine heavily, the longest single rerank module run to date: its `long`/`long` prompt is 1949
# tokens, and the processor's attention materializes every score of a batch padded to it.
# `jinaai/jina-reranker-v2-base-multilingual` (Phase 5c, 0.56 GB) ran its CPU F32 module in 303 to 355 seconds at a
# peak of 3.4 GB: its `long` document is cut into windows of up to 1024 tokens. Its licence is non-commercial, which
# keeps it out of `.github/workflows/ci.yml`/`metal.yml` but not out of this recipe, as for `jinaai/jina-colbert-v2`.
# `Qwen/Qwen3-Reranker-4B`'s F16 and BF16 modules fit and stay in this list: F16 is a refusal on both devices, and
# BF16 a refusal on the processor and an 8.04 GB load on Metal, which passed there in Phase 5b Part 3 at a peak of
# 9.70 GB resident, once a first attempt stopped for swap growth. Its default-dtype module, `qwen3_reranker_4b::`,
# makes the same BF16 load on Metal, so `test-metal` runs it from `RERANK_METAL_MODULES`; `test-models` leaves it out,
# because on the processor the BF16 default turns into the 4B's 16.1 GB of F32 weights. Both loads of those weights,
# `qwen3_reranker_4b_f32::` on Metal and `qwen3_reranker_4b::` on the processor, run in `test-rerank-large`: neither
# has fitted the reference machine.
# `Qwen/Qwen3-Reranker-8B`'s three modules, `qwen3_reranker_8b::`, `_f16::` and `_bf16::`, run in
# `test-rerank-large` too, on Metal: each loads its 16.4 GB of half-precision weights there, and only `_bf16::`'s
# load has fitted the reference machine.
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

# golden_gte_new isolated at --test-threads=1: this family's `long` fixtures are 1246 and 1010 tokens, the
# longest in the catalog, and default parallelism holds every fixture's activations for every dtype module
# at once. The memory guard killed this suite at 29 of 49 tests on this machine at default parallelism
# during this family's first CPU run; serialized it ran clean at 49/49.
# golden_sparse is split one module per process below; see SPARSE_MODULES' own comment for why a single
# `--test-threads=1` process for the whole file is not enough on its own to avoid the memory guard.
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
# golden_sparse is split one module per process below (SPARSE_MODULES' own comment explains why); on Metal,
# `splade_f16` and `splade_bf16` refuse outright, `bge_m3_f16` and `bge_m3_bf16` both actually compute (bge-m3's
# own F16 accelerator-only since Phase 3b Part 2), `splade_code_f16`/`splade_code_bf16` both compute for real
# too but miss their own ceilings (Phase 3b Part 3, `Unsupported` on both devices), and `minicoil_f16`/
# `minicoil_bf16` both compute for real and clear theirs (Phase 3c Part 4, `Verified`, `f16` accelerator-only).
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

# The rerank runs `test-models` and `test-metal` leave out for memory, one module per process as `test-qwen3-large`
# runs the large embedding models, with the rerank loops' zero-test guard. On the accelerator,
# `Qwen/Qwen3-Reranker-4B` at F32, `qwen3_reranker_4b_f32::`, a 16.1 GB load that needs 19 GiB available, 12 of them
# free, and `Qwen/Qwen3-Reranker-8B` at its BF16 default, F16 and BF16, each a 16.4 GB load that needs 18.4 GiB
# available, 12 of them free; then on the processor, `qwen3_reranker_4b::`, where the 4B's BF16 default turns into the
# same 16.1 GB of F32 weights, a run of hours that needs 24 GiB available, 12 of them free
# (`.superpowers/sdd/phase-5b-part-3/run-16gb.sh` runs each under its start rule).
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

# The house rule ("Rust files stay under 300 lines") had no machine check until two files crossed it unnoticed
# in two consecutive rounds — `candding/src/embed/sparse.rs` at 324 lines (caught by review, fixed in
# 30a6947) and `candding/tests/support/sparse_macros.rs`'s own predecessor, `macros.rs`, at 366 lines with the
# sparse macro still inlined (caught only because splitting it out was already planned for an unrelated reason).
# `wc -l` rather than an editor's line count: every file this rule applies to is `cargo +nightly fmt`ted, which
# guarantees the trailing newline `wc -l` needs to count the last line at all. Scans every `*.rs` file under both
# crates, not only `src/`, since the rule applies to test files too — the two incidents above are one of each.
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

docs-check:
    cd website && bun run models:check && bun run lint:mdx && bun run audit && bun run typecheck && bun run build && bun run links
