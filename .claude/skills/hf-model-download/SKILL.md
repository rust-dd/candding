---
name: hf-model-download
description: Use when a model must be fetched, located or inspected locally — how candding uses the `hf` CLI and the Hugging Face cache layout, which files to include, revisions, gated repos and tokens.
---

# Hugging Face model download

## Commands

```bash
hf download <org>/<name> --include "*.json" --include "*.safetensors" --include "1_Pooling/*" --include "*_Dense/*"
hf download BAAI/bge-m3 --include "*.json" --include "*.safetensors" --include "1_Pooling/*" --include "*_Dense/*" --include "pytorch_model.bin" --include "sparse_linear.pt"
hf download <org>/<name> --revision <sha-or-branch> ...
hf download <org>/<name> --dry-run          # list files and sizes without downloading
just fetch <org>/<name>                     # the same with candding's include patterns
just fetch-phase 0                          # every registry model in a phase
```

Never download `onnx/`, `*.bin`, `*.h5`, `*.msgpack`, `openvino/` or GGUF files for a safetensors model; the include patterns above keep the cache small. The one exception is a repository that publishes no safetensors: the registry entry's weight format adds the root pytorch_model.bin for that model, and because huggingface_hub matches a pattern against the whole relative path, it takes only the root file and leaves onnx/ and openvino/ behind. The pickle list also reaches `sparse_linear.pt`, the file `BAAI/bge-m3`'s sparse head lives in; no other catalog repository ships a file by that name. The last exception is a checkpoint whose weights are published only as an ONNX export: under the weight-container rule in `CLAUDE.md`, its entry fetches that one `.onnx` file, read for its initializers through the optional `candle-onnx` feature and never executed. An ONNX export of a checkpoint that also publishes safetensors is never fetched.

## Cache layout

- Root: `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else `~/.cache/huggingface/hub`.
- Repo directory: `models--<org>--<name>` (slashes become `--`).
- `refs/<revision>` holds the commit hash; `snapshots/<hash>/` holds the files as symlinks into `blobs/`.
- `hf download --quiet` prints the snapshot directory; candding parses that path when it shells out.

## Gated models and tokens

- google/embeddinggemma-300m is in the catalog and gated: accept the license on huggingface.co and run `hf auth login` (or set `HF_TOKEN`); CI never downloads it.
- A 401/403 from the CLI surfaces as `CanddingError::GatedModel`; the fix is authentication, not a retry.
- Never commit tokens; `.env` is git-ignored.

## Inside the library

- `hub::resolve` looks in the cache first and only shells out when the snapshot is missing and the `hf-cli` feature is on (default).
- A local directory path is accepted anywhere a model id is; it must contain `config.json`, `tokenizer.json` and safetensors weights.
