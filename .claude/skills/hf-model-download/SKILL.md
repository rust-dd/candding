---
name: hf-model-download
description: Use when a model must be fetched, located or inspected locally — how candding downloads natively in Rust, the Hugging Face cache layout, which files to include, revisions, gated repos and tokens.
---

# Hugging Face model download

## Commands

```bash
just fetch <org>/<name>                     # candding fetch: the library's own download, in Rust
just fetch-phase 0                          # every registry model in a phase
cargo run -q -p candding-cli -- fetch <org>/<name> --revision <sha-or-branch>
just hub-patterns-fixture                   # regenerate the matcher oracle after an include list or catalog change
```

`candding fetch` lists the repository's files at the revision, keeps those `hub::include_patterns` selects and downloads what the snapshot lacks or holds wrong, so it also completes an interrupted download. hf-hub lists the files and streams the bytes (`download_file_stream`); candding writes the cache itself. Each file is hashed as it streams into `blobs/candding.incomplete`, checked against the listing (its size, and for a file git stores itself, its git blob id), renamed onto `blobs/<hash>` and linked from the snapshot by a relative path. The hash is the one huggingface_hub names the blob by: the git blob id for a file git stores, the SHA-256 for an LFS or xet file. No response header becomes a path. A file that does not match is `DownloadFailed`, and nothing of it is kept. It prints `fetching <id>` and then the snapshot directory. No Python is involved; the scripts' `.venv` is only for references, fixtures and the test that huggingface_hub reads a snapshot candding wrote.

Never download `onnx/`, `*.bin`, `*.h5`, `*.msgpack`, `openvino/` or GGUF files for a safetensors model; the include patterns keep the cache small. The one exception is a repository that publishes no safetensors: the registry entry's weight format adds the root pytorch_model.bin for that model, and because the matcher compares a pattern with the whole relative path, it takes only the root file and leaves onnx/ and openvino/ behind. The pickle list also reaches `sparse_linear.pt`, the file `BAAI/bge-m3`'s sparse head lives in; no other catalog repository ships a file by that name.

## Matching

- `hub::pattern` reproduces huggingface_hub's `filter_repo_objects`: `fnmatchcase` over the whole relative path, so `*` crosses `/`, matching is case-sensitive, and a pattern ending in `/` gets `*` appended.
- `candding/tests/hub_patterns.rs` checks it offline against `candding/tests/fixtures/hub_patterns.json`, written by `scripts/hub_patterns_fixture.py` from the Hub's file lists. A new catalog repository or a changed include list fails that test until the fixture is regenerated.

## Cache layout

- Root: `$HF_HUB_CACHE`, else the legacy `$HUGGINGFACE_HUB_CACHE`, else `$HF_HOME/hub`, else `$XDG_CACHE_HOME/huggingface/hub`, else `~/.cache/huggingface/hub`, as huggingface_hub orders them, with `~` and `$VAR` expanded as its `constants.py` does (`hub/cache/root.rs`; a `~user` prefix stays as written).
- Repo directory: `models--<org>--<name>` (slashes become `--`).
- `refs/<revision>` holds the commit hash; `snapshots/<hash>/` holds the files as relative symlinks into `blobs/` (copies on Windows).
- Before its first write a fetch marks the commit with `.candding/in-progress/<repo dir>/<commit>` in the cache root; after its last file it writes `refs/<revision>` for a branch or tag, then removes the marker. A branch resolves through its ref and a bare commit as it is, unless the marker names the commit, so an interrupted fetch, pinned or not, resolves again, and a pinned snapshot another tool wrote resolves offline.
- One fetch of a repository runs at a time: it holds an exclusive lock on `.candding/locks/<repo dir>.lock` in the cache root from the listing to its last write, so a second fetch waits and then finds the files in place.
- Snapshots the Python CLI wrote resolve with no request to the Hub.

## Gated models and tokens

- google/embeddinggemma-300m is in the catalog and gated: accept the license on huggingface.co and set `HF_TOKEN` (hf-hub also reads `HF_TOKEN_PATH` and `$HF_HOME/token`); CI never downloads it.
- A 401 or 403 on a file, or the Hub's `GatedRepo` code, surfaces as `CanddingError::GatedModel`; the fix is authentication, not a retry.
- An anonymous request for a missing repository is a 401 with no error code, so a 401 while listing is `CanddingError::RepositoryNotFound`.
- Tests and agents never read the owner's token: run downloads with a temporary `HF_HOME` and `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`, as `candding/tests/download.rs` does.
- Never commit tokens; `.env` is git-ignored.

## Inside the library

- `hub::resolve` looks in the cache first and downloads only when the snapshot is missing and the default `download` feature is on; without the feature a missing model is `CanddingError::ModelNotFound` with a `candding fetch` hint.
- `hub::fetch` is what the CLI calls: it always lists the revision and fetches the missing files.
- `HF_HUB_OFFLINE=1` never touches the network: a cached snapshot resolves and a missing one is `CanddingError::Offline`.
- Errors: `RepositoryNotFound`, `RevisionNotFound`, `Network` and `DownloadFailed` cover the other failures, each naming the model.
- `UnsafeHubPath` refuses, before any file is downloaded, a listed path that is absolute or has a backslash, an empty, `.`, `..` or other non-plain component, and a commit that is not 40 lowercase hex characters.
- A local directory path is accepted anywhere a model id is; it must contain `config.json`, `tokenizer.json` and safetensors weights.
