# Workspace layout

What lives in git, what lives only on disk, and where each piece has to sit for
the scripts to find it. All paths are relative to the repository root.

## Running

`rag/camus_rag.py` and the `kb/` scripts resolve their data paths relative to the
**current working directory**, not to the script — run them from the repository
root (`python rag/camus_rag.py`, `python kb/build_index.py`).

`GEN_MODEL` names the Ollama model that answers; unset falls back to `camus10`.

## Untracked artifacts at the repository root

Two files must be present at the root and are never committed:

| File | What it is |
|---|---|
| `camus_kb_full.jsonl` | the merged knowledge base, one record per line |
| `camus_kb_vectors.npy` | embedding vectors, one row per KB line |

They are a **matched pair**: the vector file's row count must equal the KB's line
count, and the vectors must come from the same embedding model the retrieval code
queries at runtime. If in doubt, regenerate both with `kb/build_index.py`.

## Model weights

Quantized weights are ignored by extension (`*.gguf`) and live in `rag/`, beside
the model definition: `rag/Modelfile.camus10` loads `rag/camus10-12b.Q4_K_M.gguf`.
Put the exported GGUF there, check it against its `.sha256`, and register it:

    cd rag && ollama create camus10 -f Modelfile.camus10

Retrieval also needs the embedding model and the KB index:

    ollama pull nomic-embed-text
    ollama pull gemma3:4b
    python kb/build_index.py

## Memory footprint

The quantized 12B holds about **8 GB resident** in unified memory while loaded;
that memory is GPU-wired and cannot be paged out. The runtime keeps a model loaded
after the last request — release it with `ollama stop camus10`, or set
`OLLAMA_KEEP_ALIVE` (e.g. `2m`) in the environment of the server process, which
keeps its old value until restarted. `rag/camus_rag.py` requests 15-minute
retention for the small embedding model; not worth shortening.

## The commit guard

`pipeline/hooks/pre-commit` refuses any commit that stages a file larger than
**5 MB**, `.env*` secret files, assembled bundles under `build/`, `*.npy` / `*.gguf` /
`*.safetensors`, `*.jsonl` data files, or `profile.md` and `memory*.jsonl`
(local conversation memory — covered by `.gitignore` too, guarded here as a
second layer). It prints what it blocked; override with `git commit --no-verify`.
Hooks are not version-controlled — install it in each clone:

    cp pipeline/hooks/pre-commit .git/hooks/pre-commit
    chmod +x .git/hooks/pre-commit

## Gotchas

**`util_chat()` is not the chat path.** It routes to `MEM_UTIL_MODEL`, an
instruction-follower used only for summarisation and memory extraction;
user-facing replies go through `stream_chat()` / `GEN_MODEL` and are not in voice
if they come from the utility helper.

**Long chats briefly load a second model.** The chat keeps the last 8 to 16 exchanges verbatim;
every 8 turns past that, the oldest 8 are summarised by `SUMMARY_MODEL` (default `gemma3:4b`,
about 3 GB), which unloads as soon as the summary is written. Install it with
`ollama pull gemma3:4b`. With `--memory`, extraction uses `MEM_UTIL_MODEL` (default
`gemma3:12b`). Enabling memory also changes the system prompt every turn, so runs with and
without it are not comparable.

## The memory layer

Off by default, behind `--memory`. See `docs/MEMORY.md`.

## Web chat on the home server

`rag/web_chat.py` serves a phone-friendly chat page over the same `ChatSession`
loop as the CLI with `--memory` and the fact check on (KB, memory, `/flag`, `/mem`,
`/forget`, `/help`). One conversation at a time; it ends on "New chat" or after
`CAMUS_WEB_IDLE_MIN` idle minutes (default 30), and memories flush then.

Environment: `CAMUS_WEB_HOST` (default `127.0.0.1`), `CAMUS_WEB_PORT` (default
`8780`), `CAMUS_KEEP_ALIVE` (e.g. `30m`, keeps the model loaded between turns),
`NTFY_URL` (optional full topic URL; a push when a reply finishes),
`MEM_UTIL_MODEL` (a smaller extractor on slow machines), `OPENCODE_API_KEY` for
the fact check. Run it from the repository root like the CLI.

The server keeps its **own** memory (`profile.md`, `memory*.jsonl`) — a one-time
copy, no sync. Its `/flag` records stay in its `data/live_flags.jsonl`; pull them
one-way to this machine with

    TUF_HOST=user@host TUF_CAMUS_DIR=path/to/camus-gpt rag/pull_tuf_flags.sh

which writes `data/live_flags_tuf.jsonl` (gitignored, like `data/live_flags.jsonl`).

## The invariant

`git status` should be clean at all times. Anything untracked is either about to
be committed or belongs under an ignored path.
