#!/bin/sh
# One-way copy of the home server's /flag records into data/live_flags_tuf.jsonl.
# Never writes to the server. Needs TUF_HOST (user@host) and TUF_CAMUS_DIR (repo path there).
set -eu
if [ -z "${TUF_HOST:-}" ] || [ -z "${TUF_CAMUS_DIR:-}" ]; then
    echo "usage: TUF_HOST=user@host TUF_CAMUS_DIR=path/to/camus-gpt $0" >&2
    exit 1
fi
cd "$(dirname "$0")/.."
mkdir -p data
rsync -a "$TUF_HOST:$TUF_CAMUS_DIR/data/live_flags.jsonl" data/live_flags_tuf.jsonl
echo "pulled $(wc -l < data/live_flags_tuf.jsonl | tr -d ' ') flags into data/live_flags_tuf.jsonl"
