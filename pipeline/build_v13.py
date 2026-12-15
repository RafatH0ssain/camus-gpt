#!/usr/bin/env python3
"""camus13 training set: phase2_v10 unchanged, plus reviewed memory rows. Nothing else moves,
so a difference from camus10-sft is down to those rows.

    .venv/bin/python pipeline/build_v13.py

Reads data/drafts/v13/gold_v13.jsonl (draft_v13.py output after review; each row carries the
messages the runtime really built), writes build/training_v3/phase2_v13.jsonl, its MANIFEST
entry and data/drafts/v13/owner_review.md.
"""
import collections
import copy
import hashlib
import json
import sys

import build_v12 as b12

GOLD_PATH = b12.ROOT / "data/drafts/v13/gold_v13.jsonl"
REVIEW_PATH = b12.ROOT / "data/drafts/v13/owner_review.md"
NEEDS_MEMORY = {"recall", "thread", "indirect", "ownership", "changed"}


def validate(rows, eval_probes=None):
    errors = b12.validate_gold(rows, eval_probes)
    for r in rows:
        msgs = r.get("messages") or []
        if not msgs or msgs[0]["role"] != "system" or msgs[-1] != {"role": "user", "content": r["user"]}:
            errors.append((r["id"], "messages must open with the system prompt and end on the user's line"))
        elif r["category"] in NEEDS_MEMORY and not any(m["text"] in msgs[0]["content"] for m in r["memories"]):
            errors.append((r["id"], "no stored memory reached the prompt"))
    return errors


def to_row(r):
    return {"messages": r["messages"] + [{"role": "assistant", "content": r["reply"]}],
            "kind": "v13_" + r["category"], "source": "camus13_memory"}


def review_sheet(rows):
    by_cat = collections.defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    out = ["# camus13: new memory rows", "",
           f"{len(rows)} rows, added to the camus10 training set. Everything else is identical to camus10.",
           "To change one, edit data/drafts/v13/gold_v13.jsonl and rerun pipeline/build_v13.py.", ""]
    for cat, items in by_cat.items():
        out += [f"## {cat} ({len(items)})", ""]
        for r in items:
            out.append(f"**{r['id']}**")
            if r["profile"]:
                out.append("- profile: " + " ".join(r["profile"].split()))
            if r["memories"]:
                out.append("- stored: " + " / ".join(m["text"] for m in r["memories"]))
            for i, t in enumerate(r["prior"]):
                out.append(f"- {'him' if i % 2 else 'user'}: {t}")
            out += [f"- **user:** {r['user']}", f"- **him:** {r['reply']}", ""]
    return "\n".join(out)


def main():
    gold = b12._read(GOLD_PATH)
    errors = validate(gold)
    for rid, msg in errors:
        print(f"ERROR [{rid}]: {msg}", file=sys.stderr)
    if errors:
        raise SystemExit(f"{len(errors)} problem(s) in {GOLD_PATH}")

    rows = b12._read(b12.OUT / "phase2_v10.jsonl") + [to_row(r) for r in gold]
    path = b12.OUT / "phase2_v13.jsonl"
    b12._write(path, rows)
    data = path.read_bytes()
    man_path = b12.OUT / "MANIFEST.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    entry = copy.deepcopy(man["sets"]["phase2_v10"])
    entry.update(file=path.name, rows=len(rows), bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                 kinds=dict(collections.Counter(r.get("kind", "?") for r in rows)),
                 metrics=b12.at.set_metrics(rows),
                 note=f"phase2_v10 unchanged plus {len(gold)} reviewed memory rows")
    entry["inputs"] = list(entry.get("inputs", [])) + [
        {"input": "data/drafts/v13/gold_v13.jsonl", "weight": 1, "rows_read": len(gold)}]
    man["sets"]["phase2_v13"] = entry
    man_path.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    REVIEW_PATH.write_text(review_sheet(gold), encoding="utf-8")
    print(f"phase2_v13: {len(rows)} rows (+{len(gold)}):", dict(collections.Counter(r["category"] for r in gold)))


if __name__ == "__main__":
    main()
