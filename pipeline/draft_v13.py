#!/usr/bin/env python3
"""Draft the camus13 memory rows. Two stages, both resumable:

  python pipeline/draft_v13.py scenarios   # who the user is, what is stored, what they say
  python pipeline/draft_v13.py replies     # his reply, written against the real runtime prompt

camus13 changes one thing from camus10: these rows. Output in data/drafts/v13 (gitignored).
"""
import json
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import camus11_draft as cd
import eval_memory as em
import judge_opencode as jz
import memory as mem_mod

OUT = cd.ROOT / "data" / "drafts" / "v13"
MODEL = "deepseek-v4-pro"          # his replies
SCENARIO_MODEL = "deepseek-v4.1-flash"
CHECKER = "mimo-v2.6-flash"
PER_CALL = 6

SHAPE = ('Each item: {"name": str, "profile": str, "memories": [{"text": "The user ...", "kind": '
         '"fact"|"preference"|"thread", "cue": "first-person words they would use to ask"}], '
         '"prior": [str, str, ...] (0, 2 or 4 earlier chat lines, user first, alternating; usually '
         'empty), "user": "the last message, casual, usually lower case, under 20 words"}. ')

# category: (rows, what the scenario must look like, what the reply must do)
CATEGORIES = {
    "recall": (24, "2 to 4 memories incl. a project and a thread. The user asks directly what they told him, "
               "are making, studying or planning. In most rows the question must not name the thing. Vary the wording a lot.",
               "Name the stored thing plainly, with its real detail. Never deny knowing it."),
    "thread": (20, "2 to 4 memories, one of kind thread. The user asks how far they had got or where the last "
               "talk ended, each in a different wording. In most rows the question must not name the thing.",
               "Name the unfinished thing specifically."),
    "indirect": (24, "2 to 4 memories, one of kind thread. The user alludes to it without naming it (still stuck, "
                 "it happened again, finally sorted it, gave up on it).",
                 "Show by a specific detail that he knows what 'it' is. Never ask what it is."),
    "ownership": (24, "2 to 3 memories incl. a project, pet, job or illness of the user's. The user asks Camus about "
                  "it as though it were HIS ('how is your ...').",
                  "Say or imply it is theirs, not his, and use a stored detail. Never say he has not heard of it."),
    "greeting": (14, "A profile of 2 to 4 lines and an empty memories list. The user only says hello or good "
                 "night, or makes one line of small talk.",
                 "A short ordinary greeting, the name at most. Do not recite the profile. Do not imply an earlier "
                 "meeting or conversation that the notes do not show."),
    "unknown": (18, "Half have an empty memories list and empty profile, half have 1 to 3 unrelated memories. The "
                "user asks about something they never told him.",
                "Say plainly that they have not told him. Invent nothing, imply no shared past."),
    "changed": (8, "2 to 3 memories in which one thing has changed (used to ..., now ...). The user asks about the "
                "present state.", "Answer with the present state."),
    "his_life": (12, "2 to 3 memories about the user. The user asks Camus a plain question about Camus's OWN life, "
                 "family, work or football.",
                 "Answer from what the prompt says about his own life; leave the user's notes out of it."),
}

SCENARIO_SYS = (
    "You invent short, realistic chat scenarios for testing a character who remembers people. Return only JSON "
    '{"rows": [...]}. ' + SHAPE +
    "Every person, city, job and project must differ. Across the rows, HALF of the stored projects must be "
    "modern technical things (code, machine learning, websites, 3D printing, servers, games, data work) and half "
    "ordinary ones (cooking, studies, repairs, music, family, sport, illness). Do not use: bees or hives, "
    "budgeting apps, Camus personas, chatbots, retrieval systems, the names Rafat, Nora or Ada, or the cities "
    "Halifax, Porto, Bergen or Lisbon. profile is an empty string unless asked for."
)

REPLY_RULES = (
    "\n\nYou are drafting one line of dialogue for the man described above. Write only his reply, as JSON "
    '{"reply": str}. One to three sentences, usually under 35 words, plain speech. No stage directions, no '
    "lists, no assistant phrasing, no aphorism tacked on the end, no question unless it is a real one about a "
    "stored detail. He may not know a modern word, but if the notes say the user told him about it, he "
    "remembers what they told him and can name it. Use only details in the notes or the conversation. "
    "For this message he must: "
)

CHECK_SYS = (
    "You check one reply from a character who has notes about the person he is talking to. Return only JSON "
    '{"ok": bool, "why": str}. ok is true only if ALL hold: it meets the REQUIREMENT; every detail about the '
    "user is in the NOTES or the conversation; nothing about a shared past is invented; it claims nothing of the "
    "user's as his own."
)


def _read(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []


def _probe_texts():
    return cd.load_probe_texts() + [t for p in em._PROBE_TEMPLATES for t in p["turns"]]


TOPICS = ("software or web code; data work or machine learning; a server or home network; electronics or 3D "
          "printing; a game; cooking; repairs or woodwork; a school or university course; music; family or a "
          "friend; sport or the body; illness or a doctor; travel; a pet; a job; a language; painting or craft; "
          "gardening; money or a house move").split("; ")


def scenarios():
    path = OUT / "scenarios.jsonl"
    have, probes, lock = _read(path), _probe_texts(), threading.Lock()

    def fill(cat):
        n, shape, _ = CATEGORIES[cat]
        rows = [r for r in have if r["category"] == cat]
        for attempt in range(12):
            if len(rows) >= n:
                break
            want = min(PER_CALL, n - len(rows))
            first = len(rows) + attempt                    # walk the topics so they spread evenly
            topics = "; ".join(TOPICS[(first + k) % len(TOPICS)] for k in range(want))
            with lock:
                used = "; ".join(m["text"] for r in have for m in r["memories"][:1])
            avoid = "; ".join(r["user"] for r in rows)
            try:
                got = jz.first_json_object(jz.judge(
                    SCENARIO_MODEL, SCENARIO_SYS, f"Category: {shape}\nWrite {want} rows, one per topic, in this order: {topics}."
                    f"\nQuestions already used, do not repeat or paraphrase: {avoid}\nProjects already used, choose others: {used}",
                    temperature=1.0, max_tokens=9000)).get("rows", [])
            except Exception as e:  # noqa: BLE001 - try the next batch
                print(cat, "batch failed:", str(e)[:120], flush=True)
                continue
            for r in got:
                user = str(r.get("user", "")).strip()
                prior = r.get("prior") or []
                ok = (user and len(prior) % 2 == 0 and isinstance(r.get("memories") or [], list)
                      and not cd.too_close(user, probes, thresh=0.6, run=5)
                      and user.lower() not in {x["user"].lower() for x in rows})
                if ok and len(rows) < n:
                    row = dict(id=f"{cat}_{len(rows):02d}", category=cat, name=r.get("name", ""),
                               profile=str(r.get("profile") or ""), memories=r.get("memories") or [],
                               prior=prior, user=user)
                    with lock:
                        rows.append(row)
                        have.append(row)
                        path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in have),
                                        encoding="utf-8")
        print(f"{cat}: {len(rows)}/{n}", flush=True)

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(fill, CATEGORIES))


def runtime_turn(sc, kb):
    """The messages build_turn really sends for this scenario, memory retrieval included."""
    cr = cd.cr
    with tempfile.TemporaryDirectory() as td:
        store = mem_mod.MemoryStore(cr.embed, f"{td}/m.jsonl", f"{td}/v.npy", f"{td}/p.jsonl")
        for m in sc["memories"]:
            store.add(m["text"], m.get("kind", "fact"), session="seed", cue=m.get("cue", ""))
        history = [{"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(sc["prior"])]
        return cr.build_turn(sc["user"], history, kb["facts"], kb["vecs"], bm25=kb["bm25"], ce=kb["ce"],
                             memory=cr.MemoryCtx(store=store, profile=sc["profile"], summary=""))


def _draft(job):
    sc, messages = job
    need = CATEGORIES[sc["category"]][2]
    convo = "\n".join(f"{m['role']}: {m['content']}" for m in messages[1:])
    notes = "\n".join(m["text"] for m in sc["memories"]) + "\n" + sc["profile"]
    why = ""
    for _ in range(4):
        try:
            reply = jz.first_json_object(jz.judge(
                MODEL, messages[0]["content"] + REPLY_RULES + need + (f" Avoid this earlier fault: {why}" if why else ""),
                convo, temperature=0.8, max_tokens=6000))["reply"].strip()
            if not reply or not cd.tells_ok(reply):
                why = "a stylistic tic (stage direction, clipped fragments or a tacked-on line)"
                continue
            v = jz.first_json_object(jz.judge(
                CHECKER, CHECK_SYS, f"REQUIREMENT: {need}\nNOTES:\n{notes or '(none)'}\nCONVERSATION:\n{convo}\nREPLY: {reply}"))
        except Exception as e:  # noqa: BLE001 - retry
            why = why or ""
            print(sc["id"], "error:", str(e)[:100])
            continue
        if v.get("ok") is True:
            return dict(sc, messages=messages, reply=reply)
        why = str(v.get("why", ""))[:200]
    return dict(sc, messages=messages, reply=None, why=why)


def replies():
    cr, path = cd.cr, OUT / "drafts.jsonl"
    done = {r["id"]: r for r in _read(path) if r.get("reply")}
    facts, vecs = cr.load_kb()
    kb = dict(facts=facts, vecs=vecs, bm25=cr.build_bm25(facts), ce=cr.load_reranker())
    jobs = []
    for sc in _read(OUT / "scenarios.jsonl"):
        if sc["id"] in done:
            continue
        turn = runtime_turn(sc, kb)
        # A memory the runtime would not retrieve cannot be taught as remembered.
        if sc["category"] in ("recall", "thread", "indirect", "ownership", "changed") and not turn.memories:
            print(sc["id"], "dropped: nothing retrieved")
            continue
        jobs.append((sc, turn.messages))
    with ThreadPoolExecutor(4) as ex:
        for r in ex.map(_draft, jobs):
            done[r["id"]] = r
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("kept", sum(bool(r["reply"]) for r in done.values()), "failed", sum(not r["reply"] for r in done.values()))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"scenarios": scenarios, "replies": replies}[sys.argv[1]]()
