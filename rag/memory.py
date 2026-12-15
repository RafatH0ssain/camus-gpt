#!/usr/bin/env python3
"""
memory.py — persistent, per-user memory for CamusGPT.

TWO SEPARATE LAYERS, deliberately:

  profile.md          hand-written by the user, injected VERBATIM every turn.
                      Never extracted, never decays, never retrieved-by-score.
                      This is the "knows me every time I open it" layer.

  memory.jsonl        learned memories, extracted at session end, retrieved by
  memory_vectors.npy  similarity (top MEM_TOP_K, own threshold, own prompt section).

Design decisions and why:
  * Separate store from the KB. The KB is Camus's life; memory is the user's.
    A shared index lets one stream's items surface on the other's queries through
    embedding proximity alone — the failure this project spent months removing from
    retrieval. Memory never enters the fact/view pool.
  * Two-tier dedup (mirrors published practice): >= DEDUP_DROP cosine -> discard the
    candidate and bump the existing row's hits/last_seen; DEDUP_MERGE..DEDUP_DROP ->
    revise the existing row instead of appending a near-twin. Unbounded near-duplicates
    would flood retrieval exactly like the pre-trim KB did.
  * Probation buffer. Extractions land in memory_pending.jsonl and are promoted only on
    a second sighting or explicit review. A wrong retrieval is one bad answer; a wrong
    MEMORY is a bad answer forever, so writes are the dangerous operation.
  * Same embedder + same prefix convention as the KB (search_document: to store,
    search_query: to look up), or scores are not comparable.

The embed function is injected (embed_fn) so this module has no import cycle with
camus_rag and can be tested with a stub.
"""
from __future__ import annotations

import json, os, re, tempfile, uuid
from datetime import datetime, timezone

import numpy as np


def _atomic_write_text(path: str, content: str) -> None:
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=parent, delete=False) as fh:
            tmp_path = fh.name
            fh.write(content)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _atomic_save_npy(path: str, arr: np.ndarray) -> None:
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=parent, delete=False) as fh:
            tmp_path = fh.name
            np.save(fh, arr)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise

# ---- paths (repo root; all gitignored) ----
PROFILE_PATH = os.environ.get("PROFILE_PATH", "./profile.md")
MEM_PATH     = os.environ.get("MEM_PATH",     "./memory.jsonl")
MEM_VEC_PATH = os.environ.get("MEM_VEC_PATH", "./memory_vectors.npy")
PENDING_PATH = os.environ.get("PENDING_PATH", "./memory_pending.jsonl")

# ---- retrieval ----
MEM_TOP_K    = int(os.environ.get("MEM_TOP_K", "3"))    # keep small; memory augments, never dominates
MEM_THRESHOLD= float(os.environ.get("MEM_THRESHOLD", "0.52"))  # own floor, independent of the KB's 0.55
                                    # 0.58 was too high: memories are stored third-person
                                    # ("The user is named X") but queried first-person
                                    # ("what is my name?"), and that gap costs ~0.06-0.10.

# ---- consolidation ----
DEDUP_DROP   = 0.90   # >= : same memory. discard candidate, bump the original.
DEDUP_MERGE  = 0.85   # >= : near-duplicate. revise the original rather than append.
DEDUP_RELATE = 0.75   # >= : ask whether materially different text updates the original.
PROMOTE_HITS = 2      # sightings needed to promote out of probation
MAX_MEMORIES = int(os.environ.get("MAX_MEMORIES", "500"))

KINDS = ("fact", "preference", "thread")

# "Where did we leave off?" names no topic, so its similarity to the open thread (~0.51) is no
# better than an unrelated question's. lazy: a phrase list; other wordings still rely on the
# similarity floor. Upgrade: an intent check by the helper model.
_LEFT_OFF_RE = re.compile(r"\bwhere (were we\b|did we (leave|stop|end))|\b(leave|left) off\b"
                          r"|\bpick (it |this |things )?(back )?up where\b|\bwhat were we\b", re.I)


RELATE_SYSTEM = """Two notes about the same person. Can both be true today? Answer with one word.
DIFFERENT: both can be true today, even if they share a subject.
SAME: they say the same thing, perhaps with more detail.
UPDATE: the new note says the old one has ended or changed, so the old one is now false.

OLD: The user has a dog.
NEW: The user has a cat.
DIFFERENT

OLD: The user is writing a novel.
NEW: The user is writing a thesis.
DIFFERENT

OLD: The user lives in Lyon.
NEW: The user finds Lyon too hot.
DIFFERENT

OLD: The user works in a bank.
NEW: The user left the bank.
UPDATE

OLD: The user lives in Lyon.
NEW: The user lives in Rome now.
UPDATE

OLD: The user runs.
NEW: The user runs every morning.
SAME"""


def relate(old, new, chat_fn):
    """SAME | UPDATE | DIFFERENT, or "" if the model gave no clear one-word verdict.
    UPDATE overwrites a memory, so only a verdict in first position counts."""
    try:
        reply = chat_fn([{"role": "system", "content": RELATE_SYSTEM},
                         {"role": "user", "content": f"OLD: {old}\nNEW: {new}"}])
    except Exception:
        return ""
    match = re.match(r"\W*(SAME|UPDATE|DIFFERENT)\b", str(reply).upper())
    return match.group(1) if match else ""


def doc_text(text: str, cue: str = "") -> str:
    """What actually gets embedded for storage.

    `text` is the third-person statement shown in the prompt. `cue` is a short
    first-person phrase describing how the user would ASK about it. Embedding
    "text | cue" closes the first/third-person gap that otherwise keeps a memory
    below threshold for the very question it answers. Absent cue -> today's
    behaviour exactly, so rows written before cues existed still work.
    """
    cue = (cue or "").strip()
    return f"{text} | {cue}" if cue else text


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ─────────────────────────────────────────────────────────── profile layer ──
def load_profile(path: str = PROFILE_PATH) -> str:
    """The hand-written profile, verbatim. Comments (#) and blank lines are kept —
    the user wrote them; they cost a few tokens and preserve intent."""
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8") as fh:
        return fh.read().strip()


# ─────────────────────────────────────────────────────────── store ──────────
class MemoryStore:
    """jsonl + parallel float32 vector matrix, mirroring the KB layout."""

    def __init__(self, embed_fn, mem_path=MEM_PATH, vec_path=MEM_VEC_PATH,
                 pending_path=PENDING_PATH, relate_fn=None):
        self.embed_fn = embed_fn
        self.relate_fn = relate_fn
        self.mem_path, self.vec_path, self.pending_path = mem_path, vec_path, pending_path
        self.rows: list[dict] = []
        self.vecs: np.ndarray | None = None
        self.load()

    # ---- persistence ----
    def load(self):
        self.rows = []
        if os.path.exists(self.mem_path):
            with open(self.mem_path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self.rows.append(json.loads(line))
        if os.path.exists(self.vec_path) and self.rows:
            v = np.load(self.vec_path).astype(np.float32)
            if len(v) != len(self.rows):
                # never guess at a mismatched pairing — rebuild instead
                print(f"[memory] index/store mismatch ({len(v)} vs {len(self.rows)}); rebuilding")
                v = self._embed_all()
            self.vecs = v
        else:
            self.vecs = self._embed_all() if self.rows else None

    def _embed_all(self) -> np.ndarray | None:
        if not self.rows:
            return None
        return np.stack([self.embed_fn(doc_text(r["text"], r.get("cue", "")),
                                       prefix="search_document: ")
                         for r in self.rows]).astype(np.float32)

    def save(self):
        body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self.rows)
        _atomic_write_text(self.mem_path, body)
        if self.vecs is not None and len(self.vecs):
            _atomic_save_npy(self.vec_path, self.vecs)
        elif os.path.exists(self.vec_path):
            os.remove(self.vec_path)

    # ---- retrieval ----
    def retrieve(self, query: str, top_k: int = MEM_TOP_K,
                 threshold: float = MEM_THRESHOLD) -> list[dict]:
        """Top-k memories above threshold. Retrieval updates last_seen only."""
        if not self.rows or self.vecs is None:
            return []
        q = self.embed_fn(query, prefix="search_query: ")
        sims = self.vecs @ q
        order = np.argsort(-sims)[:top_k]
        out = []
        for i in order:
            i = int(i)
            if sims[i] >= threshold:
                self.rows[i]["last_seen"] = _now()
                out.append(dict(self.rows[i], score=float(sims[i])))
        if _LEFT_OFF_RE.search(query) and not any(m.get("kind") == "thread" for m in out):
            threads = [i for i, r in enumerate(self.rows) if r.get("kind") == "thread"]
            if threads:
                i = max(threads, key=lambda i: (self.rows[i].get("created", ""), i))
                self.rows[i]["last_seen"] = _now()
                out.append(dict(self.rows[i], score=float(sims[i])))
        return out

    # ---- writes ----
    def _closest(self, vec: np.ndarray) -> tuple[int, float]:
        if self.vecs is None or not len(self.vecs):
            return -1, -1.0
        sims = self.vecs @ vec
        i = int(np.argmax(sims))
        return i, float(sims[i])

    def _relation(self, i: int, sim: float, text: str) -> str:
        """SAME | UPDATE | DIFFERENT against row i, or "" when not asked or not answered."""
        def norm(t):
            return " ".join(t.casefold().split()).rstrip(".")
        if i < 0 or sim < DEDUP_RELATE or not self.relate_fn or norm(self.rows[i]["text"]) == norm(text):
            return ""
        try:
            return self.relate_fn(self.rows[i]["text"], text)
        except Exception:
            return ""

    def add(self, text: str, kind: str = "fact", session: str | None = None,
            cue: str = "", vec: np.ndarray | None = None, relation: str | None = None) -> str:
        """Consolidate, then store. Returns 'added' | 'bumped' | 'merged' | 'updated'."""
        text = " ".join(text.split())
        cue = " ".join((cue or "").split())
        if not text:
            return "empty"
        if kind not in KINDS:
            kind = "fact"
        if vec is None:
            vec = self.embed_fn(doc_text(text, cue), prefix="search_document: ").astype(np.float32)
        else:
            vec = np.asarray(vec, dtype=np.float32)
        i, sim = self._closest(vec)

        if relation is None:
            relation = self._relation(i, sim, text)
        if relation:
            if relation == "UPDATE":
                now = _now()
                self.rows[i].update(text=text, cue=cue or self.rows[i].get("cue", ""), kind=kind, created=now,
                                    last_seen=now, hits=1)
                self.vecs[i] = vec
                return "updated"
            if relation == "DIFFERENT":
                i = -1

        if i >= 0 and sim >= DEDUP_DROP:            # same thing said again
            self.rows[i]["hits"] = self.rows[i].get("hits", 0) + 1
            self.rows[i]["last_seen"] = _now()
            return "bumped"

        if i >= 0 and (sim >= DEDUP_MERGE or relation == "SAME"):  # near-twin: revise in place
            if len(text) > len(self.rows[i]["text"]):   # prefer the fuller statement
                self.rows[i]["text"] = text
                if cue:
                    self.rows[i]["cue"] = cue
                self.vecs[i] = vec
            elif cue and not self.rows[i].get("cue"):   # gain a cue without losing text
                self.rows[i]["cue"] = cue
                self.vecs[i] = self.embed_fn(
                    doc_text(self.rows[i]["text"], cue),
                    prefix="search_document: ").astype(np.float32)
            self.rows[i]["hits"] = self.rows[i].get("hits", 0) + 1
            self.rows[i]["last_seen"] = _now()
            return "merged"

        row = {"id": f"m_{uuid.uuid4().hex[:8]}", "text": text, "kind": kind,
               "cue": cue, "created": _now(), "last_seen": _now(), "hits": 1,
               "session": session}
        self.rows.append(row)
        self.vecs = vec[None, :] if self.vecs is None else np.vstack([self.vecs, vec[None, :]])
        self._evict_if_needed()
        return "added"

    def _evict_if_needed(self):
        """Cap the store. Evict least-useful first: fewest hits, then oldest last_seen.
        Keeps memory from growing without bound over years of use."""
        if len(self.rows) <= MAX_MEMORIES:
            return
        order = sorted(range(len(self.rows)),
                       key=lambda i: (self.rows[i].get("hits", 0),
                                      self.rows[i].get("last_seen", "")))
        drop = set(order[:len(self.rows) - MAX_MEMORIES])
        keep = [i for i in range(len(self.rows)) if i not in drop]
        self.rows = [self.rows[i] for i in keep]
        self.vecs = self.vecs[keep]

    def reindex(self) -> int:
        """Re-embed every row with the current scheme (text | cue).

        Rows written before cues existed were embedded from text alone; once cued
        rows exist alongside them the two are scored on different bases, and the
        older rows retrieve worse for no reason the user can see. This is the
        upgrade path. Returns the number of rows re-embedded."""
        if not self.rows:
            return 0
        self.vecs = self._embed_all()
        self.save()
        return len(self.rows)

    def forget(self, needle: str) -> int:
        """Delete memories containing a substring (case-insensitive) from both the live
        store and the probation buffer. Returns total count removed."""
        n = needle.lower()
        keep = [i for i, r in enumerate(self.rows) if n not in r["text"].lower()]
        removed = len(self.rows) - len(keep)
        if removed:
            self.rows = [self.rows[i] for i in keep]
            self.vecs = self.vecs[keep] if self.vecs is not None and keep else None

        pending_removed = 0
        if os.path.exists(self.pending_path):
            with open(self.pending_path, encoding="utf-8") as f:
                pending = [json.loads(l) for l in f if l.strip()]
            kept_pending = [p for p in pending if n not in str(p.get("text", "")).lower()]
            pending_removed = len(pending) - len(kept_pending)
            if pending_removed:
                body = "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in kept_pending)
                _atomic_write_text(self.pending_path, body)
        return removed + pending_removed

    # ---- probation ----
    def stage(self, candidates: list[dict], session: str | None = None) -> dict:
        """Append candidates to the pending buffer; promote any that reach PROMOTE_HITS.
        Returns a small summary dict for reporting."""
        pending = []
        if os.path.exists(self.pending_path):
            with open(self.pending_path, encoding="utf-8") as f:
                pending = [json.loads(l) for l in f if l.strip()]

        summary = {"staged": 0, "promoted": 0, "bumped": 0, "merged": 0, "updated": 0}
        for c in candidates:
            text = " ".join(str(c.get("text", "")).split())
            kind = str(c.get("kind", "fact")).strip().lower()
            if kind not in KINDS:
                kind = "fact"
            cue = " ".join(str(c.get("cue", "") or "").split())
            if not text:
                continue
            vec = self.embed_fn(doc_text(text, cue), prefix="search_document: ").astype(np.float32)

            # already in the live store? consolidate there instead of staging again
            i, sim = self._closest(vec)
            # (a DIFFERENT fact that merely sounds alike still has to earn its place below)
            relation = self._relation(i, sim, text)
            if relation in ("SAME", "UPDATE") or (not relation and sim >= DEDUP_MERGE):
                res = self.add(text, kind, session, cue, vec=vec, relation=relation)
                summary[res if res in summary else "bumped"] += 1
                continue

            hit = None
            for p in pending:
                pv = np.asarray(p["vec"], dtype=np.float32)
                if float(pv @ vec) >= DEDUP_MERGE:
                    hit = p
                    break
            if hit:
                if session is not None and hit.get("session") == session:
                    continue
                hit["sightings"] = hit.get("sightings", 1) + 1
                hit["session"] = session
                if cue and not hit.get("cue"):
                    hit["cue"] = cue
                if hit["sightings"] >= PROMOTE_HITS:
                    self.add(hit["text"], hit.get("kind", "fact"), session,
                             hit.get("cue", ""))
                    pending.remove(hit)
                    summary["promoted"] += 1
            else:
                pending.append({"text": text, "kind": kind, "cue": cue, "sightings": 1,
                                "created": _now(), "session": session,
                                "vec": [round(float(x), 5) for x in vec]})
                summary["staged"] += 1

        body = "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pending)
        _atomic_write_text(self.pending_path, body)
        self.save()
        return summary


# ─────────────────────────────────────────────────── prompt construction ────
def build_memory_block(profile: str, mems: list[dict]) -> str:
    """The section appended to the system prompt. Framed as knowledge of the PERSON,
    never as Camus's own biography — that separation is the whole point."""
    if not profile and not mems:
        return ""
    parts = ["\n\nWhat you know about the person you are speaking with "
             "(this is about THEM, not about you — never confuse it with your own life). "
             "When they say \"I\", \"my\", or \"me\", they mean themselves — answer from what "
             "you know of THEM below, not from your own life:"]
    if profile:
        parts.append(profile)
    if mems:
        by_kind = {k: [m for m in mems if m.get("kind") == k] for k in KINDS}
        if by_kind["fact"]:
            parts.append("Recalled from earlier conversations:\n" +
                         "\n".join(f"- {m['text']}" for m in by_kind["fact"]))
        if by_kind["preference"]:
            parts.append("How they like to be spoken with:\n" +
                         "\n".join(f"- {m['text']}" for m in by_kind["preference"]))
        if by_kind["thread"]:
            parts.append("Left unfinished last time (raise it only if it fits naturally):\n" +
                         "\n".join(f"- {m['text']}" for m in by_kind["thread"]))
    parts.append("You genuinely remember these things about them from before; use them "
                 "naturally when relevant, the way you would remember a friend's name or "
                 "work. Never list them back as a summary, and never mistake them for "
                 "events of your own life.")
    return "\n\n".join(parts)


# ────────────────────────────────────────────────────────── extraction ──────
EXTRACT_PROMPT = """From the conversation below, extract at most 5 durable facts about the USER \
(never about Camus). Only things worth remembering months from now: who they are, what they \
are doing, what they prefer, what was left unfinished.

Rules:
- About the user only. Nothing about Camus, his books, or his life.
- Nothing transient ("asked about the weather"), nothing already obvious.
- Each item one short third-person sentence beginning "The user".
- Give each item a "cue": a few words in the USER'S OWN first person naming how they
  would ask about it. "The user is named Ada." -> "my name; who I am".
  "The user is building a retrieval layer." -> "my project; what I am building".
  The cue is for matching the user's future questions, not for display.
- If nothing qualifies, return an empty array. An empty answer is correct and common.

"kind" must be exactly one of: fact, preference, thread. Do not put anything else in it.

Return ONLY a JSON array, no prose. Example of the shape:
[{"text": "The user is named Ada.", "kind": "fact", "cue": "my name; who I am"},
 {"text": "The user prefers short answers.", "kind": "preference", "cue": "how I like replies"}]

CONVERSATION:
"""


_FENCE_RE = re.compile(r"^[ \t]*```[A-Za-z0-9_+-]*[ \t]*$", re.M)


def first_json_array(raw: str) -> list | None:
    """Return the first balanced JSON array in `raw`, ignoring trailing prose/brackets."""
    t = _FENCE_RE.sub("", str(raw or "")).strip()
    pos = 0
    while True:
        start = t.find("[", pos)
        if start < 0:
            return None
        depth, in_str, esc = 0, False, False
        for i, ch in enumerate(t[start:], start):
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    try:
                        val = json.loads(t[start:i + 1])
                        if isinstance(val, list):
                            return val
                    except json.JSONDecodeError:
                        pass
                    break
        pos = start + 1


def parse_extraction(raw: str) -> list[dict]:
    """Parse the model's JSON array defensively; drop anything malformed or off-spec."""
    items = first_json_array(raw)
    if not items:
        return []
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        text = str(it.get("text", "")).strip()
        kind = str(it.get("kind", "fact")).strip().lower()
        cue  = str(it.get("cue", "") or "").strip()
        if not text or len(text) < 8:
            continue
        if kind not in KINDS:
            kind = "fact"
        out.append({"text": text, "kind": kind, "cue": cue})
    return out[:5]


def extract_memories(history: list[dict], chat_fn) -> list[dict]:
    """One generation call over the whole session. chat_fn(messages) -> str."""
    convo = "\n".join(f"{m['role']}: {m['content']}" for m in history
                      if m.get("role") in ("user", "assistant"))
    if len(convo.split()) < 30:          # too short to hold anything durable
        return []
    raw = chat_fn([{"role": "user", "content": EXTRACT_PROMPT + convo}])
    return parse_extraction(raw)


# ────────────────────────────────────────────────── rolling summary ─────────
SUMMARY_PROMPT = """Summarise the conversation below in at most 120 words, third person, \
factual. Preserve: what the user asked about, what was concluded, any commitments or \
open threads, and every concrete detail the user gave about themselves (what they ate, \
drank, did or felt), in their own words where short. Add nothing that is not in the turns. \
Call the speakers "the user" and "Camus". Omit pleasantries. If a previous summary is given, fold it in rather than \
repeating it.

"""


def summarise(evicted: list[dict], prior: str, chat_fn) -> str:
    """Compress turns falling out of HIST_WINDOW into a running précis."""
    if not evicted:
        return prior
    convo = "\n".join(f"{'Camus' if m['role'] == 'assistant' else m['role']}: {m['content']}"
                      for m in evicted)
    prompt = SUMMARY_PROMPT
    if prior:
        prompt += f"PREVIOUS SUMMARY:\n{prior}\n\n"
    prompt += f"NEW TURNS:\n{convo}"
    return chat_fn([{"role": "user", "content": prompt}]).strip()


def build_summary_block(summary: str) -> str:
    if not summary:
        return ""
    return ("\n\nEarlier in this same conversation (condensed):\n" + summary +
            "\nTreat this as your own recollection of the last few minutes.")
