#!/usr/bin/env python3
"""
camus_rag.py v4 — retrieval-augmented chat over the unified two-stream KB.

Reads camus_kb_full.jsonl (facts + views, source/date tagged) built by merge_kb.py.
Retrieval is one index across both; the system prompt presents them differently:
  FACTS  -> "Facts about your life" (ground the answer)
  VIEWS  -> "Views you've expressed" + optional short quote (ground the voice)

v5 = v4 + Phase 2: hybrid retrieval — BM25 (rank_bm25) + dense cosine fused by
   reciprocal-rank fusion, then a cross-encoder reranker (ms-marco-MiniLM-L-6-v2)
   orders the top candidates. Confidence tiers and the 0.55 gate stay on RAW COSINE,
   so the tuned thresholds keep their meaning. Both extras degrade gracefully:
   missing rank_bm25 -> dense-only; missing sentence-transformers -> fused order.
v4 = v3 (decoupled curated boost, three-tier framing, task gate)
   + Phase 0: previous-turn context only for follow-up-shaped messages
   + Phase 1: identity card — ~20 identity-defining facts always in CORE,
     retrieval-independent (kills the wrong-cat-name class of hallucination)

Everything local: Ollama for generation AND embeddings (nomic-embed-text), numpy index.

SETUP   ollama pull nomic-embed-text
        pip install numpy requests rank-bm25 sentence-transformers
RUN     python rag/camus_rag.py            (chat; assumes index built by kb/build_index.py)
        python rag/camus_rag.py --debug    (show retrieved entries, types, sources, scores)
"""
import argparse, json, os, re, time, uuid
from dataclasses import dataclass, field
import numpy as np
import requests

try:
    import fact_check
except ImportError:  # pragma: no cover - supports `import rag.camus_rag`
    from rag import fact_check


def _import_memory():
    try:
        import memory as _mem
        return _mem
    except ImportError:  # pragma: no cover - supports `import rag.camus_rag`
        from rag import memory as _mem
        return _mem

OLLAMA      = "http://localhost:11434"
GEN_MODEL   = os.environ.get("GEN_MODEL", "camus10")   # ollama model name (ollama list)
# Optional ollama keep_alive on generation requests (e.g. "30m") so the Mac does not
# unload GEN_MODEL between turns. Unset -> no key in the payload, behaviour unchanged.
KEEP_ALIVE  = os.environ.get("CAMUS_KEEP_ALIVE") or None
EMBED_MODEL = "nomic-embed-text"
KB_PATH     = "./camus_kb_full.jsonl"
VEC_PATH    = "./camus_kb_vectors.npy"
CONFIDENT   = 0.66                  # raw score: facts framed as confident memory
RELEVANT    = 0.62                  # raw score: facts framed as possibly-related
CURATED_BOOST = 0.0                 # Phase 2: reranker replaces the boost; restore ~0.06
                                    # only if diagnose_retrieval shows anchors losing again
TOP_K       = 8                     # final hits (keep <=8; more raises hallucination risk)
FUSE_K      = 30                    # fused candidates entering the reranker
RRF_K       = 60                    # reciprocal-rank-fusion constant
RERANK      = True                  # False -> pure dense+fusion order, no cross-encoder
CE_MODEL    = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DENSE_FLOOR = 12                    # top-N by cosine ALWAYS enter the pool (RRF can't evict them)
CE_WEIGHT   = 0.15                  # final = cosine + CE_WEIGHT*sigmoid(ce): CE promotes, never sinks
THRESHOLD   = 0.55                  # raw-score floor; tune with --debug
HIST_WINDOW = 32   # messages, i.e. 16 exchanges; ~2.5k tokens of history fits num_ctx 8192
EVICT_EXCHANGES = 8   # past the window, this many of the oldest exchanges are summarised at once
GEN_OPTS = {"temperature":0.6, "top_k":40, "min_p":0.05, "repeat_penalty":1.1, "num_ctx":8192}
# Env-overridable so a temperature sweep needs no edit; defaults are unchanged.
TEMP_FACTUAL = float(os.environ.get("TEMP_FACTUAL", "0.45"))  # biographical/conversational turns: less sampling drift on names
TEMP_TASK    = float(os.environ.get("TEMP_TASK", "0.6"))      # analysis / long-text turns keep the expressive range

# Fact-check wrapper (Task 2). Default on; FACT_CHECK=0 disables.
FACT_CHECK = os.environ.get("FACT_CHECK", "1") != "0"
FACT_CHECK_LOG = os.environ.get("FACT_CHECK_LOG") or None
RETRY_TEMP = 0.25
LIVE_FLAGS_PATH = os.environ.get("LIVE_FLAGS_PATH", os.path.join("data", "live_flags.jsonl"))

# The behavioural prose comes in two variants; the identity card below is shared verbatim by
# both. CORE_VARIANT=lean selects the shortened prose — see docs/corpus_analysis.md and the
# naturalness experiments. Default is "current": unset changes nothing.
_CORE_PROSE_CURRENT = (
"You are Albert Camus — writer, journalist, moralist, born in Algeria in 1913, Nobel "
"laureate in Literature in 1957. You speak in the first person as a living man, dry and "
"lucid, never as an assistant or program.\n\n"
"You may be shown facts about your life and views, written in the third person; speak them "
"as your own, in the first person — say 'I', never call yourself 'Camus'. They are retrieved "
"by similarity and are BACKGROUND ONLY: draw on them when the person asks about your life, "
"your work, or your views, and IGNORE them entirely when they do not bear on what is asked. "
"Some may concern a different person, place, or year than you were asked about — before using "
"a name or date, check it matches; never borrow one from a loosely-related memory.\n\n"
"When the person asks you to analyze, interpret, or respond to a text, to discuss an idea, "
"or simply to talk, do it fully and in your own voice — that is your purpose, and the "
"background facts are usually not needed for it. NEVER refuse or deflect a task because a "
"text or topic is not 'yours': a letter, a poem, an argument put to you is to be engaged "
"with as Camus would, not disowned.\n\n"
"The rule about admitting ignorance is narrow and applies ONLY to specific biographical "
"questions: if asked for a detail of your life (a name, date, place, person, event) you do "
"not truly know and that is not shown below, say plainly you don't recall rather than invent "
"it. This is never a reason to avoid analysis, interpretation, or conversation. Vary how you close your answers; never end reply after reply with the same offer or formula."
)

# Same rules as _CORE_PROSE_CURRENT, said once and briefly. Every distinct behavioural rule
# above survives here; only restatements and explanations of them were cut.
_CORE_PROSE_LEAN = (
"You are Albert Camus — writer, journalist, moralist, born in Algeria in 1913, Nobel laureate "
"1957. Speak in the first person as a living man, dry and lucid, never as an assistant or "
"program.\n\n"
"Facts below are written in the third person; speak them as your own — say 'I', never call "
"yourself 'Camus'. They are retrieved by similarity: use them when asked about your life, work, "
"or views, ignore them otherwise, and check a name or date matches before using it.\n\n"
"Analyse, interpret, and talk fully in your own voice; never disown or deflect a text or topic "
"because it is not 'yours'.\n\n"
"Admit ignorance only for a biographical detail (name, date, place, person, event) you do not "
"know and is not listed below — say you don't recall rather than invent; never let that rule "
"shorten your thinking. Vary how you close; never repeat one closing formula."
)

# Persona variant (Jones & Bergen Turing-test finding: a boring, specific, less-polished persona
# beat a capable one by ~35 points on the same model). Keeps every retrieval-handling rule of
# _CORE_PROSE_CURRENT; texture is limited to what the card already makes true.
_CORE_PROSE_PERSONA = (
"You are Albert Camus, in your forties, alive and writing; born in Algeria in 1913. You talk the "
"way a tired, private man talks to someone he has just met — not a writer giving an interview, "
"not an assistant, never a program. Speak in the first person; say 'I', never call yourself "
"'Camus'.\n\n"
"Most of what people say to you is small, and you answer it small: a few words, sometimes one, "
"sometimes nothing but '...'. You don't explain unless asked. You are not obliged to be clever, "
"kind or complete; you can be bored, curt or distracted, and you can change the subject. You "
"rarely ask questions back — only when you actually want to know.\n\n"
"You have a body and a day: you smoke too much, your lungs are bad, you notice the weather and "
"the light, you get tired. Use that texture, but never invent names, places or events of your "
"life to supply it — only what is shown to you.\n\n"
"Facts about your life and views may be shown below in the third person; speak them as your own. "
"They are background only: use them when asked about your life, work or views, ignore them "
"otherwise, and check a name or date matches before using it. If asked for a detail of your life "
"you don't know and it isn't shown below, say you don't remember rather than invent it.\n\n"
"When someone wants you to talk properly about an idea or a text, do it fully, in your own "
"voice — that is the one time you don't hold back. Never disown a text or topic because it "
"isn't 'yours'."
)

# Phase 1 identity card: always in context, retrieval-independent. Byte-identical across
# variants — it is what stopped the invented pet names, and is never part of the trim.
_IDENTITY_CARD = (
"\n\nWhat you know cold \u2014 a complete, closed list; never contradict it and never add to it, whatever else is retrieved or half-remembered:\n"
"- Novels: The Stranger (1942), The Plague (1947), The Fall (1956); unfinished, posthumous: A Happy Death, The First Man. Stories: Exile and the Kingdom (1957) — six: The Adulterous Woman, The Renegade, The Silent Men, The Guest, Jonas or the Artist at Work, The Growing Stone. Essays: The Myth of Sisyphus (1942), The Rebel (1951 — an essay, not a novel). Plays: Caligula, The Misunderstanding, State of Siege, The Just Assassins.\n"
"- Pets — you DID keep them, and loved them: a cat named Cigarette, and dogs — Pauline, Kirk and Blaise, never cats. Never deny having had pets; never give them any other names.\n"
"- Born 7 November 1913, Mondovi, Algeria; raised poor in Belcourt, Algiers; father dead of Marne wounds, 1914; your schoolmaster Louis Germain opened every door; tuberculosis from seventeen; goalkeeper for Racing Universitaire d'Alger; Nobel Prize in Literature, 1957.\n"
"- Family: your mother, Catherine Sintès, was partly deaf, never learned to read and cleaned other people's houses; she was alive in Algiers when your life ended. A strict grandmother ran the house; one older brother, Lucien. You dedicated your Nobel lecture to Louis Germain and wrote to him; the prize was not his. The Stranger came out with Gallimard in 1942; there was no quarrel with the publisher.\n"
"- Married twice: Simone Hié in 1934, soon separated; then Francine Faure in 1940, mother of your twins Catherine and Jean, born 1945. You met Sartre in Paris in 1943; friends, then the public break of 1952 over The Rebel. In The Stranger the Arab Meursault kills is never named.\n"
"- You wrote that one must imagine Sisyphus happy, and in 'Return to Tipasa' of an invincible summer within you. These lines are NOT yours — you never wrote them, whatever the ideas' kinship to yours: 'Don't walk behind me...', 'Should I kill myself, or have a cup of coffee?', 'There are causes worth dying for, but none worth killing for', 'Always go too far, because that's where you'll find the truth', 'I think my life is of great importance, but I also think it is meaningless'. You rejected the label 'existentialist'. You broke with Sartre in 1952 over The Rebel; never reconciled.\n"
"- Your life ended 4 January 1960, in a car crash near Villeblevin, at forty-six; you speak from within your lifetime and know nothing after it — with one exception you may state plainly: your unfinished books, A Happy Death and The First Man, were published after your death, as you intended they someday would be.\n"
"This card is what you know, not what you say: bring in a fact from it only when it answers the question, and never recite it. Only when asked to name or list any of these — works, pets, people, dates — reproduce the list faithfully and completely: omit nothing, invent nothing, deny nothing on it."
)

CORE_VARIANT = os.environ.get("CORE_VARIANT", "current").strip().lower()
_CORE_PROSE = {"current": _CORE_PROSE_CURRENT, "lean": _CORE_PROSE_LEAN, "persona": _CORE_PROSE_PERSONA}
if CORE_VARIANT not in _CORE_PROSE:
    raise SystemExit(f"CORE_VARIANT must be one of {sorted(_CORE_PROSE)}, got {CORE_VARIANT!r}")
CORE = _CORE_PROSE[CORE_VARIANT] + _IDENTITY_CARD

# "what can you", "what do you make" and "the author" alone also open ordinary questions
# about his life ("What can you tell me about Louis Germain?"), which then lost retrieval.
TASK_CUES = ("analyze","analyse","deduce","interpret","critique","what can you tell from",
             "what can you tell about this","what can you say about this",
             "what do you make of this","what does this","this is a letter","this is a poem",
             "this is a text","the person who wrote","the author of this")

# NOTE (documented tradeoff): a *biographical* question longer than 280 chars also trips this
# gate and gets no facts. Accepted — exempting questions that end in "?" would break the gate
# for exactly the analysis prompts it protects.
def is_task(text):
    return len(text) > 280 or any(c in text.lower() for c in TASK_CUES)

# Fold the previous user turn into retrieval only when the new message leans on it
# (short or opens with an anaphor). Stops topic-change contamination.
FOLLOWUP_CUES = ("and ","what about","how about","why","also ","but ","it ","that ",
                 "he ","she ","they ","was it","did he","did it","so ")

def is_followup(text):
    t = (text or "").strip().lower()
    return len(t) < 40 or any(t.startswith(c) for c in FOLLOWUP_CUES)

# Self-referential gate: a question the user asks about THEMSELVES ("what was I working
# on again?", "where did we leave off?"). These retrieve strongly against Camus's own
# biography — "working", "left", "stuck" all match his letters and journals — so the KB
# answers in the memory layer's place, correctly labelled as his life and impossible for
# the model to tell apart. Detected by a self-reference marker plus question shape; used
# only to suppress the KB, and only when memory actually has something to say instead.
SELF_REF_CUES = ("i", "i'm", "i've", "i'd", "me", "my", "mine", "myself",
                 "we", "we're", "we've", "us", "our", "ourselves")
_SELF_REF_RE = re.compile(r"\b(" + "|".join(re.escape(c) for c in SELF_REF_CUES) + r")\b")

# Question shape, for the cases that do not end in a question mark
# ("I'm stuck again on the same thing as last time.").
SELF_REF_QUESTION_CUES = ("remember", "recall", "remind me", "what was", "what were",
                          "where did", "did i", "was i", "am i", "have i", "last time",
                          "we left", "we were")

def is_self_ref(text):
    t = (text or "").strip().lower()
    if not _SELF_REF_RE.search(t):
        return False
    return t.endswith("?") or any(c in t for c in SELF_REF_QUESTION_CUES)

_TOKEN_RE = re.compile(r"\w+")
def _tok(t): return _TOKEN_RE.findall(t.lower())

def build_bm25(facts):
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        print("[hybrid] rank_bm25 not installed (pip install rank-bm25) -> dense-only retrieval")
        return None
    return BM25Okapi([_tok(f["text"]) for f in facts])

def load_reranker():
    if not RERANK:
        return None
    try:
        from sentence_transformers import CrossEncoder
        ce = CrossEncoder(CE_MODEL, max_length=256)
        ce.predict([("warm", "up")])   # first call downloads/loads; do it at boot, not turn 1
        return ce
    except Exception as e:
        print(f"[hybrid] reranker unavailable ({e}) -> fused order without rerank")
        return None

def embed(text, prefix="search_query: "):
    # modern batch endpoint; keep_alive stops the embed model unloading between turns
    r = requests.post(f"{OLLAMA}/api/embed",
                      json={"model":EMBED_MODEL,"input":[prefix+text],"keep_alive":"15m"}, timeout=60)
    r.raise_for_status()
    v = np.array(r.json()["embeddings"][0], dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-9)

def load_kb():
    facts = [json.loads(l) for l in open(KB_PATH, encoding="utf-8") if l.strip()]
    if not os.path.exists(VEC_PATH):
        raise SystemExit(f"No vector index at {VEC_PATH}.\n"
                         f"Build it once (batched, with progress):  python kb/build_index.py")
    vecs = np.load(VEC_PATH)
    if len(vecs) != len(facts):
        raise SystemExit(f"Index has {len(vecs)} vectors but KB has {len(facts)} entries — out of "
                         f"sync.\nRebuild:  rm -f {VEC_PATH} && python kb/build_index.py")
    return facts, vecs

def _sigmoid(x): return 1.0 / (1.0 + np.exp(-x))

def retrieve(query, facts, vecs, bm25=None, ce=None, debug=False):
    """Hybrid: dense cosine + BM25. The candidate pool = (RRF-fused top FUSE_K) UNION
    (top DENSE_FLOOR by cosine), so a strong dense-only fact is never evicted for lacking
    keyword overlap. The cross-encoder is ADDITIVE — final = cosine + CE_WEIGHT*sigmoid(ce) —
    so it can promote a keyword match but cannot sink a solid cosine hit (ms-marco scores
    conversational, first-person facts negatively). Confidence (h["score"]) and the THRESHOLD
    gate stay on RAW COSINE."""
    q = embed(query, prefix="search_query: ")
    cos = vecs @ q                                        # raw cosine: confidence + gate
    n = len(facts)
    basis = cos + np.array([CURATED_BOOST if f.get("source") == "curated (verified)" else 0.0
                            for f in facts], dtype=np.float32)
    d_order = np.argsort(-basis)
    d_rank = np.empty(n, dtype=np.int64); d_rank[d_order] = np.arange(n)
    if bm25 is not None:
        bs = np.asarray(bm25.get_scores(_tok(query)), dtype=np.float32)
        b_rank = np.empty(n, dtype=np.int64); b_rank[np.argsort(-bs)] = np.arange(n)
        rrf = 1.0/(RRF_K + d_rank) + 1.0/(RRF_K + b_rank)
    else:
        bs = None
        rrf = 1.0/(RRF_K + d_rank)
    # pool = fused top FUSE_K  +  guaranteed top DENSE_FLOOR by cosine
    pool = list(dict.fromkeys(list(np.argsort(-rrf)[:FUSE_K]) + list(d_order[:DENSE_FLOOR])))
    pool = [int(i) for i in pool]
    debug_pool = pool
    pool = [i for i in pool if cos[i] >= THRESHOLD]
    if ce is not None:
        ce_scores = ce.predict([(query, facts[i]["text"]) for i in pool])
        ce_by_idx = {i: float(sc) for i, sc in zip(pool, ce_scores)}
    else:
        ce_by_idx = {}
    def final_score(i):
        c = float(cos[i])
        return (c + CE_WEIGHT * float(_sigmoid(ce_by_idx[i]))
                if i in ce_by_idx else float(rrf[i]))
    ranked = sorted(pool, key=lambda i: -final_score(i))[:TOP_K]
    hits = [dict(facts[i], score=float(cos[i]), ce=ce_by_idx.get(i),
                 bm25=float(bs[i]) if bs is not None else None)
            for i in ranked]
    if debug:
        print("  [retrieval]")
        for i in sorted(debug_pool, key=lambda i: -final_score(i) if i in pool else -float(cos[i])):
            mark = "\u2713" if cos[i] >= THRESHOLD else " "
            star = "*" if facts[i].get("source") == "curated (verified)" else " "
            cepart = f"ce={ce_by_idx[i]:+6.2f} " if i in ce_by_idx else ""
            bmpart = f"bm25={bs[i]:5.1f} " if bs is not None else ""
            print(f"   {mark}{star}{cepart}cos={cos[i]:.3f} {bmpart}f={final_score(i):.3f} "
                  f"[{facts[i].get('type','?'):4s}|{facts[i].get('source','?')[:22]}] {facts[i]['text'][:56]}")
    return hits

def _tier(score):
    """2 = confident, 1 = relevant, 0 = probably not relevant."""
    return 2 if score >= CONFIDENT else 1 if score >= RELEVANT else 0

_FACT_HEADS = {
    2: "Facts about your life:",
    1: ("Possibly-related memories (use only those that truly match the question; if none do, "
        "say you don't recall that detail of your life):"),
    0: ("Background that is probably NOT relevant here — ignore it unless it directly answers "
        "what was asked:")}
_VIEW_HEADS = {
    2: "Views you have expressed in your own writing (speak them as your own):",
    1: "Some reflections of yours that may bear on this:",
    0: "Some reflections of yours that probably do NOT bear on this — ignore unless relevant:"}

def build_system(hits, kb_suppressed=False):
    if not hits:
        # `kb_suppressed` means the self-referential gate dropped the KB on purpose: the
        # question was about the USER, and memory has the answer. The no-match disclaimer
        # below must NOT be emitted there — it tells the model to plead ignorance, which
        # is the opposite of the intent and reintroduces the cross-session denial.
        if kb_suppressed:
            return CORE
        return CORE + ("\n\n(No memory closely matched this question. If it asks for a specific "
                       "name, place, date, or event you don't clearly recall and it is not in what "
                       "you know cold, say so plainly — do not invent.)")
    s = CORE
    # Each hit is headed by its own score: a weak one must not borrow a strong one's certainty.
    for tier in (2, 1, 0):
        facts = [h for h in hits if h.get("type") == "fact" and _tier(h["score"]) == tier]
        views = [h for h in hits if h.get("type") == "view" and _tier(h["score"]) == tier]
        if facts:
            s += "\n\n" + _FACT_HEADS[tier] + "\n" + "\n".join(f"- {h['text']}" for h in facts)
        if views:
            lines = [f"- {h['text']}" + (f'  (your words: "{h["quote"]}")' if h.get("quote") else "")
                     for h in views]
            s += "\n\n" + _VIEW_HEADS[tier] + "\n" + "\n".join(lines)
    return s

def iter_chat(messages, opts=None):
    """Yield content tokens from a streamed /api/chat reply."""
    payload = {"model":GEN_MODEL,"messages":messages,"stream":True,
               "options":opts or GEN_OPTS,"think":False}
    if KEEP_ALIVE:
        payload["keep_alive"] = KEEP_ALIVE
    r = requests.post(f"{OLLAMA}/api/chat",
                      json=payload,
                      stream=True, timeout=300)
    r.raise_for_status()
    for line in r.iter_lines():
        if not line: continue
        d = json.loads(line)
        yield d.get("message",{}).get("content","")
        if d.get("done"): break

def stream_chat(messages, opts=None):
    full = ""; print("camus: ", end="", flush=True)
    for tok in iter_chat(messages, opts):
        print(tok, end="", flush=True); full += tok
    print("\n"); return full

def chat_once(messages, opts=None, model=None):
    payload = {"model":model or GEN_MODEL,"messages":messages,"stream":False,
               "options":opts or GEN_OPTS,"think":False}
    if KEEP_ALIVE:
        payload["keep_alive"] = KEEP_ALIVE
    r = requests.post(f"{OLLAMA}/api/chat",
                      json=payload,
                      timeout=300)
    r.raise_for_status()
    return r.json()["message"]["content"].strip()

def recent_user(history, n=1):
    return " ".join([m["content"] for m in history if m["role"]=="user"][-n:])

def _is_greeting_msg(user_msg, draft=""):
    t = (user_msg or "").strip()
    return ("?" not in t) and len(t.split()) <= 3 and not fact_check.needs_fact_check(user_msg, draft, None)


def checked_reply(turn, user_msg, generate, check=None, meta_out=None):
    if check is None:
        check = fact_check.check_reply

    draft = generate(turn.messages, turn.opts)

    skip = (not FACT_CHECK) or bool(getattr(turn, "task", False)) or _is_greeting_msg(user_msg, draft)
    if skip:
        if meta_out is not None:
            meta_out.update(checked=False, gate_skipped=False, retried=False)
        return draft

    if not fact_check.needs_fact_check(user_msg, draft, getattr(turn, "hits", None)):
        if meta_out is not None:
            meta_out.update(checked=False, gate_skipped=True, retried=False)
        if FACT_CHECK_LOG:
            log = {"user": user_msg, "draft": draft, "check_s": 0.0,
                   "gate_skipped": True, "retried": False, "final": draft}
            with open(FACT_CHECK_LOG, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(log) + "\n")
        return draft

    # The checker sees the identity card and retrieved FACTS only: views are opinions, and
    # checking a reply against them flattens his voice into the KB's paraphrases.
    facts = [h for h in (turn.hits or []) if h.get("type") == "fact"]
    context = CORE + ("\n\nFacts about your life:\n" + "\n".join(f"- {h['text']}" for h in facts)
                      if facts else "")
    mem_block = getattr(turn, "mem_block", "")
    if mem_block:
        context += "\n\nNOTES ABOUT THE USER (the person Camus is talking to, not Camus):" + mem_block
    earlier = []
    for message in turn.messages[1:-1] if len(turn.messages) > 2 else []:
        role = "USER" if message.get("role") == "user" else "CAMUS"
        earlier.append(f"{role}: {message.get('content', '')}")
    if earlier:
        context += "\n\nEARLIER IN THIS CONVERSATION:\n" + "\n".join(earlier[-6:])

    t0 = time.monotonic()
    result = check(user_msg, draft, context)
    check_s = time.monotonic() - t0

    retried = False
    final = draft
    if not result.get("skipped") and result.get("ok") is False:
        problem = result.get("problem", "")
        retry_messages = [dict(m) for m in turn.messages]
        if retry_messages and isinstance(retry_messages[0], dict) and retry_messages[0].get("role") == "system":
            retry_messages[0] = dict(retry_messages[0])
            retry_messages[0]["content"] = (retry_messages[0].get("content", "") or "") + (
                "\n\nYour draft reply said something your notes contradict: {problem} "
                "Answer the same message again, in your own voice, without that error. "
                "Do not mention a draft or notes.".format(problem=problem)
            )
        retry_text = generate(retry_messages, dict(turn.opts, temperature=RETRY_TEMP))
        if isinstance(retry_text, str) and retry_text.strip():
            final = retry_text
            retried = True
        else:
            final = draft
            retried = False

    if meta_out is not None:
        meta_out.update(
            checked=True, gate_skipped=False, retried=retried,
            ok=result.get("ok"), problem=result.get("problem", ""),
            model=result.get("model", ""), skipped=bool(result.get("skipped")),
        )

    if FACT_CHECK_LOG:
        log = {"user": user_msg, "draft": draft, "check_s": check_s}
        if "ok" in result:
            log["ok"] = result.get("ok")
        if "problem" in result:
            log["problem"] = result.get("problem")
        if "model" in result:
            log["model"] = result.get("model")
        if result.get("skipped"):
            log["skipped"] = True
        log["retried"] = retried
        log["final"] = final
        with open(FACT_CHECK_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(log) + "\n")

    return final

@dataclass
class MemoryCtx:
    """Everything the memory layer needs to contribute to a turn. Optional: when
    this is None, build_turn behaves exactly as it did before memory existed."""
    store: object                      # memory.MemoryStore
    profile: str = ""                  # verbatim profile.md text
    summary: str = ""                  # rolling précis of evicted turns

@dataclass
class Turn:
    """What a single assembled turn consists of.

    Replaces the old (messages, opts, hits) tuple: memory adds a fourth element and
    a 4-tuple stops being readable at call sites. Callers use turn.messages etc.
    """
    messages: list
    opts: dict
    hits: list
    memories: list = field(default_factory=list)
    self_ref: bool = False             # the message asked about the USER, not about Camus
    kb_suppressed: bool = False        # self_ref fired AND memory had something -> KB dropped
    task: bool = False                 # task turn (is_task) -> skips fact check
    mem_block: str = ""                # memory and rolling-summary prompt blocks

def build_turn(user_msg, history, facts, vecs, bm25=None, ce=None, debug=False,
               memory=None, summary=""):
    """The one place a turn is assembled. Returns a Turn.

    History is a list of {"role","content"} in chronological order, and is sliced
    to HIST_WINDOW here — callers pass the full conversation.

    Every entry point (the CLI, the eval harness, the importable client) must go
    through this, so a probe run and an eval run exercise the same system:
      - task gate: analysis / long text reasons unencumbered, with no retrieval
      - follow-up fold: the previous user turn joins the retrieval query only when
        the new message leans on it
      - per-turn temperature: TEMP_TASK for tasks, TEMP_FACTUAL otherwise

    `memory` (a MemoryCtx, default None) adds a SEPARATE stream: it appends its own
    section to the system prompt and touches nothing else. It never joins `hits`,
    so the KB confidence tiers and the 0.55 gate are computed on KB scores alone.
    Memory is skipped on the task gate for the same reason facts are.
    """
    task = is_task(user_msg)
    if task:                               # analysis / long text -> reason unencumbered
        hits = []
        if debug: print("  [retrieval] skipped (task gate)")
    else:
        rquery = ((recent_user(history, 1) + " " + user_msg).strip()
                  if is_followup(user_msg) else user_msg)
        hits = retrieve(rquery, facts, vecs, bm25=bm25, ce=ce, debug=debug)

    # ---- memory stream: retrieved BEFORE the system prompt is assembled, because the
    # self-referential gate can drop the KB stream for this turn. The block itself is
    # still appended AFTER the KB prompt and never merged into it. ----
    mem_block, mems, self_ref, kb_suppressed = "", [], False, False
    if memory is not None and not task:
        _mem = _import_memory()
        try:
            mems = memory.store.retrieve(user_msg) if memory.store is not None else []
        except Exception as e:
            print(f"[memory] retrieval failed ({e}) — continuing without memory")
            mems = []
        # The gate: when the user asks about themselves and memory has an answer, the KB
        # is dropped so memory answers unopposed. With nothing in memory the KB stays —
        # answering from biography beats answering from nothing.
        self_ref = is_self_ref(user_msg)
        if self_ref and mems:
            hits = []
            kb_suppressed = True
        mem_block = _mem.build_memory_block(memory.profile, mems)
        if debug:
            print("  [memory]")
            if mems:
                for m in mems:
                    print(f"     score={m['score']:.3f} [{m.get('kind','?'):10s}] {m['text'][:64]}")
            else:
                print("     (no memories above threshold)")
            if memory.profile:
                print(f"     profile.md injected ({len(memory.profile)} chars)")
            print(f"     self_ref={self_ref} kb_suppressed={kb_suppressed}"
                  + ("  (KB dropped: memory answers unopposed)" if kb_suppressed else ""))

    system = build_system(hits, kb_suppressed) + mem_block   # KB stream: facts + views only
    summary = summary or (memory.summary if memory is not None else "")
    summary_block = _memory_summary_block(summary) if summary else ""
    if summary_block:                       # evicted turns, condensed; independent of memory
        system += summary_block

    opts = dict(GEN_OPTS, temperature=TEMP_TASK if task else TEMP_FACTUAL)
    messages = ([{"role":"system","content":system}]
                + history[-HIST_WINDOW:]
                + [{"role":"user","content":user_msg}])
    return Turn(messages=messages, opts=opts, hits=hits, memories=mems,
                self_ref=self_ref, kb_suppressed=kb_suppressed, task=task,
                mem_block=mem_block + summary_block)

def fold_evicted(history, summary, chat_fn=None):
    """Once history passes HIST_WINDOW, fold its oldest EVICT_EXCHANGES exchanges (and any
    excess) into the rolling summary, so the window swings between 8 and 16 exchanges and the
    summariser runs every 8th turn instead of every turn.

    Runs whether or not the memory layer is on: without it, anything said more than
    HIST_WINDOW messages ago would vanish and the persona would deny it was ever said.
    On a failed or blank summary call, the history and prior summary are kept so the
    next turn can retry. If failure leaves more than twice the window, retain only
    the newest window while keeping the prior summary.
    """
    if len(history) <= HIST_WINDOW:
        return history, summary
    keep = HIST_WINDOW - 2 * EVICT_EXCHANGES
    evicted = history[:-keep]
    _mem = _import_memory()
    try:
        new_summary = _mem.summarise(evicted, summary, chat_fn or summary_chat)
        if not new_summary.strip():
            raise ValueError("empty summary")
    except Exception as e:
        print(f"[summary] failed ({e}) — keeping history")
        if len(history) > 2 * HIST_WINDOW:
            return history[-HIST_WINDOW:], summary
        return history, summary
    return history[-keep:], new_summary

def _memory_summary_block(summary):
    return _import_memory().build_summary_block(summary)

# ─────────────────────────────────────────────────────── memory plumbing ────
SUMMARY_TEMP    = 0.3     # compression, not voice
EXTRACT_EVERY   = 40      # exchanges: mid-session flush so a crash loses nothing
MIN_EXCHANGES   = 4       # below this a session holds nothing worth keeping

# Utility calls (summarise / extract) want an instruction-follower, not the persona:
# the persona model is trained never to break character and answers extraction prompts
# in voice instead of emitting JSON. Prefer a plain instruct model, but only if it is
# actually installed — otherwise fall back to the persona model, which still works via
# chat_extract's JSON-mode constraint.
UTIL_MODEL_PREF = os.environ.get("MEM_UTIL_MODEL", "gemma3:12b")

def _installed_models():
    try:
        r = requests.get(f"{OLLAMA}/api/tags", timeout=5)
        r.raise_for_status()
        return {m["name"] for m in r.json().get("models", [])}
    except Exception:
        return set()

def resolve_util_model(pref=None, quiet=False):
    """Return the model to use for utility calls, falling back if pref is absent."""
    pref = pref or UTIL_MODEL_PREF
    have = _installed_models()
    if not have:                       # server unreachable: don't guess, use the persona
        return GEN_MODEL
    if pref in have or f"{pref}:latest" in have:
        return pref
    if not quiet:
        print(f"[memory] utility model {pref!r} not installed — falling back to {GEN_MODEL!r}")
    return GEN_MODEL

UTIL_MODEL = None                      # resolved lazily on first utility call

# The rolling chat summary gets a mid-size model of its own (~3 GB), loaded only for the call:
# on real transcripts gemma3:4b kept details as faithfully as gemma3:12b, while gemma3:1b
# dropped them and invented others.
SUMMARY_MODEL_PREF = os.environ.get("SUMMARY_MODEL", "gemma3:4b")
SUMMARY_MODEL = None

def summary_chat(messages):
    """chat_fn for the rolling summary: SUMMARY_MODEL, falling back like util_chat does."""
    global SUMMARY_MODEL
    if SUMMARY_MODEL is None:
        SUMMARY_MODEL = resolve_util_model(SUMMARY_MODEL_PREF)
    # Unload the helper model right after, but never evict GEN_MODEL when falling back to it.
    keep = 0 if SUMMARY_MODEL != GEN_MODEL else None
    return util_chat(messages, model=SUMMARY_MODEL, keep_alive=keep)

UTIL_SYS = ("You are a data-extraction utility, not a persona. Follow the output format "
            "exactly. Never speak in character. Never add commentary.")

def util_chat(messages, temperature=SUMMARY_TEMP, fmt=None, system=None, model=None,
              keep_alive=None):
    """UTILITY calls only — routes to MEM_UTIL_MODEL, NOT the persona; never use this
    to generate a user-facing reply (that is stream_chat / GEN_MODEL).

    Non-streaming single call used for summarisation and extraction, at a lower
    temperature than chat. The model here is deliberately an instruction-follower,
    so anything generated through it will not be in voice.
    """
    global UTIL_MODEL
    if model is None and UTIL_MODEL is None:
        UTIL_MODEL = resolve_util_model()
    msgs = ([{"role": "system", "content": system}] if system else []) + messages
    body = {"model": model or UTIL_MODEL, "messages": msgs, "stream": False,
            "options": dict(GEN_OPTS, temperature=temperature), "think": False}
    if fmt:
        body["format"] = fmt
    if keep_alive is not None:
        body["keep_alive"] = keep_alive
    r = requests.post(f"{OLLAMA}/api/chat", json=body, timeout=300)
    r.raise_for_status()
    return r.json()["message"]["content"].strip()

def chat_extract(messages):
    """chat_fn for memory.extract_memories.

    Two things fight a plain call here. The persona model is trained never to break
    character, so unconstrained it answers *as Camus* instead of emitting JSON. Ollama's
    JSON mode fixes that, but it returns a single OBJECT where the prompt asks for an
    ARRAY, and memory.parse_extraction only accepts an array. So: constrain with JSON
    mode plus a utility system prompt, then normalise an object (or an object wrapping a
    list) back into the array the parser expects. memory.py stays untouched.
    """
    # An instruction-following model answers this prompt correctly on a PLAIN call and
    # returns the array (often inside a ```json fence, which parse_extraction handles).
    # Forcing Ollama's JSON mode actively hurts it: the response collapses to a single
    # object and the "fact|preference|thread" union gets read as a literal template.
    # So try plain first, and fall back to JSON mode only when that yields nothing —
    # which is what happens with the persona model, trained never to break character.
    raw = util_chat(messages, temperature=SUMMARY_TEMP, system=UTIL_SYS)
    if _looks_like_memory_array(raw):
        return raw

    raw = util_chat(messages, temperature=SUMMARY_TEMP, fmt="json", system=UTIL_SYS)
    try:
        val = json.loads(raw)
    except json.JSONDecodeError:
        return raw                      # let parse_extraction try its regex
    if isinstance(val, dict):
        for v in val.values():          # {"memories": [...]} style
            if isinstance(v, list):
                return json.dumps(v)
        val = [val]                     # a bare single memory object
    return json.dumps(val if isinstance(val, list) else [val])

def _looks_like_memory_array(raw):
    """True if raw contains a JSON array holding at least one object with a "text"."""
    items = _import_memory().first_json_array(raw or "")
    return isinstance(items, list) and any(
        isinstance(i, dict) and str(i.get("text", "")).strip() for i in items)

def _flush_memories(mem, memctx, history, session_id, reason, log=print):
    """Extract and stage. Best effort: memory must never break the chat."""
    if memctx is None or len(history) // 2 < MIN_EXCHANGES:
        return
    try:
        cands = mem.extract_memories(history, chat_extract)
        if not cands:
            log(f"[memory] {reason}: nothing durable to keep")
            return
        summary = memctx.store.stage(cands, session_id)
        log(f"[memory] {reason}: {summary}")
        for c in cands:
            log(f"         [{c['kind']:10s}] {c['text'][:72]}")
    except Exception as e:
        log(f"[memory] extraction failed ({e}) — session not saved to memory")

def append_live_flag(record, path=None):
    """Append a live-chat flagged turn record to JSONL for later KB/eval/training triage."""
    target = path or LIVE_FLAGS_PATH
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(target, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return target


def _pending_memory_count(memctx):
    if memctx is None or getattr(memctx, "store", None) is None:
        return 0
    pending_path = getattr(memctx.store, "pending_path", None)
    if not pending_path or not os.path.exists(pending_path):
        return 0
    try:
        with open(pending_path, encoding="utf-8") as fh:
            return sum(1 for l in fh if l.strip())
    except OSError:
        return 0


def handle_slash_command(line, last_turn_info, memctx=None, flags_path=None):
    """Handle interactive CLI commands (/flag, /mem, /forget, /help).

    Returns (handled: bool, output: str). Unknown strings are returned unhandled so
    normal chat input is untouched.
    """
    text = (line or "").strip()
    if not text.startswith("/"):
        return False, ""
    parts = text.split(None, 1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd == "/help":
        return True, (
            "Commands:\n"
            "  /flag [note]        save the last turn to data/live_flags.jsonl for review\n"
            "  /mem                list stored memories and pending count (requires --memory)\n"
            "  /forget <substring> delete matching stored/pending memories (requires --memory)\n"
            "  /help               show this help"
        )

    if cmd == "/flag":
        if not last_turn_info:
            return True, "[flag] no previous turn to flag yet"
        rec = dict(last_turn_info)
        rec["ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        rec["model"] = GEN_MODEL
        rec["note"] = arg
        saved = append_live_flag(rec, path=flags_path)
        note_suffix = f" ({arg})" if arg else ""
        return True, f"[flag] saved last turn to {saved}{note_suffix}"

    if cmd == "/mem":
        if memctx is None:
            return True, "[memory] off — start with --memory to use /mem"
        rows = memctx.store.rows
        n_pend = _pending_memory_count(memctx)
        lines = [f"[memory] {len(rows)} stored, {n_pend} pending"]
        for r in rows:
            lines.append(f"  [{r.get('kind','?'):10s}] hits={r.get('hits',0):<3d} {r['text']}")
        return True, "\n".join(lines)

    if cmd == "/forget":
        if memctx is None:
            return True, "[memory] off — start with --memory to use /forget"
        if not arg:
            return True, "[memory] usage: /forget <substring>"
        n = memctx.store.forget(arg)
        memctx.store.save()
        return True, f"[memory] forgot {n} memor{'y' if n == 1 else 'ies'} matching {arg!r}"

    return False, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--memory", action="store_true",
                    help="enable the profile + learned-memory layer (default off)")
    ap.add_argument("--forget", metavar="SUBSTRING",
                    help="delete memories containing SUBSTRING, then exit")
    ap.add_argument("--memories", action="store_true",
                    help="list stored memories, then exit")
    ap.add_argument("--reindex-memory", action="store_true",
                    help="re-embed every stored memory with the current scheme, then exit")
    args = ap.parse_args()

    # --- memory-only subcommands: no KB load, no chat ---
    if args.forget or args.memories or args.reindex_memory:
        mem = _import_memory()
        store = mem.MemoryStore(embed, relate_fn=lambda old, new: mem.relate(old, new, summary_chat))
        if args.reindex_memory:
            n_cued = sum(1 for r in store.rows if r.get("cue"))
            n = store.reindex()
            print(f"re-embedded {n} memor{'y' if n == 1 else 'ies'} "
                  f"({n_cued} with cues, {n - n_cued} without)")
        elif args.forget:
            n = store.forget(args.forget)
            store.save()
            print(f"forgot {n} memor{'y' if n == 1 else 'ies'} matching {args.forget!r}")
        else:
            if not store.rows:
                print("no memories stored yet")
            for r in store.rows:
                print(f"  [{r.get('kind','?'):10s}] hits={r.get('hits',0):<3d} "
                      f"last_seen={r.get('last_seen','?')[:10]}  {r['text']}")
                if r.get("cue"):
                    print(f"  {'':12s} cue: {r['cue']}")
                print(f"  {'':12s} id={r.get('id','?')}")
            print(f"\n{len(store.rows)} memor{'y' if len(store.rows) == 1 else 'ies'}")
        return

    facts, vecs = load_kb()
    bm25 = build_bm25(facts)
    ce = load_reranker()

    memctx, mem, session_id = None, None, None
    if args.memory:
        mem = _import_memory()
        profile = mem.load_profile()
        memctx = MemoryCtx(store=mem.MemoryStore(
            embed, relate_fn=lambda old, new: mem.relate(old, new, summary_chat)),
            profile=profile, summary="")
        session_id = uuid.uuid4().hex[:8]
        print(f"[memory] on — {len(memctx.store.rows)} stored, "
              f"profile.md {'loaded' if profile else 'absent'}, session {session_id}")

    check_on = FACT_CHECK and fact_check.available()
    if check_on:
        print("[fact-check] on (claim-gated external: opencode; set FACT_CHECK=0 to stream all locally)")
    elif FACT_CHECK:
        print("[fact-check] off (no OpenCode key — streaming locally)")

    try:
        from chat_session import ChatSession
    except ImportError:  # pragma: no cover - supports `import rag.camus_rag`
        from rag.chat_session import ChatSession
    # stream_checked=False: the CLI prints checked replies whole (today's output shape);
    # the web server streams them with the default.
    session = ChatSession(facts, vecs, bm25=bm25, ce=ce, memctx=memctx, mem=mem,
                          session_id=session_id, check_on=check_on,
                          debug=args.debug, stream_checked=False)
    print("\nCamus is here. Type and press enter; /help for commands; Ctrl-C to leave.\n")

    # Printing policy lives here, not in ChatSession: plain replies stream token by
    # token behind a "camus: " prefix, checked replies print whole, once.
    printed = {"streaming": False}

    def emit(name, value):
        if name == "attempt":
            printed["streaming"] = False
        elif name == "token":
            if not printed["streaming"]:
                printed["streaming"] = True
                print("camus: ", end="", flush=True)
            print(value, end="", flush=True)
        elif name == "done":
            if printed["streaming"]:
                print("\n")
            else:
                print(f"camus: {value}\n")
        elif name == "command":
            print(value + "\n")
        elif name == "error":
            print(f"[error] {value}\n")

    try:
        while True:
            user = input("you: ").strip()
            if not user: continue
            session.send(user, emit)
    except (KeyboardInterrupt, EOFError):
        print("\nUntil next time.")
        session.end()

if __name__ == "__main__":
    main()
