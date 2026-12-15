#!/usr/bin/env python3
"""
chat_session.py — the shared conversation loop.

One session == one conversation: it owns history, the rolling summary, pending
memory exchanges and last_turn_info, and drives a single turn through
build_turn -> (checked_reply | streaming) -> bookkeeping.

The CLI (camus_rag.main) and the web server both build a ChatSession and pass
an `emit(name, value)` callback; the callback decides how each event is shown
(printing "camus: " + tokens for the CLI, socket messages for the web).
Generation backends are injected (`tokens`, `chat_once`, `check`) but default
to camus_rag's own at call time, so mock.patch.object(camus_rag, ...) works.
"""
try:
    import camus_rag as cr
except ImportError:  # pragma: no cover - supports `import rag.chat_session`
    from rag import camus_rag as cr


class ChatSession:
    """A running conversation. See module docstring.

    Events passed to emit(name, value):
      ("attempt", n)      1 = draft, 2 = fact-check retry
      ("token", t)        streamed text (plain path always; checked path only
                          when stream_checked=True)
      ("status", ...)     "checking" — the draft is being fact-checked
      ("done", reply)     final reply, after history/memory bookkeeping
      ("command", out)    output of a slash command
      ("error", msg)      generation failed; history left untouched
    """

    def __init__(self, facts, vecs, bm25=None, ce=None, memctx=None, mem=None,
                 session_id=None, check_on=False, *, tokens=None, chat_once=None,
                 check=None, debug=False, log=print, stream_checked=True):
        self.facts = facts
        self.vecs = vecs
        self.bm25 = bm25
        self.ce = ce
        self.memctx = memctx
        self.mem = mem
        self.session_id = session_id
        self.check_on = check_on
        self.tokens = tokens
        self.chat_once = chat_once
        self.check = check
        self.debug = debug
        self.log = log
        self.stream_checked = stream_checked

        self.history = []          # prompt window: {"role","content"} pairs
        self.pending = []          # every exchange since the last memory flush
        self.n_exchanges = 0
        self.summary = ""
        self.last_turn_info = None
        self._ended = False

    # ── backends, resolved at call time so callers can patch camus_rag ──────
    def _tokens(self):
        return self.tokens if self.tokens is not None else cr.iter_chat

    def _chat_once(self):
        return self.chat_once if self.chat_once is not None else cr.chat_once

    def send(self, user_msg, emit):
        """Run one user turn. Returns {"kind": "command", "output": ...} or
        {"kind": "reply", "reply": ..., "corrected": bool} (plus "error" when
        generation failed)."""
        handled, cmd_out = cr.handle_slash_command(user_msg, self.last_turn_info,
                                                    memctx=self.memctx)
        if handled:
            emit("command", cmd_out)
            return {"kind": "command", "output": cmd_out}

        try:
            turn = cr.build_turn(user_msg, self.history, self.facts, self.vecs,
                                 bm25=self.bm25, ce=self.ce, debug=self.debug,
                                 memory=self.memctx, summary=self.summary)
            check_meta = {}
            if self.check_on and not turn.task and not cr._is_greeting_msg(user_msg, ""):
                reply = self._checked_reply(turn, user_msg, emit, check_meta)
                corrected = bool(check_meta.get("retried", False))
            else:
                reply = self._stream_plain(turn, emit)
                corrected = False
        except Exception as e:  # generation failed: nothing recorded
            emit("error", str(e))
            return {"kind": "reply", "reply": "", "corrected": False, "error": str(e)}

        self.last_turn_info = {
            "user": user_msg,
            "reply": reply,
            "task": bool(turn.task),
            "hits": [{"type": h.get("type"), "source": h.get("source"),
                      "score": round(float(h.get("score", 0.0)), 4),
                      "text": (h.get("text") or "")[:200]} for h in (turn.hits or [])],
            "memories": [m.get("text", "") for m in (turn.memories or [])],
            "fact_check": check_meta,
            "history_tail": self.history[-4:],   # taken before appending this exchange
        }
        exchange = [{"role": "user", "content": user_msg},
                    {"role": "assistant", "content": reply}]
        self.history += exchange
        self.n_exchanges += 1

        self.history, self.summary = cr.fold_evicted(self.history, self.summary)
        if self.debug and self.summary:
            self.log(f"  [summary] {len(self.summary.split())} words")
        if self.memctx is not None:
            self.pending += exchange
            self.memctx.summary = self.summary
            if self.n_exchanges % cr.EXTRACT_EVERY == 0:
                cr._flush_memories(self.mem, self.memctx, self.pending,
                                   self.session_id, "mid-session flush", log=self.log)
                self.pending = []

        emit("done", reply)
        return {"kind": "reply", "reply": reply, "corrected": corrected}

    def end(self, reason="session end"):
        """Flush pending memories and persist the store. Best effort; a second
        call is a no-op."""
        if self._ended:
            return
        self._ended = True
        cr._flush_memories(self.mem, self.memctx, self.pending, self.session_id,
                           reason, log=self.log)
        if self.memctx is not None:
            try:
                self.memctx.store.save()   # persist hits/last_seen bumps from retrieval
            except Exception as e:
                self.log(f"[memory] save failed ({e})")

    # ── generation paths ────────────────────────────────────────────────────
    def _stream_plain(self, turn, emit):
        emit("attempt", 1)
        parts = []
        for tok in self._tokens()(turn.messages, turn.opts):
            emit("token", tok)
            parts.append(tok)
        return "".join(parts)

    def _checked_reply(self, turn, user_msg, emit, check_meta):
        stream = self.stream_checked
        attempt = 0

        def generate(messages, opts):
            nonlocal attempt
            attempt += 1
            emit("attempt", attempt)
            if stream:
                parts = []
                for tok in self._tokens()(messages, opts):
                    emit("token", tok)
                    parts.append(tok)
                text = "".join(parts)
            else:
                text = self._chat_once()(messages, opts)
            if attempt == 1:
                emit("status", "checking")
            return text

        return cr.checked_reply(turn, user_msg, generate, check=self.check,
                                 meta_out=check_meta)
