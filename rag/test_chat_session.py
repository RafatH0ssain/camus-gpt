#!/usr/bin/env python3
"""
test_chat_session.py — unit tests for the shared conversation loop (rag/chat_session.py).

No Ollama, network, GPU or knowledge base is touched: build_turn / iter_chat /
chat_once / _flush_memories are patched or injected.

    .venv/bin/python -m unittest discover -s rag -p "test_*.py"
"""
import os
import sys
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, os.path.join(ROOT, "pipeline")):
    if p not in sys.path:
        sys.path.insert(0, p)

# The eval scripts load .env at import; a stub keeps the tests independent of python-dotenv.
sys.modules.setdefault("dotenv", types.SimpleNamespace(load_dotenv=lambda *a, **k: None))

import camus_rag as cr  # noqa: E402
from chat_session import ChatSession  # noqa: E402

USER = "did you write The Plague?"


def fake_turn():
    """What cr.build_turn returns: a plain object with the attributes send() reads."""
    return types.SimpleNamespace(
        messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": USER}],
        opts={"temperature": 0.7}, task=False, hits=[], memories=[])


def turn_patch():
    return mock.patch.object(cr, "build_turn", side_effect=lambda *a, **k: fake_turn())


def tokens_from(*responses):
    """Fake tokens= kwarg: each call yields the next token list."""
    queue = [list(r) for r in responses]

    def fake_tokens(messages, opts=None):
        return iter(queue.pop(0))

    return fake_tokens


def recorder():
    events = []

    def emit(name, value):
        events.append((name, value))

    return events, emit


class ChatSessionTests(unittest.TestCase):

    @turn_patch()
    def test_plain_turn_streams_and_records(self, turn_mock):
        events, emit = recorder()
        s = ChatSession([], None, check_on=False, tokens=tokens_from(["Hi", " there"]))
        res = s.send(USER, emit)
        self.assertEqual(events, [("attempt", 1), ("token", "Hi"), ("token", " there"),
                                  ("done", "Hi there")])
        self.assertEqual(res, {"kind": "reply", "reply": "Hi there", "corrected": False})
        self.assertEqual(s.history[-1]["content"], "Hi there")
        self.assertEqual(s.n_exchanges, 1)
        self.assertEqual(s.last_turn_info["history_tail"], [])
        self.assertEqual(s.last_turn_info["user"], USER)
        self.assertEqual(s.last_turn_info["reply"], "Hi there")
        turn_mock.assert_called_once()

    def test_retry_emits_attempt_and_final_is_retry(self):
        events, emit = recorder()
        with turn_patch(), mock.patch.object(cr, "FACT_CHECK", True):
            s = ChatSession(
                [], None, check_on=True, tokens=tokens_from(["draft"], ["fixed"]),
                check=lambda u, d, c: {"ok": False, "problem": "wrong town"})
            res = s.send(USER, emit)
        self.assertIn(("status", "checking"), events)
        self.assertIn(("attempt", 2), events)
        self.assertEqual(events, [("attempt", 1), ("token", "draft"),
                                   ("status", "checking"), ("attempt", 2),
                                   ("token", "fixed"), ("done", "fixed")])
        self.assertEqual(res, {"kind": "reply", "reply": "fixed", "corrected": True})
        self.assertEqual(s.history[-1]["content"], "fixed")
        self.assertEqual(s.n_exchanges, 1)

    @turn_patch()
    def test_slash_command_not_in_history(self, turn_mock):
        events, emit = recorder()
        s = ChatSession([], None)
        res = s.send("/help", emit)
        self.assertEqual(res["kind"], "command")
        self.assertIn("Commands:", res["output"])
        self.assertEqual(s.history, [])
        self.assertEqual(s.n_exchanges, 0)
        self.assertTrue(any(name == "command" for name, _ in events))
        turn_mock.assert_not_called()

    def test_generate_error_leaves_history_unchanged(self):
        events, emit = recorder()
        calls = {"n": 0}

        def flaky_tokens(messages, opts=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("ollama down")
            return iter(["ok"])

        with turn_patch():
            s = ChatSession([], None, check_on=False, tokens=flaky_tokens)
            res = s.send(USER, emit)
        self.assertEqual(res, {"kind": "reply", "reply": "", "corrected": False,
                               "error": "ollama down"})
        self.assertEqual(events, [("attempt", 1), ("error", "ollama down")])
        self.assertEqual(s.history, [])
        self.assertEqual(s.n_exchanges, 0)
        self.assertIsNone(s.last_turn_info)

        with turn_patch():
            res2 = s.send(USER, emit)
        self.assertEqual(res2, {"kind": "reply", "reply": "ok", "corrected": False})
        self.assertEqual(s.n_exchanges, 1)
        self.assertEqual(s.history[-1]["content"], "ok")

    def test_end_flushes_once(self):
        mem, memctx = mock.Mock(), mock.Mock()
        with turn_patch(), mock.patch.object(cr, "_flush_memories") as flush_mock:
            s = ChatSession([], None, memctx=memctx, mem=mem, session_id="sess42",
                           check_on=False, tokens=tokens_from(*[["hi"]] * 4))
            for _ in range(4):
                s.send(USER, lambda n, v: None)
            flush_mock.assert_not_called()
            self.assertEqual(s.n_exchanges, 4)

            s.end()
            self.assertEqual(flush_mock.call_count, 1)
            call = flush_mock.call_args
            self.assertEqual(call.args[0], mem)
            self.assertEqual(call.args[1], memctx)
            self.assertEqual(call.args[2], s.pending)
            self.assertEqual(call.args[3], "sess42")
            self.assertEqual(call.args[4], "session end")
            memctx.store.save.assert_called_once()

            s.end()
            self.assertEqual(flush_mock.call_count, 1)
            memctx.store.save.assert_called_once()

    def test_mid_session_flush_every_extract_every(self):
        mem, memctx = mock.Mock(), mock.Mock()
        with turn_patch(), mock.patch.object(cr, "EXTRACT_EVERY", 2), \
                mock.patch.object(cr, "_flush_memories") as flush_mock:
            s = ChatSession([], None, memctx=memctx, mem=mem, session_id="sess42",
                           check_on=False, tokens=tokens_from(["a"], ["b"]))
            s.send(USER, lambda n, v: None)
            flush_mock.assert_not_called()
            self.assertEqual(len(s.pending), 2)

            s.send(USER, lambda n, v: None)
            self.assertEqual(flush_mock.call_count, 1)
            call = flush_mock.call_args
            self.assertEqual(call.args[4], "mid-session flush")
            self.assertEqual(len(call.args[2]), 4)   # flushed the 2 exchanges so far
            self.assertEqual(s.pending, [])

            memctx.store.save.assert_not_called()
            s.end()
            self.assertEqual(flush_mock.call_count, 2)
            self.assertEqual(flush_mock.call_args.args[4], "session end")

    def test_checked_no_stream_uses_chat_once(self):
        events, emit = recorder()
        with turn_patch(), mock.patch.object(cr, "FACT_CHECK", True), \
                mock.patch.object(cr, "iter_chat") as iter_mock, \
                mock.patch.object(cr, "chat_once", return_value="whole reply") as once_mock:
            s = ChatSession([], None, check_on=True, stream_checked=False,
                            check=lambda u, d, c: {"ok": True, "problem": ""})
            res = s.send(USER, emit)
        once_mock.assert_called_once()
        iter_mock.assert_not_called()
        self.assertEqual(res, {"kind": "reply", "reply": "whole reply", "corrected": False})
        self.assertEqual([e for e in events if e[0] == "token"], [])
        self.assertEqual(events[0], ("attempt", 1))
        self.assertEqual(events[-1], ("done", "whole reply"))
        self.assertEqual(s.history[-1]["content"], "whole reply")
        self.assertEqual(s.n_exchanges, 1)


if __name__ == "__main__":
    unittest.main()
