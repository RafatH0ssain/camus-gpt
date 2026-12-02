#!/usr/bin/env python3
"""
test_web_chat.py — unit tests for the web server/page over ChatSession (rag/web_chat.py).

No Ollama, network, GPU or knowledge base is touched: sessions are scripted fakes
and the HTTP routes run against a ThreadingHTTPServer on an ephemeral port.

    .venv/bin/python -m unittest discover -s rag -p "test_web_chat.py"
"""
import http.client
import json
import os
import sys
import threading
import time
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

from web_chat import WebChat, serve  # noqa: E402


class FakeSession:
    """Scripted ChatSession stand-in: emits `events`, returns `result`."""

    def __init__(self, events=(), result=None, gate=None):
        self.events = list(events)
        self.result = ({"kind": "reply", "reply": "ok", "corrected": False}
                       if result is None else result)
        self.gate = gate
        self.ends = []
        self.sent = []

    def send(self, text, emit):
        self.sent.append(text)
        if self.gate is not None:
            self.gate.wait(10)   # tests release the gate in finally/addCleanup
        for name, value in self.events:
            emit(name, value)
        return self.result

    def end(self, reason="session end"):
        self.ends.append(reason)


class FakeClock:
    def __init__(self, start=0.0):
        self.t = start

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


def wait_idle(app, timeout=5):
    """Poll app.state()["busy"] until False; returns False on timeout (never hangs)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not app.state()["busy"]:
            return True
        time.sleep(0.01)
    return False


def make_app(events=(), result=None, gate=None, notify=None, clock=None,
             idle_seconds=1800):
    """Build a WebChat over a factory of scripted FakeSessions; returns (app, sessions)."""
    sessions = []

    def make():
        s = FakeSession(events, result, gate)
        sessions.append(s)
        return s

    app = WebChat(make, notify=notify, idle_seconds=idle_seconds,
                  clock=clock if clock is not None else time.monotonic)
    return app, sessions


class WebChatTests(unittest.TestCase):
    def test_submit_then_state_has_reply(self):
        app, _ = make_app(
            events=[("attempt", 1), ("token", "he"), ("token", "llo"), ("done", "hello")],
            result={"kind": "reply", "reply": "hello", "corrected": False})
        self.assertEqual(app.submit("hi"), (202, {"ok": True}))
        self.assertTrue(wait_idle(app), "worker never went idle")
        st = app.state()
        self.assertFalse(st["busy"])
        self.assertEqual(st["partial"], "")
        self.assertEqual(st["transcript"][0], {"role": "user", "text": "hi"})
        self.assertEqual(st["transcript"][-1],
                         {"role": "camus", "text": "hello", "corrected": False})
        # empty text is rejected before any worker starts
        self.assertEqual(app.submit("   "), (400, {"error": "empty"}))

    def test_send_while_busy_returns_409(self):
        gate = threading.Event()
        self.addCleanup(gate.set)
        app, sessions = make_app(
            events=[("attempt", 1), ("token", "x"), ("done", "x")],
            result={"kind": "reply", "reply": "x", "corrected": False},
            gate=gate)
        try:
            self.assertEqual(app.submit("first"), (202, {"ok": True}))
            self.assertTrue(app.state()["busy"])
            self.assertEqual(app.submit("second"), (409, {"error": "still replying"}))
            self.assertEqual(sessions[0].sent, ["first"])  # second never reached the session
        finally:
            gate.set()
        self.assertTrue(wait_idle(app), "worker never went idle")
        self.assertEqual(app.state()["transcript"][-1],
                         {"role": "camus", "text": "x", "corrected": False})

    def test_reply_survives_no_listener(self):
        app, _ = make_app(
            events=[("attempt", 1), ("token", "hi"), ("done", "hi")],
            result={"kind": "reply", "reply": "hi", "corrected": False})
        app.submit("no one is listening")   # never call events_since
        self.assertTrue(wait_idle(app), "worker never went idle")
        st = app.state()
        self.assertEqual(st["transcript"][-1],
                         {"role": "camus", "text": "hi", "corrected": False})
        self.assertGreater(st["last_seq"], 0)
        # events accumulated anyway, even with no SSE client attached
        self.assertTrue(any(e["name"] == "done" for e in app.events_since(0, 0)))

    def test_attempt_two_marks_corrected(self):
        app, _ = make_app(
            events=[("attempt", 1), ("token", "dra"), ("token", "ft"),
                    ("attempt", 2), ("token", "fixed"), ("done", "fixed")],
            result={"kind": "reply", "reply": "fixed", "corrected": True})
        app.submit("check this")
        self.assertTrue(wait_idle(app), "worker never went idle")
        st = app.state()
        self.assertEqual(st["transcript"][-1],
                         {"role": "camus", "text": "fixed", "corrected": True})
        self.assertEqual(st["partial"], "")
        attempts = [e["value"] for e in app.events if e["name"] == "attempt"]
        self.assertEqual(attempts, [1, 2])

    def test_command_output_goes_to_transcript_as_system(self):
        notify = mock.Mock()
        app, _ = make_app(
            events=[("command", "[flag] saved last turn")],
            result={"kind": "command", "output": "[flag] saved last turn"},
            notify=notify)
        app.submit("/flag note")
        self.assertTrue(wait_idle(app), "worker never went idle")
        last = app.state()["transcript"][-1]
        self.assertEqual(last["role"], "system")
        self.assertEqual(last["text"], "[flag] saved last turn")
        notify.assert_not_called()   # commands are not replies

    def test_slow_end_does_not_block_state(self):
        # On a slow machine the memory flush in end() takes minutes; the page must stay live.
        release = threading.Event()
        self.addCleanup(release.set)
        app, sessions = make_app()
        app.submit("hi")
        self.assertTrue(wait_idle(app))
        sessions[0].end = lambda reason="session end": release.wait(10)
        t = threading.Thread(target=app.new_chat, daemon=True)
        t.start()
        time.sleep(0.05)
        got = []
        reader = threading.Thread(target=lambda: got.append(app.state()), daemon=True)
        reader.start()
        reader.join(1)
        self.assertTrue(got, "state() blocked while the old session was ending")
        self.assertEqual(got[0]["transcript"], [])
        release.set()
        t.join(2)

    def test_new_chat_ends_session_and_clears(self):
        gate = threading.Event()
        self.addCleanup(gate.set)
        app, sessions = make_app(
            events=[("attempt", 1), ("token", "x"), ("done", "x")],
            result={"kind": "reply", "reply": "x", "corrected": False},
            gate=gate)
        app.submit("hi")
        try:
            # refused while busy
            self.assertEqual(app.new_chat(), (409, {"error": "still replying"}))
        finally:
            gate.set()
        self.assertTrue(wait_idle(app), "worker never went idle")
        self.assertEqual(app.state()["transcript"][-1]["role"], "camus")

        self.assertEqual(app.new_chat(), (200, {"ok": True}))
        self.assertEqual(sessions[0].ends, ["session end"])
        st = app.state()
        self.assertEqual(st["transcript"], [])
        self.assertFalse(st["busy"])
        self.assertIsNot(sessions[0], app.session)   # fresh session object
        self.assertEqual(app.events[-1]["name"], "reset")

    def test_idle_end_skips_while_busy(self):
        clock = FakeClock()
        gate = threading.Event()
        self.addCleanup(gate.set)
        app, sessions = make_app(
            events=[("attempt", 1), ("token", "x"), ("done", "x")],
            result={"kind": "reply", "reply": "x", "corrected": False},
            gate=gate, clock=clock, idle_seconds=100)
        app.submit("hi")
        clock.advance(1000)                    # far past idle while still busy
        app.tick()
        self.assertEqual(sessions[0].ends, [])  # busy: no end
        gate.set()
        self.assertTrue(wait_idle(app), "worker never went idle")
        clock.advance(100)                     # idle long enough now
        app.tick()
        self.assertEqual(sessions[0].ends, ["idle timeout"])
        app.tick()                             # transcript cleared: no-op
        self.assertEqual(sessions[0].ends, ["idle timeout"])
        self.assertEqual(app.state()["transcript"], [])

    def test_http_routes(self):
        app, _ = make_app(
            events=[("attempt", 1), ("token", "he"), ("token", "llo"), ("done", "hello")],
            result={"kind": "reply", "reply": "hello", "corrected": False})
        httpd = serve("127.0.0.1", 0, app)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)        # LIFO: shutdown runs first
        host, port = httpd.server_address[0], httpd.server_address[1]

        def request(method, path, body=None, timeout=5):
            conn = http.client.HTTPConnection(host, port, timeout=timeout)
            headers = {"Content-Type": "application/json"} if body is not None else {}
            conn.request(method, path, body=body, headers=headers)
            resp = conn.getresponse()
            data = resp.read()
            out = (resp.status, resp.getheader("Content-Type") or "", data)
            conn.close()
            return out

        # GET / -> the page
        status, ctype, data = request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn("<title>Camus</title>", data.decode("utf-8"))

        # unknown path
        status, _, _ = request("GET", "/nope")
        self.assertEqual(status, 404)

        # POST /send -> 202
        status, ctype, data = request("POST", "/send", json.dumps({"text": "hi"}))
        self.assertEqual(status, 202)
        self.assertIn("application/json", ctype)
        self.assertEqual(json.loads(data), {"ok": True})

        # oversize text -> 413 (8000-char cap)
        status, _, _ = request("POST", "/send", json.dumps({"text": "x" * 8001}))
        self.assertEqual(status, 413)

        # raw body over 64 KB -> 413
        status, _, _ = request("POST", "/send", json.dumps({"text": "x" * 70000}))
        self.assertEqual(status, 413)

        # bad JSON -> 400
        status, _, _ = request("POST", "/send", "{not json")
        self.assertEqual(status, 400)

        self.assertTrue(wait_idle(app), "worker never went idle")

        # GET /state -> JSON snapshot
        status, ctype, data = request("GET", "/state")
        self.assertEqual(status, 200)
        self.assertIn("application/json", ctype)
        st = json.loads(data)
        for key in ("transcript", "busy", "partial", "last_seq"):
            self.assertIn(key, st)
        self.assertEqual(st["transcript"][0], {"role": "user", "text": "hi"})
        self.assertEqual(st["transcript"][-1],
                         {"role": "camus", "text": "hello", "corrected": False})

        # GET /events?since=0 -> SSE with at least one data line
        conn = http.client.HTTPConnection(host, port, timeout=3)
        conn.request("GET", "/events?since=0")
        resp = conn.getresponse()
        self.assertEqual(resp.status, 200)
        self.assertIn("text/event-stream", resp.getheader("Content-Type"))
        line = b""
        while True:
            chunk = resp.readline()
            self.assertTrue(chunk, "SSE stream ended before a data line")
            if chunk.startswith(b"data:"):
                line = chunk
                break
        ev = json.loads(line[len(b"data:"):].decode("utf-8"))
        self.assertIn("seq", ev)
        self.assertIn("name", ev)
        conn.close()

        # POST /new -> transcript cleared
        status, _, data = request("POST", "/new")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data), {"ok": True})
        self.assertEqual(app.state()["transcript"], [])

    def test_notify_called_on_done(self):
        notify = mock.Mock()
        app, _ = make_app(
            events=[("attempt", 1), ("token", "he"), ("token", "llo"), ("done", "hello")],
            result={"kind": "reply", "reply": "hello", "corrected": False},
            notify=notify)
        app.submit("hi")
        self.assertTrue(wait_idle(app), "worker never went idle")
        notify.assert_called_once_with("hello")


if __name__ == "__main__":
    unittest.main()
