#!/usr/bin/env python3
"""
web_chat.py — a stdlib HTTP server and the page behind it, over ChatSession.

One WebChat owns one live session. submit() appends the user line and runs
session.send(text, emit) in a daemon worker thread; emit() turns the
("attempt", "token", "status", "done", "command", "error") stream into
numbered events (SSE at GET /events) plus a growing `partial` reply.

  GET  /          the page (web_chat.html, next to this file)
  GET  /state     {"transcript","busy","partial","last_seq"}
  GET  /events    SSE; one "data: {json}" per event, ": ping" every 15 s
  POST /send      {"text"}; 400 empty/bad json, 413 over 8000 chars, 409 busy
  POST /new       end the session and start a fresh one (409 while busy)

tick() (called every 60 s from main) ends an idle conversation. stdlib only;
`requests` is used solely for the optional ntfy notification in main().
"""
import json
import os
import signal
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

try:
    import camus_rag as cr
except ImportError:  # pragma: no cover - supports `import rag.web_chat`
    from rag import camus_rag as cr

MAX_EVENTS = 2000        # lazy cap: oldest events are dropped past this
MAX_TEXT = 8000          # /send text cap, enforced in the HTTP handler
MAX_BODY = 64 * 1024     # raw request body cap


class WebChat:
    """Session owner + transcript + event stream. See module docstring.

    All state changes and event appends happen under self.cond and call
    notify_all(); event seq numbers start at 1 and increase by one
    (last_seq is 0 while there are no events).
    """

    def __init__(self, make_session, notify=None, idle_seconds=1800,
                 clock=time.monotonic):
        self.make_session = make_session
        self.notify = notify
        self.idle_seconds = idle_seconds
        self.clock = clock
        self.cond = threading.Condition()
        self.session = make_session()
        self.transcript = []    # {"role","text","corrected"?} lines
        self.events = []        # {"seq","name","value"}
        self.busy = False
        self.partial = ""       # in-progress reply text while busy
        self._seq = 0           # newest event seq; last_seq = 0 when none
        self._corrected = False  # attempt >= 2 seen for the reply in flight
        self.last_activity = clock()

    # ── events ──────────────────────────────────────────────────────────────
    def _append_event(self, name, value):
        """Append one event. Caller must hold self.cond."""
        self._seq += 1
        self.events.append({"seq": self._seq, "name": name, "value": value})
        if len(self.events) > MAX_EVENTS:
            del self.events[:-MAX_EVENTS]   # lazy cap: drop oldest
        self.cond.notify_all()

    def events_since(self, seq, timeout):
        """Block until an event newer than `seq` exists, or `timeout` passes."""
        deadline = time.monotonic() + timeout
        with self.cond:
            while True:
                newer = [e for e in self.events if e["seq"] > seq]
                if newer:
                    return newer
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return []
                self.cond.wait(remaining)

    def state(self):
        with self.cond:
            return {"transcript": list(self.transcript), "busy": self.busy,
                    "partial": self.partial, "last_seq": self._seq}

    # ── turns ───────────────────────────────────────────────────────────────
    def submit(self, text):
        """Queue one user turn. Returns (http_status, body)."""
        text = (text or "").strip()
        if not text:
            return 400, {"error": "empty"}
        with self.cond:
            if self.busy:
                return 409, {"error": "still replying"}
            self.transcript.append({"role": "user", "text": text})
            self.busy = True
            self.partial = ""
            self._corrected = False
            self.last_activity = self.clock()
            session = self.session
            threading.Thread(target=self._run, args=(session, text),
                             daemon=True).start()
            return 202, {"ok": True}

    def _make_emit(self):
        """emit(name, value) for one send: maintains partial + appends events."""
        def emit(name, value):
            with self.cond:
                if name == "attempt":
                    self.partial = ""
                    try:
                        attempt = int(value)
                    except (TypeError, ValueError):
                        attempt = 1
                    if attempt >= 2:
                        self._corrected = True
                elif name == "token":
                    self.partial += str(value)
                self._append_event(name, value)
        return emit

    def _run(self, session, text):
        """Worker: run one send, record the result, go idle. Never raises."""
        reply_text = None
        try:
            result = session.send(text, self._make_emit())
            with self.cond:
                kind = result.get("kind") if isinstance(result, dict) else None
                if kind == "command":
                    self.transcript.append({"role": "system",
                                            "text": str(result.get("output", ""))})
                elif kind == "reply" and result.get("error"):
                    self.transcript.append(
                        {"role": "system", "text": "error: " + str(result["error"])})
                elif kind == "reply":
                    corrected = bool(result.get("corrected")) or self._corrected
                    reply_text = str(result.get("reply") or "")
                    self.transcript.append(
                        {"role": "camus", "text": reply_text,
                         "corrected": corrected})
                else:
                    self.transcript.append(
                        {"role": "system", "text": "error: bad session result"})
        except Exception as e:
            with self.cond:
                self.transcript.append({"role": "system", "text": f"error: {e}"})
        finally:
            with self.cond:
                self.busy = False
                self.partial = ""
                self.last_activity = self.clock()
                self._append_event("idle", None)
            if reply_text is not None and self.notify is not None:
                try:
                    self.notify(reply_text)
                except Exception as e:
                    print(e)   # notify failures are logged and ignored

    def new_chat(self):
        """End the session and start a fresh one. Returns (status, body)."""
        with self.cond:
            if self.busy:
                return 409, {"error": "still replying"}
            old = self._reset()
        self._end(old, "session end")
        return 200, {"ok": True}

    def _reset(self):
        """Swap in a fresh session and clear the transcript. Caller holds self.cond;
        returns the old session, which the caller ends outside the lock: the memory
        flush can take minutes on a slow machine and must not freeze /state or SSE."""
        old = self.session
        self.session = self.make_session()
        self.transcript = []
        self._append_event("reset", None)
        return old

    @staticmethod
    def _end(session, reason):
        try:
            session.end(reason)
        except Exception as e:
            print(e)

    def tick(self):
        """End an idle conversation; idempotent no-op while busy or empty."""
        with self.cond:
            if self.busy or not self.transcript:
                return
            if self.clock() - self.last_activity < self.idle_seconds:
                return
            old = self._reset()
        self._end(old, "idle timeout")


class _Handler(BaseHTTPRequestHandler):
    """JSON everywhere except GET / (the page) and GET /events (SSE)."""

    def log_message(self, *args):
        pass   # silence the per-request access log

    @property
    def app(self):
        return self.server.app

    def _send(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status, obj):
        self._send(status, "application/json", json.dumps(obj).encode("utf-8"))

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            page = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "web_chat.html")
            try:
                with open(page, "rb") as fh:
                    body = fh.read()
            except OSError as e:
                self._json(500, {"error": str(e)})
                return
            self._send(200, "text/html; charset=utf-8", body)
        elif parsed.path == "/state":
            self._json(200, self.app.state())
        elif parsed.path == "/events":
            try:
                since = int(parse_qs(parsed.query).get("since", ["0"])[0])
            except (TypeError, ValueError):
                since = 0
            self._events(since)
        else:
            self._json(404, {"error": "not found"})

    def _events(self, since):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        try:
            while True:
                events = self.app.events_since(since, timeout=15)
                if events:
                    for ev in events:
                        self.wfile.write(
                            ("data: " + json.dumps(ev) + "\n\n").encode("utf-8"))
                        since = ev["seq"]
                else:
                    self.wfile.write(b": ping\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return   # client went away

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length > MAX_BODY:
            self.close_connection = True
            self._json(413, {"error": "body too large"})
            return
        raw = self.rfile.read(length) if length else b""
        parsed = urlparse(self.path)
        if parsed.path == "/send":
            try:
                data = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                self._json(400, {"error": "bad json"})
                return
            if not isinstance(data, dict) or not isinstance(data.get("text"), str):
                self._json(400, {"error": "bad json"})
                return
            text = data["text"]
            if len(text) > MAX_TEXT:   # raw text, before submit strips it
                self._json(413, {"error": "text too long"})
                return
            status, body = self.app.submit(text)
            self._json(status, body)
        elif parsed.path == "/new":
            status, body = self.app.new_chat()
            self._json(status, body)
        else:
            self._json(404, {"error": "not found"})


def serve(host, port, app):
    """Bind a ThreadingHTTPServer for `app`; the caller runs serve_forever()."""
    httpd = ThreadingHTTPServer((host, port), _Handler)
    httpd.app = app
    httpd.daemon_threads = True   # SSE handler threads must not block exit
    return httpd


def main():
    host = os.environ.get("CAMUS_WEB_HOST", "127.0.0.1")
    port = int(os.environ.get("CAMUS_WEB_PORT", "8780"))
    idle_seconds = float(os.environ.get("CAMUS_WEB_IDLE_MIN", "30")) * 60.0
    ntfy_url = os.environ.get("NTFY_URL") or None

    # Load KB, reranker and memory once — camus_rag.main() with --memory on.
    facts, vecs = cr.load_kb()
    bm25 = cr.build_bm25(facts)
    ce = cr.load_reranker()
    mem = cr._import_memory()
    profile = mem.load_profile()
    store = mem.MemoryStore(cr.embed, relate_fn=lambda old, new: mem.relate(old, new, cr.summary_chat))
    print(f"[memory] on — {len(store.rows)} stored, "
          f"profile.md {'loaded' if profile else 'absent'}, "
          f"session {uuid.uuid4().hex[:8]}")

    check_on = cr.FACT_CHECK and cr.fact_check.available()
    if check_on:
        print("[fact-check] on (claim-gated external: opencode; set FACT_CHECK=0 to "
              "stream all locally)")
    elif cr.FACT_CHECK:
        print("[fact-check] off (no OpenCode key — streaming locally)")

    try:
        from chat_session import ChatSession
    except ImportError:  # pragma: no cover - supports `import rag.web_chat`
        from rag.chat_session import ChatSession

    def make_session():
        # Fresh summary + session id per conversation; store and profile are shared.
        memctx = cr.MemoryCtx(store=store, profile=profile, summary="")
        return ChatSession(facts, vecs, bm25=bm25, ce=ce, memctx=memctx, mem=mem,
                           session_id=uuid.uuid4().hex[:8], check_on=check_on,
                           stream_checked=True)

    notify = None
    if ntfy_url:
        import requests

        def notify(reply_text):
            requests.post(ntfy_url,
                          data=("Camus replied: " + reply_text[:120]).encode("utf-8"),
                          headers={"Title": "Camus"}, timeout=10)

    app = WebChat(make_session, notify=notify, idle_seconds=idle_seconds)

    def ticker():
        while True:
            time.sleep(60)
            try:
                app.tick()
            except Exception as e:
                print(e)

    threading.Thread(target=ticker, daemon=True).start()

    def on_term(*_):          # systemd stop/restart: end the session like Ctrl-C
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)

    httpd = serve(host, port, app)
    print(f"[web] serving on http://{host}:{port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nUntil next time.")
    finally:
        try:
            app.session.end("session end")
        except Exception as e:
            print(e)
        httpd.server_close()


if __name__ == "__main__":
    main()
