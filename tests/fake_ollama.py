"""A fake Ollama server for tests, stdlib only.

Runs a real HTTP server on 127.0.0.1 in a background thread so the runner
and CLI tests exercise the real HTTP client code without a real Ollama and
without any network beyond localhost.

Usage:

    with FakeOllama() as fake:
        client = OllamaClient(hosts=[fake.host], ...)
        ...

`fake.host` is "127.0.0.1:<port>". `fail_generate` makes the first N
POST /api/generate calls return HTTP 500, then 200, so retry behaviour
can be tested. `generate_calls`, `tags_calls` and `last_generate_payload`
record what the client sent.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeOllama:
    def __init__(self, models=None, generate_text="fake model output",
                 generate_model=None, fail_generate=0):
        self.models = list(models) if models is not None else [
            "huihui:latest", "qwen2.5-coder:7b",
        ]
        self.generate_text = generate_text
        self.generate_model = generate_model
        self.fail_generate = fail_generate
        self.generate_calls = 0
        self.tags_calls = 0
        self.last_generate_payload = None
        self._server = None
        self._thread = None

    @property
    def host(self):
        return "127.0.0.1:%d" % self._server.server_address[1]

    def __enter__(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send_json(self, status, obj):
                body = json.dumps(obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/api/tags":
                    outer.tags_calls += 1
                    self._send_json(200, {
                        "models": [{"name": name} for name in outer.models],
                    })
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self):
                if self.path == "/api/generate":
                    outer.generate_calls += 1
                    length = int(self.headers.get("Content-Length") or 0)
                    raw = self.rfile.read(length) if length else b""
                    try:
                        outer.last_generate_payload = json.loads(
                            raw.decode("utf-8"))
                    except ValueError:
                        outer.last_generate_payload = None
                    if outer.generate_calls <= outer.fail_generate:
                        self._send_json(500, {"error": "boom"})
                        return
                    payload = outer.last_generate_payload or {}
                    model = outer.generate_model or payload.get("model", "")
                    self._send_json(200, {
                        "model": model,
                        "response": outer.generate_text,
                        "done": True,
                        # 1.5 seconds in nanoseconds, as Ollama reports it.
                        "total_duration": 1500000000,
                    })
                else:
                    self._send_json(404, {"error": "not found"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)
        return False


def dead_host():
    """A 127.0.0.1 host:port with nothing listening on it."""
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return "127.0.0.1:%d" % port
