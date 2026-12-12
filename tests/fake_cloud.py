"""A fake OpenAI compatible cloud endpoint for tests, stdlib only.

Runs a real HTTP server on 127.0.0.1 in a background thread. Records the
payload and the Authorization header so tests can prove the client sent
the key from the environment and shaped the request right. No traffic
leaves localhost and no real key is used anywhere.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeCloud:
    def __init__(self, text="cloud model output", model=None,
                 fail_first=0, fail_status=500):
        self.text = text
        self.model = model
        self.fail_first = fail_first
        self.fail_status = fail_status
        self.calls = 0
        self.last_payload = None
        self.last_authorization = None
        self.last_path = None
        self._server = None
        self._thread = None

    @property
    def base_url(self):
        return "http://127.0.0.1:%d/v1" % self._server.server_address[1]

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

            def do_POST(self):
                outer.calls += 1
                outer.last_path = self.path
                outer.last_authorization = self.headers.get("Authorization")
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    outer.last_payload = json.loads(raw.decode("utf-8"))
                except ValueError:
                    outer.last_payload = None
                if outer.calls <= outer.fail_first:
                    self._send_json(outer.fail_status, {"error": "boom"})
                    return
                payload = outer.last_payload or {}
                self._send_json(200, {
                    "model": outer.model or payload.get("model", ""),
                    "choices": [{
                        "message": {"role": "assistant",
                                    "content": outer.text},
                    }],
                })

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
