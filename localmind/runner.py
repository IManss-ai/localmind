"""Ollama client. Standard library only.

Talks to the Ollama HTTP API on the local machine. Tries each configured
host in order and uses the first one that answers /api/tags. Retries a
failed generate call, then raises OllamaError with a plain message instead
of a traceback. The model only drafts text. It never decides anything.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request


class OllamaError(Exception):
    """Ollama is unreachable, returned an error, or timed out."""


class OllamaClient:
    def __init__(self, hosts, timeout_seconds=180, retries=2,
                 retry_backoff_seconds=5.0):
        cleaned = []
        for host in hosts:
            host = host.replace("http://", "").replace("https://", "").rstrip("/")
            if host:
                cleaned.append(host)
        if not cleaned:
            raise ValueError("OllamaClient needs at least one host")
        self.hosts = cleaned
        self.timeout_seconds = timeout_seconds
        self.retries = retries
        self.retry_backoff_seconds = retry_backoff_seconds

    def _request(self, host, method, path, payload=None, timeout=10):
        url = "http://%s%s" % (host, path)
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, headers=headers,
                                         method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read().decode("utf-8")
                try:
                    parsed = json.loads(body)
                except ValueError:
                    parsed = {"raw": body}
                return response.status, parsed
        except urllib.error.HTTPError as err:
            body = err.read().decode("utf-8", "replace")
            try:
                parsed = json.loads(body)
            except ValueError:
                parsed = {"raw": body}
            return err.code, parsed
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            raise OllamaError("could not reach %s: %s" % (url, err))

    def find_host(self, timeout=10):
        """First configured host that answers /api/tags, or None."""
        for host in self.hosts:
            try:
                status, _ = self._request(host, "GET", "/api/tags",
                                          timeout=timeout)
                if status == 200:
                    return host
            except OllamaError:
                continue
        return None

    def list_models(self, host=None):
        """Model names on the reachable host. Raises OllamaError when no
        host answers."""
        host = host or self.find_host()
        if host is None:
            raise OllamaError(
                "no Ollama host answered at %s" % ", ".join(self.hosts)
            )
        status, data = self._request(host, "GET", "/api/tags",
                                     timeout=self.timeout_seconds)
        if status != 200:
            raise OllamaError("Ollama at %s returned HTTP %s" % (host, status))
        return [m.get("name", "") for m in data.get("models", [])]

    def generate(self, model, prompt, temperature=0.2, num_ctx=8192,
                 timeout=None):
        """Run one non-streaming generate call. Returns a dict with the text,
        model, host, and duration in milliseconds. Raises OllamaError after
        all retries are spent."""
        host = self.find_host()
        if host is None:
            raise OllamaError(
                "Ollama is not reachable at any configured host: %s"
                % ", ".join(self.hosts)
            )
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": num_ctx},
        }
        wait = timeout if timeout is not None else self.timeout_seconds
        last_error = None
        for attempt in range(self.retries + 1):
            try:
                status, data = self._request(host, "POST", "/api/generate",
                                             payload=payload, timeout=wait)
            except OllamaError as err:
                last_error = err
                status, data = None, None
            if status == 200:
                total_ns = data.get("total_duration")
                total_ms = total_ns // 1_000_000 if isinstance(total_ns, int) else None
                return {
                    "text": data.get("response", ""),
                    "model": data.get("model", model),
                    "host": host,
                    "total_duration_ms": total_ms,
                    "done": data.get("done", True),
                }
            if status is not None:
                last_error = OllamaError(
                    "Ollama at %s returned HTTP %s: %s"
                    % (host, status, str(data)[:200])
                )
            if attempt < self.retries:
                time.sleep(self.retry_backoff_seconds)
        raise last_error
