"""Cloud fallback client. OpenAI compatible chat completions, stdlib only.

This lane is off by default. The CLI only builds this client when the
config sets cloud.enabled to true. The API key comes from the environment
variable named in the config. The key is read at call time, sent as a
bearer token, and never written to a record, a log, or an error message.

Sending a task here means the input leaves the machine. The queue marks
those records with lane cloud and data_left_server Yes so the record says
plainly what happened.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class CloudError(Exception):
    """Cloud lane is disabled, unconfigured, unreachable, or errored."""


class CloudClient:
    def __init__(self, base_url, model, api_key_env, timeout_seconds=60,
                 retries=1, retry_backoff_seconds=2.0, environ=None):
        if not base_url or not base_url.startswith(("http://", "https://")):
            raise CloudError(
                "cloud base_url must start with http:// or https://")
        if not model:
            raise CloudError("cloud model is not configured")
        if not api_key_env or not _ENV_NAME.match(api_key_env):
            raise CloudError(
                "cloud api_key_env must name an environment variable")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout_seconds = timeout_seconds
        self.retries = retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.environ = os.environ if environ is None else environ

    @property
    def host(self):
        return urllib.parse.urlparse(self.base_url).netloc

    def generate(self, prompt, temperature=0.2, timeout=None):
        """Run one chat completion. Returns text, model, host, duration,
        and lane cloud. Raises CloudError with a plain message."""
        api_key = self.environ.get(self.api_key_env)
        if not api_key:
            raise CloudError(
                "cloud lane needs the %s environment variable set"
                % self.api_key_env)
        url = "%s/chat/completions" % self.base_url
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "stream": False,
        }
        wait = timeout if timeout is not None else self.timeout_seconds
        last_error = None
        for attempt in range(self.retries + 1):
            started = time.monotonic()
            request = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer %s" % api_key,
                },
                method="POST",
            )
            status = None
            data = None
            try:
                with urllib.request.urlopen(request, timeout=wait) as response:
                    status = response.status
                    body = response.read().decode("utf-8")
            except urllib.error.HTTPError as err:
                status = err.code
                body = err.read().decode("utf-8", "replace")
            except (urllib.error.URLError, TimeoutError, OSError) as err:
                last_error = CloudError(
                    "could not reach cloud endpoint %s: %s" % (url, err))
                body = None
            if body is not None:
                try:
                    data = json.loads(body)
                except ValueError:
                    data = {"raw": body}
            if status == 200 and data is not None:
                text = _extract_text(data)
                if text is None:
                    raise CloudError(
                        "cloud endpoint %s returned no message text" % url)
                return {
                    "text": text,
                    "model": data.get("model", self.model),
                    "host": self.host,
                    "total_duration_ms": int(
                        (time.monotonic() - started) * 1000),
                    "done": True,
                    "lane": "cloud",
                }
            if status is not None:
                last_error = CloudError(
                    "cloud endpoint %s returned HTTP %s: %s"
                    % (url, status, str(data)[:200]))
                # Client errors other than rate limiting will not fix
                # themselves on a retry.
                if 400 <= status < 500 and status != 429:
                    raise last_error
            if attempt < self.retries:
                time.sleep(self.retry_backoff_seconds)
        raise last_error


def _extract_text(data):
    choices = data.get("choices") if isinstance(data, dict) else None
    if not choices:
        return None
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [part.get("text", "") for part in content
                 if isinstance(part, dict)]
        return "".join(parts) if parts else None
    return None
