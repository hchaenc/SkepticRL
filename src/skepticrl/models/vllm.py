"""Chat client for vLLM's OpenAI-compatible chat completions endpoint."""

import json
from http.client import HTTPConnection, HTTPException, HTTPSConnection, IncompleteRead
from ipaddress import ip_address
from math import isfinite
from threading import Lock
from time import sleep
from urllib.parse import urlsplit

from ..agents.protocol import ENABLE_THINKING, TEMPERATURE
from .base import BackendError, Completion


def _loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def _decode(body: bytes, expected_model: str | None = None) -> Completion:
    try:
        data = json.loads(body)
    except (ValueError, RecursionError):
        raise BackendError("vLLM returned invalid JSON") from None

    if expected_model and (not isinstance(data, dict) or data.get("model") != expected_model):
        raise BackendError("vLLM completion model differs from the requested model")
    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise BackendError("Expected one vLLM completion choice")
    message = choices[0].get("message")
    reason = choices[0].get("finish_reason")
    if reason == "error":
        raise BackendError("vLLM reported a generation error")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise BackendError("Missing vLLM assistant message")
    if not isinstance(reason, str) or not reason:
        raise BackendError("Missing vLLM finish_reason")

    usage = data.get("usage")
    if not isinstance(usage, dict) or any(
        type(usage.get(key)) is not int or usage[key] < 0
        for key in ("prompt_tokens", "completion_tokens")
    ):
        raise BackendError("Missing or invalid vLLM token usage")
    # Keep absent or malformed tool calls intact. The agent grades those as
    # model behavior, whereas a broken response envelope is a backend fault.
    return Completion(message, usage["prompt_tokens"], usage["completion_tokens"], reason)


class VLLMBackend:
    """Share a configuration across workers. Include /v1 in the base URL.

    Set compatible=True to omit vLLM template options and the sampling seed.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        timeout: float = 120,
        retries: int = 2,
        api_key: str | None = None,
        compatible: bool = False,
        verify_model: bool = False,
        enable_thinking: bool = ENABLE_THINKING,
        temperature: float = TEMPERATURE,
        top_p: float = 1.0,
    ):
        try:
            url = urlsplit(base_url)
            port = url.port
        except ValueError:
            raise ValueError("Invalid vLLM base URL") from None
        if (
            url.scheme not in ("http", "https")
            or not url.hostname
            or port == 0
            or url.username is not None
            or url.query
            or url.fragment
            or not base_url.isascii()
            or any(not ch.isprintable() or ch.isspace() for ch in base_url)
        ):
            raise ValueError("Use an HTTP(S) base URL without credentials, query or fragment")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("A vLLM model name is required")
        if type(timeout) not in (float, int) or not isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        if type(retries) is not int or retries < 0:
            raise ValueError("retries must be a nonnegative integer")
        if type(temperature) not in (float, int) or not isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if type(top_p) not in (float, int) or not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if type(enable_thinking) is not bool:
            raise ValueError("enable_thinking must be a boolean")
        if compatible and enable_thinking:
            raise ValueError("Compatible mode cannot set enable_thinking")
        if api_key is not None:
            if not api_key or not api_key.isascii() or not api_key.isprintable():
                raise ValueError("Invalid API key")
            if url.scheme == "http" and not _loopback(url.hostname):
                raise ValueError("An API key requires HTTPS outside localhost or loopback")

        self._host = url.hostname
        self._https = url.scheme == "https"
        self._port = port or (443 if self._https else 80)
        self._path = url.path.rstrip("/")
        self._verify_model = verify_model
        self._verified = False
        self._check_lock = Lock()
        self._api_key = api_key
        self.model = model
        self.timeout = timeout
        self.retries = retries
        self.compatible = compatible
        self.enable_thinking = enable_thinking
        self.temperature = temperature
        self.top_p = top_p
        self._stats_lock = Lock()
        self._attempts = {"attempts": 0, "failures": 0, "timeouts": 0}

    def _record_attempt(self, *, failed=False, timeout=False):
        with self._stats_lock:
            self._attempts["attempts"] += 1
            self._attempts["failures"] += int(failed)
            self._attempts["timeouts"] += int(timeout)

    def request_stats(self):
        """Client attempts including retries. A failed model check also ends an attempt."""
        with self._stats_lock:
            return self._attempts.copy()

    def _request(self, method: str, path: str, payload: bytes | None = None) -> tuple[int, bytes]:
        # http.client never follows redirects. Use a fresh connection per
        # attempt so concurrent requests cannot share headers or response state.
        headers = {"Content-Type": "application/json"}
        if self._api_key is not None:
            headers["Authorization"] = f"Bearer {self._api_key}"
        connect = HTTPSConnection if self._https else HTTPConnection
        conn = connect(self._host, self._port, timeout=self.timeout)
        try:
            conn.request(method, self._path + path, body=payload, headers=headers)
            with conn.getresponse() as response:
                return response.status, response.read() if response.status == 200 else b""
        finally:
            conn.close()

    def _post(self, payload: bytes) -> tuple[int, bytes]:
        return self._request("POST", "/chat/completions", payload)

    def _check_model(self):
        # Lazy so completed runs and offline replays never contact a server. The
        # launcher separately checks the revision, which /models does not expose.
        with self._check_lock:
            if self._verified:
                return
            status, body = self._request("GET", "/models")
            if status != 200:
                raise BackendError(f"vLLM model check returned HTTP {status}")
            data = json.loads(body)
            models = data.get("data") if isinstance(data, dict) else None
            if not isinstance(models, list) or not any(
                isinstance(m, dict) and m.get("id") == self.model for m in models
            ):
                raise BackendError(f"Expected {self.model} on this tunnel. Check the vLLM server")
            self._verified = True

    def generate(
        self, messages: list[dict], tools: list[dict], *, max_tokens: int, seed: int
    ) -> Completion:
        if type(max_tokens) is not int or max_tokens <= 0 or type(seed) is not int:
            raise ValueError("Expected a positive integer max_tokens and an integer seed")
        request = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if self.temperature > 0:
            request["top_p"] = self.top_p
        if not self.compatible:
            request.update(
                seed=seed, chat_template_kwargs={"enable_thinking": self.enable_thinking}
            )
        payload = json.dumps(request, allow_nan=False).encode()

        delay = 0.25
        for attempt in range(self.retries + 1):
            timed_out = False
            try:
                if self._verify_model:
                    self._check_model()
                status, body = self._post(payload)
            except TimeoutError:
                timed_out = True
                failure = "vLLM request timed out"
            except (ConnectionError, IncompleteRead):
                failure = "vLLM connection interrupted"
            except BackendError:
                self._record_attempt(failed=True)
                raise
            except (HTTPException, OSError, ValueError, RecursionError):
                self._record_attempt(failed=True)
                # Server text and exception details can echo credentials or prompts.
                raise BackendError("vLLM transport failed") from None
            else:
                if status == 200:
                    try:
                        reply = _decode(body, self.model if self._verify_model else None)
                    except BackendError:
                        self._record_attempt(failed=True)
                        raise
                    self._record_attempt()
                    return reply
                failure = f"vLLM returned HTTP {status}"
                if status != 429 and not 500 <= status < 600:
                    self._record_attempt(failed=True)
                    raise BackendError(failure)
            self._record_attempt(failed=True, timeout=timed_out)
            if attempt == self.retries:
                raise BackendError(
                    f"{failure} after {attempt + 1} attempts" if attempt else failure
                )
            sleep(delay)
            delay = min(4.0, delay * 2)
