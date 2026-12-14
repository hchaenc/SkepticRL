"""Transport tests use fake HTTP connections, including for concurrent calls."""

import json
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from http.client import IncompleteRead
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from skepticrl.models import vllm
from skepticrl.models.base import BackendError, Completion

MESSAGES = [{"role": "user", "content": "How many orders?"}]
TOOLS = [{"type": "function", "function": {"name": "count_orders"}}]
ASSISTANT = {
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "count_orders", "arguments": "{}"},
        }
    ],
}


def envelope(message=ASSISTANT, reason="tool_calls"):
    return {
        "choices": [{"message": message, "finish_reason": reason}],
        "usage": {"prompt_tokens": 40, "completion_tokens": 9},
    }


def connection(status=200, body=None):
    conn = Mock()
    if isinstance(status, Exception):
        conn.getresponse.side_effect = status
    else:
        raw = json.dumps(envelope() if body is None else body).encode()
        response = SimpleNamespace(status=status, read=Mock(return_value=raw))
        conn.getresponse.return_value = nullcontext(response)
    return conn


@pytest.fixture(autouse=True)
def transport(monkeypatch):
    # Patch both constructors. A wrong choice of scheme cannot reach the network.
    mocks = SimpleNamespace(http=Mock(), https=Mock(), sleep=Mock())
    monkeypatch.setattr(vllm, "HTTPConnection", mocks.http)
    monkeypatch.setattr(vllm, "HTTPSConnection", mocks.https)
    monkeypatch.setattr(vllm, "sleep", mocks.sleep)
    return mocks


def backend(**overrides):
    options = {"base_url": "http://localhost:8000/v1/", "model": "fixture"}
    return vllm.VLLMBackend(**{**options, **overrides})


def generate(client, seed=7):
    return client.generate(MESSAGES, TOOLS, max_tokens=32, seed=seed)


def test_request_and_completion_contract(transport):
    conn = transport.http.return_value = connection()
    result = generate(backend(timeout=13))
    assert result == Completion(ASSISTANT, 40, 9, "tool_calls")
    transport.http.assert_called_once_with("localhost", 8000, timeout=13)
    assert conn.request.call_args.args == ("POST", "/v1/chat/completions")
    assert conn.request.call_args.kwargs["headers"] == {"Content-Type": "application/json"}
    assert json.loads(conn.request.call_args.kwargs["body"]) == {
        "model": "fixture",
        "messages": MESSAGES,
        "tools": TOOLS,
        "tool_choice": "auto",
        "temperature": 0,
        "max_tokens": 32,
        "seed": 7,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": False,
    }
    conn.close.assert_called_once()


def test_thinking_only_changes_the_template_flag(transport):
    conn = transport.http.return_value = connection()
    generate(backend(enable_thinking=True))
    enabled = json.loads(conn.request.call_args.kwargs["body"])
    generate(backend())
    default = json.loads(conn.request.call_args.kwargs["body"])
    assert enabled.pop("chat_template_kwargs") == {"enable_thinking": True}
    assert default.pop("chat_template_kwargs") == {"enable_thinking": False}
    assert enabled == default


def test_compatible_mode_omits_template_options_and_seed(transport):
    conn = transport.https.return_value = connection()
    generate(backend(base_url="https://inference.example/v1", compatible=True))
    request = json.loads(conn.request.call_args.kwargs["body"])
    assert "seed" not in request and "chat_template_kwargs" not in request
    assert request["max_tokens"] == 32 and request["temperature"] == 0
    assert request["tools"] == TOOLS and request["tool_choice"] == "auto"


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]"])
def test_local_plaintext_key(transport, host):
    conn = transport.http.return_value = connection()
    generate(backend(base_url=f"http://{host}/v1", api_key="private"))
    assert conn.request.call_args.kwargs["headers"]["Authorization"] == "Bearer private"


@pytest.mark.parametrize(
    "message",
    [
        {"role": "assistant", "content": "I think the answer is 100."},
        {"role": "assistant", "tool_calls": [{"function": {"arguments": "{"}}]},
        {"role": "assistant", "tool_calls": None},
    ],
)
def test_model_mistakes_are_returned_for_grading(transport, message):
    transport.http.return_value = connection(body=envelope(message, "length"))
    assert generate(backend()) == Completion(message, 40, 9, "length")
    transport.http.assert_called_once()


@pytest.mark.parametrize("failure", [429, 500, 503, TimeoutError(), IncompleteRead(b"")])
def test_retry_with_identical_payload_and_fresh_connection(transport, failure):
    first, second = connection(failure), connection()
    transport.http.side_effect = [first, second]
    assert generate(backend(retries=1)).message == ASSISTANT
    transport.sleep.assert_called_once()
    assert first.request.call_args == second.request.call_args
    first.close.assert_called_once()
    second.close.assert_called_once()


def test_retry_limit_and_transport_details_are_private(transport):
    key = "fixture-token"
    transport.http.side_effect = lambda *a, **kw: connection(TimeoutError(key))
    with pytest.raises(BackendError, match="timed out") as exc:
        generate(backend(api_key=key))
    assert transport.http.call_count == 3 and transport.sleep.call_count == 2
    assert key not in "".join(traceback.format_exception(exc.value))


@pytest.mark.parametrize("status", [301, 307, 308, 400, 401, 403, 404, 422])
def test_no_redirects_no_retries_no_server_text(transport, status):
    conn = transport.https.return_value = connection(status, "private")
    client = backend(base_url="https://inference.example/proxy/v1", api_key="private")
    with pytest.raises(BackendError, match=str(status)) as exc:
        generate(client)
    assert "private" not in str(exc.value)
    transport.https.assert_called_once_with("inference.example", 443, timeout=120)
    transport.http.assert_not_called()
    transport.sleep.assert_not_called()
    assert conn.request.call_args.args[1] == "/proxy/v1/chat/completions"
    assert conn.request.call_args.kwargs["headers"]["Authorization"] == "Bearer private"
    conn.close.assert_called_once()


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"choices": []},
        {"choices": [{}, {}]},
        {"choices": ["private"]},
        envelope({"role": "user"}),
        envelope(reason=None),
        envelope(reason="error"),
        {**envelope(), "usage": None},
        {**envelope(), "usage": {"prompt_tokens": 1}},
        {**envelope(), "usage": {"prompt_tokens": -1, "completion_tokens": 4}},
        {**envelope(), "usage": {"prompt_tokens": 1, "completion_tokens": True}},
        {**envelope(), "usage": {"prompt_tokens": 1.0, "completion_tokens": 4}},
    ],
)
def test_invalid_protocol_is_backend_failure(transport, body):
    transport.http.return_value = connection(body=body)
    with pytest.raises(BackendError) as exc:
        generate(backend())
    assert "private" not in str(exc.value)
    transport.http.assert_called_once()


def test_unreadable_json_is_backend_failure(transport):
    conn = transport.http.return_value = connection()
    conn.getresponse.return_value.enter_result.read.return_value = b"not json"
    with pytest.raises(BackendError, match="JSON"):
        generate(backend())
    conn.close.assert_called_once()


@pytest.mark.parametrize(
    "options",
    [
        {"base_url": "file:///tmp/v1"},
        {"base_url": "https://private@host/v1"},
        {"base_url": "https://host/v1?key=private"},
        {"base_url": "http://host:65536"},
        {"base_url": "http://inference.example/v1", "api_key": "private"},
        {"base_url": "http://localhost.example/v1", "api_key": "private"},
        {"base_url": "http://127.0.0.1.example/v1", "api_key": "private"},
        {"base_url": "http://0.0.0.0/v1", "api_key": "private"},
        {"api_key": "private\r\nInjected: header"},
        {"timeout": 0},
        {"timeout": float("nan")},
        {"retries": -1},
        {"retries": True},
        {"enable_thinking": 1},
        {"enable_thinking": "false"},
        {"enable_thinking": None},
        {"compatible": True, "enable_thinking": True},
        {"model": ""},
    ],
)
def test_invalid_configuration_fails_before_sending(transport, options):
    with pytest.raises(ValueError) as exc:
        backend(**options)
    assert "private" not in str(exc.value)
    transport.http.assert_not_called()
    transport.https.assert_not_called()


def test_concurrent_calls_do_not_share_request_state(transport):
    def connect(*args, **kwargs):
        conn = connection()

        def reply(*args, body, **kwargs):
            seed = json.loads(body)["seed"]
            message = {"role": "assistant", "content": str(seed)}
            conn.getresponse.return_value = connection(
                body=envelope(message)
            ).getresponse.return_value

        conn.request.side_effect = reply
        return conn

    transport.http.side_effect = connect
    shared = backend()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda seed: generate(shared, seed), range(12)))
    assert [result.message["content"] for result in results] == list(map(str, range(12)))
    assert transport.http.call_count == 12


def test_model_verification_is_lazy_and_checks_every_response(transport):
    models = connection(body={"data": [{"id": "fixture"}]})
    good = connection(body={**envelope(), "model": "fixture"})
    wrong = connection(body={**envelope(), "model": "different"})
    transport.http.side_effect = [models, good, wrong]
    client = backend(verify_model=True)
    transport.http.assert_not_called()
    generate(client)
    assert models.request.call_args.args == ("GET", "/v1/models")
    assert good.request.call_args.args == ("POST", "/v1/chat/completions")
    with pytest.raises(BackendError, match="completion model"):
        generate(client)
    assert transport.http.call_count == 3


@pytest.mark.parametrize("body", [{"data": [{"id": "Qwen/Qwen3-4B"}]}, {}, {"data": None}])
def test_wrong_tunnel_fails_before_sending_messages(transport, body):
    conn = connection(body=body)
    transport.http.return_value = conn
    with pytest.raises(BackendError, match="Expected fixture"):
        generate(backend(verify_model=True))
    assert conn.request.call_count == 1 and conn.request.call_args.args == ("GET", "/v1/models")
