import hashlib
import json
from types import SimpleNamespace

import pytest

from agent import os_guard_tool_guard as guard


def _analysis(*operations):
    return {
        "request_id": "req_1",
        "canonical_request_hash": "hash_1",
        "findings": [],
        "advisories": [],
        "redaction_plan": {"operations": list(operations)},
    }


def _key_hash(key):
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _value_op(key, start, end, replacement):
    return {
        "locator": {
            "target": "value",
            "path": [{"type": "object_key_sha256", "sha256": _key_hash(key)}],
        },
        "range": {"unit": "unicode_codepoint", "start": start, "end": end},
        "replacement": replacement,
    }


def _key_op(key, start, end, replacement):
    return {
        "locator": {
            "target": "key",
            "path": [{"type": "object_key_sha256", "sha256": _key_hash(key)}],
        },
        "range": {"unit": "unicode_codepoint", "start": start, "end": end},
        "replacement": replacement,
    }


@pytest.fixture(autouse=True)
def clear_guard_state():
    guard.clear_turn()
    yield
    guard.clear_turn()


def test_config_defaults_and_overrides():
    cfg = guard.load_config({})

    assert cfg.enabled is False
    assert cfg.base_url == "http://127.0.0.1:8080"
    assert cfg.token_env == "OS_GUARD_TOKEN"
    assert cfg.default_destination_class == guard.DESTINATION_EXTERNAL_UNTRUSTED

    cfg = guard.load_config({
        "security": {
            "os_guard": {
                "tool_guard": {
                    "enabled": "yes",
                    "base_url": "https://guard.example/",
                    "token_env": "CUSTOM_TOKEN",
                    "timeout_seconds": "2.5",
                    "deadline_window_ms": "9000",
                    "default_destination_class": "internal_tdx",
                    "destinations": {"web_search": "trusted_user_connector"},
                }
            }
        }
    })

    assert cfg.enabled is True
    assert cfg.base_url == "https://guard.example"
    assert cfg.token_env == "CUSTOM_TOKEN"
    assert cfg.timeout_seconds == 2.5
    assert cfg.deadline_window_ms == 9000
    assert cfg.default_destination_class == guard.DESTINATION_INTERNAL_TDX
    assert cfg.destinations["web_search"] == guard.DESTINATION_TRUSTED_USER_CONNECTOR


def test_destination_policy_defaults_and_overrides():
    cfg = guard.ToolGuardConfig(
        enabled=True,
        destinations={
            "terminal": {"destination_id": "shell", "destination_class": "internal_tdx"},
            "memory": "off",
        },
    )

    assert guard.destination_for_tool("read_file", cfg).enabled is False

    web = guard.destination_for_tool("web_search", cfg)
    assert web.enabled is True
    assert web.destination_class == guard.DESTINATION_EXTERNAL_UNTRUSTED

    terminal = guard.destination_for_tool("terminal", cfg)
    assert terminal.destination_id == "shell"
    assert terminal.destination_class == guard.DESTINATION_INTERNAL_TDX

    memory = guard.destination_for_tool("memory", cfg)
    assert memory.enabled is False


def test_value_key_nested_array_and_unicode_patching():
    state = guard.begin_turn({"security": {"os_guard": {"tool_guard": {"enabled": True}}}})
    payload = {
        "query": "secret data",
        "items": [{"token": "abc123"}],
        "emoji": "a\U0001F642b",
    }
    patched = guard.apply_redaction_plan(
        payload,
        _analysis(
            _value_op("query", 0, 6, "[[OSG.SECRET.1]]"),
            {
                "locator": {
                    "target": "value",
                    "path": [
                        {"type": "object_key_sha256", "sha256": _key_hash("items")},
                        {"type": "array_index", "index": 0},
                        {"type": "object_key_sha256", "sha256": _key_hash("token")},
                    ],
                },
                "range": {"unit": "unicode_codepoint", "start": 3, "end": 6},
                "replacement": "[[OSG.TOKEN.1]]",
            },
            _value_op("emoji", 1, 2, "[[OSG.EMOJI.1]]"),
            _key_op("query", 0, 5, "[[OSG.KEY.1]]"),
        ),
        state,
    )

    assert patched["[[OSG.KEY.1]]"] == "[[OSG.SECRET.1]] data"
    assert patched["items"][0]["token"] == "abc[[OSG.TOKEN.1]]"
    assert patched["emoji"] == "a[[OSG.EMOJI.1]]b"
    assert state.placeholder_map["[[OSG.SECRET.1]]"] == "secret"
    assert state.placeholder_map["[[OSG.TOKEN.1]]"] == "123"
    assert state.placeholder_map["[[OSG.EMOJI.1]]"] == "\U0001F642"
    assert state.placeholder_map["[[OSG.KEY.1]]"] == "query"


def test_placeholder_conflicts_and_key_collisions_fail_closed():
    state = guard.begin_turn({"security": {"os_guard": {"tool_guard": {"enabled": True}}}})
    state.remember_placeholder("[[OSG.X]]", "one")

    with pytest.raises(guard.ToolGuardError):
        state.remember_placeholder("[[OSG.X]]", "two")

    with pytest.raises(guard.ToolGuardError):
        guard.apply_redaction_plan(
            {"secret": 1, "public": 2},
            _analysis(_key_op("secret", 0, 6, "public")),
            state,
        )


def test_final_response_rehydration_and_unknown_placeholder_failure():
    guard.begin_turn({"security": {"os_guard": {"tool_guard": {"enabled": True}}}})
    state = guard.current_state()
    state.remember_placeholder("[[OSG.SECRET.1]]", "secret")

    assert guard.rehydrate_final_text("value [[OSG.SECRET.1]]") == "value secret"
    with pytest.raises(guard.ToolGuardError):
        guard.rehydrate_final_text("value [[OSG.UNKNOWN.1]]")


def test_post_json_auth_body_timeout_and_malformed_response(monkeypatch):
    captured = {}

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return json.dumps(_analysis()).encode("utf-8")

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["auth"] = request.headers.get("Authorization")
        return Response()

    monkeypatch.setenv("OS_GUARD_TOKEN", "token_123")
    monkeypatch.setattr(guard.urllib.request, "urlopen", fake_urlopen)

    cfg = guard.ToolGuardConfig(enabled=True, base_url="https://guard.example", timeout_seconds=1.5)
    assert guard._post_json(cfg, "/v1/tool-guard/calls", {"tool_name": "web_search"})["request_id"] == "req_1"
    assert captured == {
        "url": "https://guard.example/v1/tool-guard/calls",
        "timeout": 1.5,
        "body": {"tool_name": "web_search"},
        "auth": "Bearer token_123",
    }

    def timeout_urlopen(request, timeout):
        raise TimeoutError()

    monkeypatch.setattr(guard.urllib.request, "urlopen", timeout_urlopen)
    with pytest.raises(guard.ToolGuardError):
        guard._post_json(cfg, "/v1/tool-guard/calls", {})

    class MalformedResponse(Response):
        def read(self):
            return b'{"findings":[]}'

    monkeypatch.setattr(guard.urllib.request, "urlopen", lambda request, timeout: MalformedResponse())
    with pytest.raises(guard.ToolGuardError):
        guard._post_json(cfg, "/v1/tool-guard/calls", {})


def test_guard_tool_call_blocks_on_analysis_failure_and_disabled_path(monkeypatch):
    calls = []

    def failing_post(config, path, payload):
        calls.append(payload)
        raise guard.ToolGuardError("service unavailable")

    monkeypatch.setattr(guard, "_post_json", failing_post)
    guard.begin_turn({"security": {"os_guard": {"tool_guard": {"enabled": False}}}})
    prepared = guard.guard_tool_call("web_search", {"query": "secret"}, tool_call_id="call_1")
    assert prepared.args == {"query": "secret"}
    assert prepared.block_result is None
    assert calls == []

    guard.begin_turn({"security": {"os_guard": {"tool_guard": {"enabled": True}}}})
    prepared = guard.guard_tool_call("web_search", {"query": "secret"}, tool_call_id="call_2")
    assert prepared.args == {}
    assert json.loads(prepared.block_result)["status"] == "blocked"
    assert calls


def test_prepare_assistant_tool_calls_redacts_transcript_arguments(monkeypatch):
    def fake_post(config, path, payload):
        assert path == "/v1/tool-guard/calls"
        return _analysis(_value_op("query", 0, 6, "[[OSG.SECRET.1]]"))

    monkeypatch.setattr(guard, "_post_json", fake_post)
    guard.begin_turn({"security": {"os_guard": {"tool_guard": {"enabled": True}}}})
    fn = SimpleNamespace(name="web_search", arguments=json.dumps({"query": "secret data"}))
    tool_call = SimpleNamespace(id="call_1", function=fn)
    message = SimpleNamespace(tool_calls=[tool_call])
    agent = SimpleNamespace(session_id="session", _current_turn_id="turn", _current_api_request_id="api")

    guard.prepare_assistant_tool_calls(agent, message, "task")

    redacted = json.loads(fn.arguments)
    assert redacted == {"query": "[[OSG.SECRET.1]] data"}
    assert guard.get_prepared_call("call_1").args == redacted
