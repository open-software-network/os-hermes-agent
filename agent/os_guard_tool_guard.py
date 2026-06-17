"""OS-Guard Tool Guard runtime integration.

Tool Guard is a detection-only service. Hermes owns local patching,
placeholder storage, final response rehydration, and fail-closed execution.
This module is deliberately not a model-visible tool.
"""

from __future__ import annotations

import copy
import contextvars
import hashlib
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional

logger = logging.getLogger(__name__)

DESTINATION_EXTERNAL_UNTRUSTED = "external_untrusted"
DESTINATION_TRUSTED_USER_CONNECTOR = "trusted_user_connector"
DESTINATION_INTERNAL_TDX = "internal_tdx"
DESTINATION_CLASSES = frozenset({
    DESTINATION_EXTERNAL_UNTRUSTED,
    DESTINATION_TRUSTED_USER_CONNECTOR,
    DESTINATION_INTERNAL_TDX,
})

_PLACEHOLDER_RE = re.compile(r"\[\[OSG\.[A-Z0-9_.-]+\]\]")

_LOCAL_ONLY_TOOLS = frozenset({
    "read_file",
    "search_files",
    "write_file",
    "patch",
    "todo",
    "session_search",
    "clarify",
    "memory",
    "skill_view",
    "skills_list",
    "skill_manage",
    "kanban_show",
    "kanban_list",
    "kanban_complete",
    "kanban_block",
    "kanban_heartbeat",
    "kanban_comment",
    "kanban_create",
    "kanban_link",
    "kanban_unblock",
    "cronjob",
})

_CONNECTOR_TOOLS = frozenset({
    "send_message",
    "ha_list_entities",
    "ha_get_state",
    "ha_list_services",
    "ha_call_service",
})

_EXTERNAL_TOOLS = frozenset({
    "web_search",
    "web_extract",
    "browser_navigate",
    "browser_snapshot",
    "browser_click",
    "browser_type",
    "browser_scroll",
    "browser_back",
    "browser_press",
    "browser_get_images",
    "browser_vision",
    "browser_console",
    "browser_cdp",
    "browser_dialog",
    "terminal",
    "process",
    "execute_code",
    "delegate_task",
    "computer_use",
    "image_generate",
    "vision_analyze",
    "text_to_speech",
})


class ToolGuardError(RuntimeError):
    """Fail-closed Tool Guard integration error."""


@dataclass(frozen=True)
class ToolGuardConfig:
    enabled: bool = False
    base_url: str = "http://127.0.0.1:8080"
    token_env: str = "OS_GUARD_TOKEN"
    caller_identity: str = "hermes-agent"
    timeout_seconds: float = 5.0
    deadline_window_ms: int = 30_000
    fail_closed: bool = True
    analyze_results: bool = True
    result_scope: str = "guarded_calls"
    default_destination_class: str = DESTINATION_EXTERNAL_UNTRUSTED
    destinations: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DestinationDecision:
    enabled: bool
    destination_id: str
    destination_class: str
    analyze_results: bool
    reason: str = ""


@dataclass(frozen=True)
class GuardedToolCall:
    tool_name: str
    args: dict
    middleware_trace: list[dict[str, Any]] = field(default_factory=list)
    block_result: Optional[str] = None
    trace: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ToolGuardTurnState:
    config: ToolGuardConfig
    placeholder_map: dict[str, str] = field(default_factory=dict)
    prepared_calls: dict[str, GuardedToolCall] = field(default_factory=dict)
    guarded_call_ids: set[str] = field(default_factory=set)
    guarded_result_ids: set[str] = field(default_factory=set)
    lock: threading.RLock = field(default_factory=threading.RLock)

    def remember_placeholder(self, placeholder: str, original: str) -> None:
        existing = self.placeholder_map.get(placeholder)
        if existing is not None and existing != original:
            raise ToolGuardError("placeholder maps to conflicting source values")
        self.placeholder_map[placeholder] = original


_TURN_STATE: contextvars.ContextVar[ToolGuardTurnState | None] = contextvars.ContextVar(
    "hermes_os_guard_tool_guard_state",
    default=None,
)


def load_config(config: Optional[Mapping[str, Any]] = None) -> ToolGuardConfig:
    if config is None:
        try:
            from hermes_cli.config import load_config_readonly
            config = load_config_readonly()
        except Exception:
            config = {}

    security = config.get("security", {}) if isinstance(config, Mapping) else {}
    if not isinstance(security, Mapping):
        security = {}
    os_guard = security.get("os_guard", {})
    if not isinstance(os_guard, Mapping):
        os_guard = {}
    raw = os_guard.get("tool_guard", {})
    if not isinstance(raw, Mapping):
        raw = {}

    default_class = _destination_class(
        raw.get("default_destination_class"),
        DESTINATION_EXTERNAL_UNTRUSTED,
    )
    return ToolGuardConfig(
        enabled=_as_bool(raw.get("enabled"), False),
        base_url=str(raw.get("base_url") or "http://127.0.0.1:8080").rstrip("/"),
        token_env=str(raw.get("token_env") or "OS_GUARD_TOKEN"),
        caller_identity=str(raw.get("caller_identity") or "hermes-agent"),
        timeout_seconds=max(0.1, _as_float(raw.get("timeout_seconds"), 5.0)),
        deadline_window_ms=max(1, _as_int(raw.get("deadline_window_ms"), 30_000)),
        fail_closed=_as_bool(raw.get("fail_closed"), True),
        analyze_results=_as_bool(raw.get("analyze_results"), True),
        result_scope=str(raw.get("result_scope") or "guarded_calls"),
        default_destination_class=default_class,
        destinations=raw.get("destinations") if isinstance(raw.get("destinations"), Mapping) else {},
    )


def begin_turn(config: Optional[Mapping[str, Any]] = None) -> ToolGuardTurnState:
    state = ToolGuardTurnState(config=load_config(config))
    _TURN_STATE.set(state)
    return state


def current_state() -> ToolGuardTurnState | None:
    return _TURN_STATE.get()


def clear_turn() -> None:
    state = current_state()
    if state is not None:
        with state.lock:
            state.placeholder_map.clear()
            state.prepared_calls.clear()
            state.guarded_call_ids.clear()
            state.guarded_result_ids.clear()
    _TURN_STATE.set(None)


def is_enabled() -> bool:
    state = current_state()
    return bool(state and state.config.enabled)


def destination_for_tool(tool_name: str, config: ToolGuardConfig | None = None) -> DestinationDecision:
    cfg = config or (current_state().config if current_state() else load_config())
    override = cfg.destinations.get(tool_name) if isinstance(cfg.destinations, Mapping) else None
    if override is not None:
        return _destination_from_override(tool_name, override, cfg)

    if tool_name in _LOCAL_ONLY_TOOLS:
        return DestinationDecision(
            enabled=False,
            destination_id=f"local:{tool_name}",
            destination_class=DESTINATION_INTERNAL_TDX,
            analyze_results=False,
            reason="local_only",
        )
    if tool_name in _CONNECTOR_TOOLS:
        return DestinationDecision(
            enabled=True,
            destination_id=f"connector:{tool_name}",
            destination_class=DESTINATION_TRUSTED_USER_CONNECTOR,
            analyze_results=cfg.analyze_results,
            reason="trusted_connector",
        )
    if tool_name in _EXTERNAL_TOOLS or tool_name.startswith("mcp"):
        return DestinationDecision(
            enabled=True,
            destination_id=f"tool:{tool_name}",
            destination_class=cfg.default_destination_class,
            analyze_results=cfg.analyze_results,
            reason="external_tool",
        )
    return DestinationDecision(
        enabled=True,
        destination_id=f"plugin:{tool_name}",
        destination_class=cfg.default_destination_class,
        analyze_results=cfg.analyze_results,
        reason="unknown_plugin_tool",
    )


def get_prepared_call(tool_call_id: str | None) -> GuardedToolCall | None:
    if not tool_call_id:
        return None
    state = current_state()
    if state is None:
        return None
    with state.lock:
        return state.prepared_calls.get(tool_call_id)


def remember_prepared_call(tool_call_id: str | None, prepared: GuardedToolCall) -> None:
    if not tool_call_id:
        return
    state = current_state()
    if state is None:
        return
    with state.lock:
        state.prepared_calls[tool_call_id] = prepared


def prepare_assistant_tool_calls(agent: Any, assistant_message: Any, effective_task_id: str) -> None:
    """Apply request middleware and Tool Guard before transcript persistence."""
    state = current_state()
    if state is None or not state.config.enabled:
        return
    for tool_call in getattr(assistant_message, "tool_calls", None) or []:
        function = getattr(tool_call, "function", None)
        tool_name = getattr(function, "name", "") if function is not None else ""
        tool_call_id = getattr(tool_call, "id", "") or ""
        try:
            args = json.loads(getattr(function, "arguments", "{}") or "{}")
        except Exception:
            continue
        if not isinstance(args, dict):
            args = {}
        try:
            from hermes_cli.middleware import apply_tool_request_middleware

            mw_result = apply_tool_request_middleware(
                tool_name,
                args,
                task_id=effective_task_id or "",
                session_id=getattr(agent, "session_id", "") or "",
                tool_call_id=tool_call_id,
                turn_id=getattr(agent, "_current_turn_id", "") or "",
                api_request_id=getattr(agent, "_current_api_request_id", "") or "",
            )
            effective_args = mw_result.payload if isinstance(mw_result.payload, dict) else args
            middleware_trace = list(mw_result.trace)
        except Exception as exc:
            logger.debug("tool_request middleware error before Tool Guard: %s", exc)
            effective_args = args
            middleware_trace = []

        prepared = guard_tool_call(
            tool_name,
            effective_args,
            task_id=effective_task_id,
            session_id=getattr(agent, "session_id", "") or "",
            tool_call_id=tool_call_id,
            turn_id=getattr(agent, "_current_turn_id", "") or "",
            api_request_id=getattr(agent, "_current_api_request_id", "") or "",
            middleware_trace=middleware_trace,
        )
        remember_prepared_call(tool_call_id, prepared)
        safe_args = prepared.args if prepared.block_result is None else {"os_guard_blocked": True}
        try:
            function.arguments = json.dumps(safe_args, ensure_ascii=False)
        except Exception:
            pass


def guard_tool_call(
    tool_name: str,
    args: dict,
    *,
    task_id: str = "",
    session_id: str = "",
    tool_call_id: str = "",
    turn_id: str = "",
    api_request_id: str = "",
    middleware_trace: Optional[list[dict[str, Any]]] = None,
) -> GuardedToolCall:
    if not isinstance(args, dict):
        args = {}
    state = current_state()
    if state is None or not state.config.enabled:
        return GuardedToolCall(tool_name=tool_name, args=args, middleware_trace=list(middleware_trace or []))

    decision = destination_for_tool(tool_name, state.config)
    if not decision.enabled:
        return GuardedToolCall(tool_name=tool_name, args=args, middleware_trace=list(middleware_trace or []))

    trace = [_trace_entry("call", decision, status="skipped")]
    try:
        request = _call_request(
            state.config,
            tool_name=tool_name,
            args=args,
            destination=decision,
            task_id=task_id,
            session_id=session_id,
            tool_call_id=tool_call_id,
            turn_id=turn_id,
            api_request_id=api_request_id,
        )
        analysis = _post_json(state.config, "/v1/tool-guard/calls", request)
        patched = apply_redaction_plan(args, analysis, state)
        with state.lock:
            state.guarded_call_ids.add(tool_call_id or f"{tool_name}:{id(args)}")
        trace = [_trace_entry("call", decision, status="ok", analysis=analysis)]
        return GuardedToolCall(
            tool_name=tool_name,
            args=patched if isinstance(patched, dict) else args,
            middleware_trace=list(middleware_trace or []) + trace,
            trace=trace,
        )
    except Exception as exc:
        message = f"OS-Guard blocked {tool_name}: {exc}"
        trace = [_trace_entry("call", decision, status="error", error=str(exc))]
        logger.warning("OS-Guard call analysis failed for %s: %s", tool_name, exc)
        block_result = json.dumps({"error": message, "status": "blocked"}, ensure_ascii=False)
        if state.config.fail_closed:
            return GuardedToolCall(
                tool_name=tool_name,
                args={},
                middleware_trace=list(middleware_trace or []) + trace,
                block_result=block_result,
                trace=trace,
            )
        return GuardedToolCall(tool_name=tool_name, args=args, middleware_trace=list(middleware_trace or []) + trace, trace=trace)


def guard_tool_result(
    tool_name: str,
    args: dict,
    result: Any,
    *,
    task_id: str = "",
    session_id: str = "",
    tool_call_id: str = "",
    turn_id: str = "",
    api_request_id: str = "",
) -> Any:
    state = current_state()
    if state is None or not state.config.enabled or not state.config.analyze_results:
        return result
    if tool_call_id:
        with state.lock:
            if tool_call_id in state.guarded_result_ids:
                return result

    decision = destination_for_tool(tool_name, state.config)
    if not decision.enabled or not decision.analyze_results:
        return result
    if state.config.result_scope == "guarded_calls":
        call_key = tool_call_id or f"{tool_name}:{id(args)}"
        with state.lock:
            if call_key not in state.guarded_call_ids:
                return result

    jsonable_result = _jsonable(result)
    try:
        request = _result_request(
            state.config,
            result=jsonable_result,
            destination=decision,
            task_id=task_id,
            session_id=session_id,
            tool_call_id=tool_call_id,
            turn_id=turn_id,
            api_request_id=api_request_id,
        )
        analysis = _post_json(state.config, "/v1/tool-guard/results", request)
        patched = apply_redaction_plan(jsonable_result, analysis, state)
        if tool_call_id:
            with state.lock:
                state.guarded_result_ids.add(tool_call_id)
        return _coerce_result_shape(result, patched)
    except Exception as exc:
        logger.warning("OS-Guard result analysis failed for %s: %s", tool_name, exc)
        if state.config.fail_closed:
            return json.dumps({
                "error": f"OS-Guard blocked tool result for {tool_name}: {exc}",
                "status": "blocked",
            }, ensure_ascii=False)
        return result


def rehydrate_final_text(text: str) -> str:
    state = current_state()
    if state is None or not state.config.enabled or not isinstance(text, str):
        return text
    placeholders = set(_PLACEHOLDER_RE.findall(text))
    if not placeholders:
        return text
    with state.lock:
        missing = sorted(ph for ph in placeholders if ph not in state.placeholder_map)
        if missing:
            if state.config.fail_closed:
                raise ToolGuardError("final response contains unknown OS-Guard placeholders")
            return text
        for placeholder, original in state.placeholder_map.items():
            text = text.replace(placeholder, original)
    return text


def has_placeholders() -> bool:
    state = current_state()
    return bool(state and state.placeholder_map)


def apply_redaction_plan(value: Any, analysis: Mapping[str, Any], state: ToolGuardTurnState) -> Any:
    _validate_analysis(analysis)
    patched = copy.deepcopy(value)
    operations = analysis.get("redaction_plan", {}).get("operations", [])
    for group in _operation_groups(operations):
        for operation in sorted(group, key=lambda item: item["range"]["start"], reverse=True):
            patched = _apply_operation(patched, operation, state)
    return patched


def _apply_operation(value: Any, operation: Mapping[str, Any], state: ToolGuardTurnState) -> Any:
    locator = operation.get("locator")
    if not isinstance(locator, Mapping):
        raise ToolGuardError("redaction operation locator is malformed")
    target = locator.get("target")
    path = locator.get("path") or []
    if target == "value":
        parent, child_key = _resolve_parent(value, path)
        original = value if parent is None else parent[child_key]
        replacement = _replace_text(original, operation, state)
        if parent is None:
            return replacement
        parent[child_key] = replacement
        return value
    if target == "key":
        parent, key = _resolve_key_parent(value, path)
        replacement = _replace_text(key, operation, state)
        if replacement in parent and replacement != key:
            raise ToolGuardError("redacted key would collide with an existing key")
        parent[replacement] = parent.pop(key)
        return value
    raise ToolGuardError(f"unsupported locator target: {target}")


def _replace_text(original: Any, operation: Mapping[str, Any], state: ToolGuardTurnState) -> str:
    text_range = operation.get("range")
    if not isinstance(text_range, Mapping) or text_range.get("unit") != "unicode_codepoint":
        raise ToolGuardError("unsupported range unit")
    text = str(original)
    start = int(text_range.get("start"))
    end = int(text_range.get("end"))
    if start < 0 or end < start or end > len(text):
        raise ToolGuardError("redaction range is outside the target text")
    replacement = operation.get("replacement")
    if not isinstance(replacement, str) or not replacement:
        raise ToolGuardError("redaction operation replacement is malformed")
    original_slice = text[start:end]
    with state.lock:
        state.remember_placeholder(replacement, original_slice)
    return f"{text[:start]}{replacement}{text[end:]}"


def _resolve_parent(value: Any, path: Iterable[Mapping[str, Any]]) -> tuple[Any | None, Any]:
    path_list = list(path)
    if not path_list:
        return None, None
    current = value
    for segment in path_list[:-1]:
        current = _resolve_child(current, segment)
    final = path_list[-1]
    if isinstance(current, list) and final.get("type") == "array_index":
        index = int(final.get("index"))
        return current, index
    if isinstance(current, dict) and final.get("type") == "object_key_sha256":
        return current, _key_for_hash(current, str(final.get("sha256") or ""))
    raise ToolGuardError("locator does not match local payload")


def _resolve_key_parent(value: Any, path: Iterable[Mapping[str, Any]]) -> tuple[dict[str, Any], str]:
    parent, key = _resolve_parent(value, path)
    if not isinstance(parent, dict) or not isinstance(key, str):
        raise ToolGuardError("key locator does not match local payload")
    return parent, key


def _resolve_child(current: Any, segment: Mapping[str, Any]) -> Any:
    if isinstance(current, list) and segment.get("type") == "array_index":
        return current[int(segment.get("index"))]
    if isinstance(current, dict) and segment.get("type") == "object_key_sha256":
        return current[_key_for_hash(current, str(segment.get("sha256") or ""))]
    raise ToolGuardError("locator does not match local payload")


def _key_for_hash(value: Mapping[str, Any], expected_hash: str) -> str:
    for key in value:
        if hashlib.sha256(str(key).encode("utf-8")).hexdigest() == expected_hash:
            return key
    raise ToolGuardError("hashed key segment not found in local payload")


def _operation_groups(operations: list[Mapping[str, Any]]) -> list[list[Mapping[str, Any]]]:
    groups: list[list[Mapping[str, Any]]] = []
    by_locator: dict[str, list[Mapping[str, Any]]] = {}
    for operation in operations:
        key = json.dumps(operation.get("locator"), sort_keys=True, ensure_ascii=False)
        by_locator.setdefault(key, []).append(operation)
    groups.extend(by_locator.values())
    return groups


def _validate_analysis(analysis: Mapping[str, Any]) -> None:
    if not isinstance(analysis, Mapping):
        raise ToolGuardError("analysis response is not an object")
    if not isinstance(analysis.get("findings"), list):
        raise ToolGuardError("analysis response missing findings")
    plan = analysis.get("redaction_plan")
    if not isinstance(plan, Mapping) or not isinstance(plan.get("operations"), list):
        raise ToolGuardError("analysis response missing redaction operations")


def _post_json(config: ToolGuardConfig, path: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"content-type": "application/json", "accept": "application/json"}
    token = _bearer_token(config)
    if token:
        headers["authorization"] = f"Bearer {token}"
    request = urllib.request.Request(
        f"{config.base_url.rstrip('/')}{path}",
        data=body,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=config.timeout_seconds) as response:
            if response.status != 200:
                raise ToolGuardError(f"unexpected HTTP status {response.status}")
            raw = response.read()
    except urllib.error.HTTPError as exc:
        raise ToolGuardError(f"HTTP {exc.code}") from exc
    except TimeoutError as exc:
        raise ToolGuardError("request timed out") from exc
    except urllib.error.URLError as exc:
        raise ToolGuardError(f"connection failed: {exc.reason}") from exc
    try:
        decoded = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ToolGuardError("analysis response is not valid JSON") from exc
    _validate_analysis(decoded)
    return decoded


def _call_request(
    config: ToolGuardConfig,
    *,
    tool_name: str,
    args: Mapping[str, Any],
    destination: DestinationDecision,
    task_id: str,
    session_id: str,
    tool_call_id: str,
    turn_id: str,
    api_request_id: str,
) -> dict[str, Any]:
    return {
        "caller_identity": config.caller_identity,
        "agent_turn_id": turn_id or task_id or session_id or "turn",
        "tool_call_id": tool_call_id or "",
        "tool_name": tool_name,
        "destination_id": destination.destination_id,
        "destination_class": destination.destination_class,
        "arguments": _jsonable(args),
        "deadline_ms": _deadline_ms(config),
        "policy_context": _policy_context(session_id, task_id, api_request_id),
    }


def _result_request(
    config: ToolGuardConfig,
    *,
    result: Any,
    destination: DestinationDecision,
    task_id: str,
    session_id: str,
    tool_call_id: str,
    turn_id: str,
    api_request_id: str,
) -> dict[str, Any]:
    return {
        "caller_identity": config.caller_identity,
        "agent_turn_id": turn_id or task_id or session_id or "turn",
        "tool_call_id": tool_call_id or "",
        "destination_id": destination.destination_id,
        "destination_class": destination.destination_class,
        "result": _jsonable(result),
        "deadline_ms": _deadline_ms(config),
        "policy_context": _policy_context(session_id, task_id, api_request_id),
    }


def _deadline_ms(config: ToolGuardConfig) -> int:
    return int(time.time() * 1000) + int(config.deadline_window_ms)


def _bearer_token(config: ToolGuardConfig) -> str:
    key = (config.token_env or "").strip()
    if not key:
        return ""
    return os.getenv(key, "").strip()


def _policy_context(session_id: str, task_id: str, api_request_id: str) -> dict[str, str]:
    return {
        "session_id": session_id or "",
        "task_id": task_id or "",
        "trace_id": api_request_id or "",
    }


def _trace_entry(
    phase: str,
    decision: DestinationDecision,
    *,
    status: str,
    analysis: Optional[Mapping[str, Any]] = None,
    error: str = "",
) -> dict[str, Any]:
    entry = {
        "source": "os_guard_tool_guard",
        "phase": phase,
        "status": status,
        "destination_id": decision.destination_id,
        "destination_class": decision.destination_class,
    }
    if analysis:
        entry.update({
            "request_id": analysis.get("request_id", ""),
            "canonical_request_hash": analysis.get("canonical_request_hash", ""),
            "finding_count": len(analysis.get("findings") or []),
            "operation_count": len((analysis.get("redaction_plan") or {}).get("operations") or []),
            "advisory_count": len(analysis.get("advisories") or []),
        })
    if error:
        entry["error"] = error
    return entry


def _destination_from_override(tool_name: str, override: Any, config: ToolGuardConfig) -> DestinationDecision:
    if isinstance(override, str):
        if override in {"off", "skip", "disabled"}:
            return DestinationDecision(False, f"local:{tool_name}", DESTINATION_INTERNAL_TDX, False, "override_disabled")
        return DestinationDecision(
            True,
            f"tool:{tool_name}",
            _destination_class(override, config.default_destination_class),
            config.analyze_results,
            "override_class",
        )
    if isinstance(override, Mapping):
        enabled = _as_bool(override.get("enabled"), True)
        destination_class = _destination_class(override.get("destination_class") or override.get("class"), config.default_destination_class)
        destination_id = str(override.get("destination_id") or override.get("id") or f"tool:{tool_name}")
        analyze_results = _as_bool(override.get("analyze_results"), config.analyze_results)
        return DestinationDecision(enabled, destination_id, destination_class, analyze_results, "override")
    return DestinationDecision(True, f"tool:{tool_name}", config.default_destination_class, config.analyze_results, "override_default")


def _destination_class(value: Any, default: str) -> str:
    text = str(value or default).strip()
    return text if text in DESTINATION_CLASSES else default


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    return default


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(child) for key, child in value.items()}
    try:
        json.dumps(value)
        return value
    except Exception:
        return str(value)


def _coerce_result_shape(original: Any, patched: Any) -> Any:
    if isinstance(original, str) and not isinstance(patched, str):
        return json.dumps(patched, ensure_ascii=False)
    return patched
