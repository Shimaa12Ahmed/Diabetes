"""Run live plain-text and tool-calling checks for Groq and Gemini.

The script reports statuses and exception classes only. It never prints model
responses, credentials, request headers, or provider exception text.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AGENT_DIR = PROJECT_ROOT / "Agent"
sys.path.insert(0, str(AGENT_DIR))
load_dotenv(PROJECT_ROOT / ".env")

import llm_config  # noqa: E402


@tool
def report_local_probe(topic: str) -> str:
    """Return a fixed local response for provider function-calling checks."""
    return f"local probe completed for {topic}"


def _safe_failure(exc: Exception) -> str:
    name = type(exc).__name__
    if name in {"AuthenticationError", "PermissionDeniedError", "UnauthorizedError", "AuthError"}:
        return f"FAILED ({name}); check the local key and provider permissions"
    if name in {"BadRequestError", "NotFoundError", "UnprocessableEntityError"}:
        return f"FAILED ({name}); check the configured model and request schema"
    return f"FAILED ({name}); no provider exception text was logged"


def _live_provider_check(label: str, model) -> tuple[bool, bool]:
    try:
        response = model.invoke("Reply with a short connection confirmation.")
        plain_ok = bool(getattr(response, "content", ""))
        print(f"{label} plain invocation: {'PASS' if plain_ok else 'FAILED (empty response)'}")
    except Exception as exc:
        print(f"{label} plain invocation: {_safe_failure(exc)}")
        return False, False

    try:
        bound = model.bind_tools([report_local_probe])
        request = HumanMessage(
            content=(
                "Call report_local_probe exactly once with topic='diabetes-integration-check', "
                "then use its result to provide a brief confirmation."
            )
        )
        tool_request = bound.invoke([request])
        calls = getattr(tool_request, "tool_calls", []) or []
        matching = next((call for call in calls if call.get("name") == "report_local_probe"), None)
        if matching is None:
            print(f"{label} tool calling: FAILED (model returned no requested tool call)")
            return plain_ok, False
        result = report_local_probe.invoke(matching.get("args") or {})
        tool_message = ToolMessage(
            content=json.dumps({"result": result}),
            tool_call_id=matching["id"],
            name="report_local_probe",
        )
        final = model.invoke([request, tool_request, tool_message])
        tool_cycle_ok = bool(getattr(final, "content", ""))
        print(
            f"{label} tool calling: "
            f"{'PASS (tool request, local execution, result returned to model)' if tool_cycle_ok else 'FAILED (empty final response)'}"
        )
        return plain_ok, tool_cycle_ok
    except Exception as exc:
        print(f"{label} tool calling: {_safe_failure(exc)}")
        return plain_ok, False


def main() -> int:
    groq_key = (os.getenv("GROQ_API_KEY") or "").strip()
    gemini_key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
    primary_provider = (os.getenv("PRIMARY_PROVIDER", "groq") or "").strip().lower()
    fallback_provider = (os.getenv("FALLBACK_PROVIDER", "gemini") or "").strip().lower()
    primary_model = (os.getenv("PRIMARY_MODEL") or llm_config.DEFAULT_PRIMARY_MODEL).strip()
    fallback_model = (os.getenv("FALLBACK_MODEL") or llm_config.DEFAULT_FALLBACK_MODEL).strip()
    results: dict[str, tuple[bool, bool]] = {}

    for label, selected_provider, expected_provider, key_present, model_name in (
        ("Groq", primary_provider, "groq", groq_key, primary_model),
        ("Gemini", fallback_provider, "gemini", gemini_key, fallback_model),
    ):
        role = "primary" if expected_provider == "groq" else "fallback"
        if selected_provider != expected_provider:
            print(
                f"{label} {role} live checks: BLOCKED "
                f"({expected_provider} is not selected; configured provider is {selected_provider or 'none'})"
            )
            continue
        if not key_present:
            role = "primary" if expected_provider == "groq" else "fallback"
            print(f"{label} {role} live checks: BLOCKED (key unset in local environment/.env)")
            continue
        try:
            model = llm_config._build_provider(expected_provider, model_name)
        except Exception as exc:
            print(f"{label} initialization: {_safe_failure(exc)}")
            continue
        results[label] = _live_provider_check(label, model)

    if gemini_key and fallback_provider == "gemini":
        try:
            gemini = llm_config._build_provider("gemini", fallback_model)
            failing_primary = RunnableLambda(
                lambda _value: (_ for _ in ()).throw(ConnectionError("simulated transient outage"))
            )
            chained = failing_primary.with_fallbacks(
                [gemini],
                exceptions_to_handle=llm_config.runtime_fallback_exceptions(),
            )
            response = chained.invoke("Reply with a short failover confirmation.")
            passed = bool(getattr(response, "content", ""))
            print(
                "Transient failover (simulated primary connection error -> live Gemini): "
                + ("PASS" if passed else "FAILED (empty response)")
            )
        except Exception as exc:
            print(f"Transient failover (simulated primary error -> Gemini): {_safe_failure(exc)}")
    else:
        reason = (
            "Gemini fallback is not selected"
            if fallback_provider != "gemini"
            else "Gemini key unset; simulated primary failure was not run"
        )
        print(f"Transient failover: BLOCKED ({reason})")

    required = results.get("Groq", (False, False)) + results.get("Gemini", (False, False))
    if len(results) < 2:
        return 2
    return 0 if all(required) else 1


if __name__ == "__main__":
    raise SystemExit(main())
