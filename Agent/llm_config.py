"""LLM provider configuration for the Diabetes Risk Assessment Assistant (Member 6)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_PRIMARY_PROVIDER = "groq"
DEFAULT_FALLBACK_PROVIDER = "gemini"
DEFAULT_PRIMARY_MODEL = "openai/gpt-oss-20b"
DEFAULT_FALLBACK_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TIMEOUT = 30.0
DEFAULT_MAX_RETRIES = 2


def _is_truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def _build_groq_llm(
    model: str,
    temperature: float | None = 0.0,
    timeout: float = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
):
    from langchain_groq import ChatGroq

    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY in environment or .env.")
    return ChatGroq(
        model=model,
        api_key=api_key,
        temperature=0.0 if temperature is None else temperature,
        timeout=timeout,
        max_retries=max_retries,
    )


def _build_gemini_llm(
    model: str,
    temperature: float | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
):
    from langchain_google_genai import ChatGoogleGenerativeAI

    api_key = (
        os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or ""
    ).strip()
    if not api_key:
        raise ValueError(
            "Missing GOOGLE_API_KEY (or GEMINI_API_KEY) in environment or .env."
        )

    use_vertexai = _is_truthy(os.getenv("GOOGLE_GENAI_USE_VERTEXAI"))
    project = (os.getenv("GOOGLE_CLOUD_PROJECT") or "").strip() or None

    kwargs: dict[str, Any] = {
        "model": model,
        "api_key": api_key,
        "timeout": timeout,
        "max_retries": max_retries,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if use_vertexai:
        kwargs["vertexai"] = True
        if project:
            kwargs["project"] = project

    return ChatGoogleGenerativeAI(**kwargs)


def _build_provider(
    provider: str,
    model: str,
    temperature: float | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
):
    name = (provider or "").strip().lower()
    if name in {"", "none", "off", "disabled"}:
        return None
    if name == "groq":
        return _build_groq_llm(
            model=model,
            temperature=temperature,
            timeout=timeout,
            max_retries=max_retries,
        )
    if name == "gemini":
        return _build_gemini_llm(
            model=model,
            temperature=temperature,
            timeout=timeout,
            max_retries=max_retries,
        )
    raise ValueError(
        f"Unsupported LLM provider {provider!r}. Supported providers: 'groq', 'gemini', 'none'."
    )


def get_primary_llm(temperature: float | None = None):
    """Build the configured primary chat model (default: Groq)."""
    provider = os.getenv("PRIMARY_PROVIDER", DEFAULT_PRIMARY_PROVIDER)
    model = (os.getenv("PRIMARY_MODEL") or DEFAULT_PRIMARY_MODEL).strip()
    return _build_provider(provider, model, temperature=temperature)


def get_fallback_llm(temperature: float | None = None):
    """Build the configured fallback chat model (default: Gemini), or None if disabled."""
    provider = os.getenv("FALLBACK_PROVIDER", DEFAULT_FALLBACK_PROVIDER)
    model = (os.getenv("FALLBACK_MODEL") or DEFAULT_FALLBACK_MODEL).strip()
    return _build_provider(provider, model, temperature=temperature)


def get_llms(temperature: float | None = None) -> tuple[Any, Any | None]:
    """Return (primary, fallback) for Member 4's LangGraph build_graph().

    A configured primary is never silently replaced when its configuration is
    broken. Set PRIMARY_PROVIDER=none explicitly to start with the fallback.
    The fallback is optional: if it is not configured, the primary still runs
    and a warning explains that runtime failover is unavailable.
    """
    primary_provider = (os.getenv("PRIMARY_PROVIDER", DEFAULT_PRIMARY_PROVIDER) or "").strip().lower()
    try:
        primary = get_primary_llm(temperature=temperature)
    except Exception as exc:
        detail = _missing_key_message(primary_provider)
        if detail is None:
            detail = f"initialization failed ({type(exc).__name__})"
        raise RuntimeError(
            f"Primary provider '{primary_provider}' could not be initialized: {detail}"
        ) from None

    fallback = None
    fallback_error: Exception | None = None
    try:
        fallback = get_fallback_llm(temperature=temperature)
    except Exception as exc:
        fallback_error = exc

    if fallback is None and primary is not None and (os.getenv("FALLBACK_PROVIDER", DEFAULT_FALLBACK_PROVIDER) or "").strip().lower() not in {"", "none", "off", "disabled"}:
        detail = _missing_key_message(os.getenv("FALLBACK_PROVIDER", DEFAULT_FALLBACK_PROVIDER))
        if detail is None:
            detail = f"initialization failed ({type(fallback_error).__name__})"
        print(
            f"[llm_config] Fallback provider is unavailable: {detail}. "
            "The primary remains active; runtime failover is unavailable.",
            file=sys.stderr,
        )

    if primary is not None:
        return primary, fallback

    # The primary can be None only when the user explicitly disabled it.
    if primary_provider in {"", "none", "off", "disabled"} and fallback is not None:
        return fallback, None

    fallback_provider = (os.getenv("FALLBACK_PROVIDER", DEFAULT_FALLBACK_PROVIDER) or "").strip().lower()
    fallback_detail = _missing_key_message(fallback_provider)
    if fallback_detail is None:
        fallback_detail = f"initialization failed ({type(fallback_error).__name__})"
    raise RuntimeError(
        f"No LLM provider could be initialized. Primary provider '{primary_provider}' is disabled; "
        f"fallback provider '{fallback_provider}' is unavailable: {fallback_detail}."
    ) from None


def _missing_key_message(provider: str) -> str | None:
    """Return a safe config message without ever including a credential value."""
    name = (provider or "").strip().lower()
    if name == "groq" and not (os.getenv("GROQ_API_KEY") or "").strip():
        return "GROQ_API_KEY is missing"
    if name == "gemini" and not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip():
        return "GOOGLE_API_KEY (or GEMINI_API_KEY) is missing"
    return None


def runtime_fallback_exceptions() -> tuple[type[BaseException], ...]:
    """Only retry through the other provider for transient service failures.

    Authentication, permission, invalid-model and malformed-request errors are
    deliberately excluded so fallback cannot conceal configuration problems.
    """
    errors: list[type[BaseException]] = [ConnectionError, TimeoutError]
    try:
        import groq

        for name in ("APIConnectionError", "APITimeoutError", "RateLimitError", "InternalServerError"):
            error_type = getattr(groq, name, None)
            if isinstance(error_type, type) and issubclass(error_type, BaseException):
                errors.append(error_type)
    except ImportError:
        pass
    try:
        import httpx

        for name in ("NetworkError", "TimeoutException"):
            error_type = getattr(httpx, name, None)
            if isinstance(error_type, type) and issubclass(error_type, BaseException):
                errors.append(error_type)
    except ImportError:
        pass
    return tuple(dict.fromkeys(errors))


def configured_provider_names() -> tuple[str, str | None]:
    """Return safe provider labels only; never return credential values."""
    primary = (os.getenv("PRIMARY_PROVIDER", DEFAULT_PRIMARY_PROVIDER) or "").strip().lower()
    fallback = (os.getenv("FALLBACK_PROVIDER", DEFAULT_FALLBACK_PROVIDER) or "").strip().lower()
    if primary in {"", "none", "off", "disabled"}:
        primary = fallback
        fallback = ""
    if fallback in {"", "none", "off", "disabled"}:
        fallback = ""
    return primary or "unknown", fallback or None


def tag_provider_runnable(runnable: Any, provider: str) -> Any:
    """Tag response metadata with the provider that actually returned it."""
    from langchain_core.runnables import RunnableLambda

    def annotate(response: Any) -> Any:
        metadata = dict(getattr(response, "response_metadata", {}) or {})
        metadata["diabetes_provider"] = provider
        if hasattr(response, "model_copy"):
            return response.model_copy(update={"response_metadata": metadata})
        if hasattr(response, "response_metadata"):
            response.response_metadata = metadata
        return response

    def invoke(value: Any, config: Any = None) -> Any:
        return annotate(runnable.invoke(value, config=config))

    async def ainvoke(value: Any, config: Any = None) -> Any:
        return annotate(await runnable.ainvoke(value, config=config))

    return RunnableLambda(invoke, afunc=ainvoke)


def get_llm(temperature: float | None = None, tools: list[Any] | None = None):
    """Return a single runnable LLM (with tool binding and fallback if configured)."""
    primary, fallback = get_llms(temperature=temperature)
    if tools:
        runnable = primary.bind_tools(tools)
        if fallback is not None:
            runnable = runnable.with_fallbacks(
                [fallback.bind_tools(tools)],
                exceptions_to_handle=runtime_fallback_exceptions(),
            )
        return runnable
    if fallback is not None:
        return primary.with_fallbacks(
            [fallback], exceptions_to_handle=runtime_fallback_exceptions()
        )
    return primary
