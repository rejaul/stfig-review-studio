"""LLM backend factory: hosted (Anthropic) and local / air-gapped (Ollama, OpenAI-compatible).

Every backend returns the same callable signature used throughout the package::

    llm(system: str, user: str) -> str

Configuration (environment variables, read by :func:`llm_from_env`)
------------------------------------------------------------------
STFIG_LLM_BACKEND     ``anthropic`` | ``ollama`` | ``openai`` (unset/empty/``none`` -> no LLM)
STFIG_LLM_MODEL       model name (required for every backend), e.g. ``qwen2.5:14b-instruct``
OLLAMA_BASE_URL       Ollama server, default ``http://localhost:11434``
STFIG_LLM_BASE_URL    OpenAI-compatible server (falls back to OLLAMA_BASE_URL); a trailing ``/v1`` is accepted
STFIG_LLM_API_KEY     optional bearer token for the OpenAI-compatible backend
STFIG_LLM_TIMEOUT     request timeout in seconds, default 120 (local models on a shared GPU can be slow)
STFIG_LLM_TEMPERATURE sampling temperature, default 0
STFIG_LLM_MAX_TOKENS  response token cap, default 2000

The local backends speak plain HTTP through ``httpx`` so the studio can run fully offline against a
model served on the reviewer workstation.  Only text goes to the model; numbers in narratives are
still rendered by the engine (see ``bound_narrative``).
"""
from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from typing import Any

import httpx

LLMCallable = Callable[[str, str], str]

BACKENDS = ("anthropic", "ollama", "openai")
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_TIMEOUT_S = 120.0


class LLMBackendError(RuntimeError):
    """Raised when a backend is misconfigured or the server returns an unusable response."""


def _messages(system: str, user: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _tag(fn: LLMCallable, backend: str, model: str, base_url: str | None = None) -> LLMCallable:
    fn.backend = backend  # type: ignore[attr-defined]
    fn.model = model  # type: ignore[attr-defined]
    fn.base_url = base_url  # type: ignore[attr-defined]
    return fn


def _post_json(client: httpx.Client, url: str, payload: dict[str, Any], headers: dict[str, str] | None = None) -> Any:
    try:
        r = client.post(url, json=payload, headers=headers or {})
        r.raise_for_status()
        return r.json()
    except httpx.HTTPStatusError as e:
        raise LLMBackendError(f"{url} returned HTTP {e.response.status_code}: {e.response.text[:300]}") from e
    except httpx.HTTPError as e:
        raise LLMBackendError(f"request to {url} failed: {e!r}") from e
    except ValueError as e:  # invalid JSON body
        raise LLMBackendError(f"{url} returned a non-JSON body") from e


def ollama_llm(model: str, base_url: str = DEFAULT_OLLAMA_URL, *, timeout: float = DEFAULT_TIMEOUT_S,
               temperature: float = 0.0, max_tokens: int = 2000, client: httpx.Client | None = None) -> LLMCallable:
    """Native Ollama chat API: ``POST {base_url}/api/chat`` with ``stream: false``."""
    if not model:
        raise LLMBackendError("STFIG_LLM_MODEL is required for the ollama backend")
    base = base_url.rstrip("/")
    url = f"{base}/api/chat"
    http = client or httpx.Client(timeout=timeout)

    def call(system: str, user: str) -> str:
        data = _post_json(http, url, {"model": model, "messages": _messages(system, user), "stream": False,
                                      "options": {"temperature": temperature, "num_predict": max_tokens}})
        try:
            return str(data["message"]["content"])
        except (KeyError, TypeError) as e:
            raise LLMBackendError(f"unexpected Ollama response shape: {str(data)[:300]}") from e
    return _tag(call, "ollama", model, base)


def _openai_root(base_url: str) -> str:
    base = base_url.rstrip("/")
    return base[:-3] if base.endswith("/v1") else base


def openai_compatible_llm(model: str, base_url: str = DEFAULT_OLLAMA_URL, *, api_key: str | None = None,
                          timeout: float = DEFAULT_TIMEOUT_S, temperature: float = 0.0, max_tokens: int = 2000,
                          client: httpx.Client | None = None) -> LLMCallable:
    """OpenAI-compatible chat completions: ``POST {base_url}/v1/chat/completions``
    (Ollama, vLLM, llama.cpp server, LM Studio, ...)."""
    if not model:
        raise LLMBackendError("STFIG_LLM_MODEL is required for the openai backend")
    base = _openai_root(base_url)
    url = f"{base}/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    http = client or httpx.Client(timeout=timeout)

    def call(system: str, user: str) -> str:
        data = _post_json(http, url, {"model": model, "messages": _messages(system, user), "stream": False,
                                      "temperature": temperature, "max_tokens": max_tokens}, headers)
        try:
            return str(data["choices"][0]["message"]["content"] or "")
        except (KeyError, IndexError, TypeError) as e:
            raise LLMBackendError(f"unexpected chat-completions response shape: {str(data)[:300]}") from e
    return _tag(call, "openai", model, base)


def anthropic_llm(model: str, *, max_tokens: int = 2000, client: Any = None) -> LLMCallable:  # pragma: no cover - SDK
    """Hosted Anthropic Messages API (requires the ``llm`` extra and ``ANTHROPIC_API_KEY``)."""
    if not model:
        raise LLMBackendError("STFIG_LLM_MODEL is required for the anthropic backend")
    if client is None:
        import anthropic
        client = anthropic.Anthropic()

    def call(system: str, user: str) -> str:
        m = client.messages.create(model=model, max_tokens=max_tokens, system=system,
                                   messages=[{"role": "user", "content": user}])
        return "".join(b.text for b in m.content if getattr(b, "type", "") == "text")
    return _tag(call, "anthropic", model)


def make_llm(backend: str | None, *, model: str | None = None, base_url: str | None = None,
             api_key: str | None = None, timeout: float = DEFAULT_TIMEOUT_S, temperature: float = 0.0,
             max_tokens: int = 2000, client: Any = None) -> LLMCallable | None:
    """Build a backend by name; ``None``/``""``/``"none"`` returns ``None`` (offline mode)."""
    b = (backend or "").strip().lower()
    if b in ("", "none", "off"):
        return None
    if b == "anthropic":
        return anthropic_llm(model or "", max_tokens=max_tokens, client=client)
    if b == "ollama":
        return ollama_llm(model or "", base_url or DEFAULT_OLLAMA_URL, timeout=timeout, temperature=temperature,
                          max_tokens=max_tokens, client=client)
    if b in ("openai", "openai-compatible", "openai_compatible"):
        return openai_compatible_llm(model or "", base_url or DEFAULT_OLLAMA_URL, api_key=api_key, timeout=timeout,
                                     temperature=temperature, max_tokens=max_tokens, client=client)
    raise LLMBackendError(f"unknown STFIG_LLM_BACKEND {backend!r}; expected one of {', '.join(BACKENDS)}")


def llm_from_env(env: Mapping[str, str] | None = None, *, client: Any = None) -> LLMCallable | None:
    """Build the backend selected by ``STFIG_LLM_BACKEND`` (see module docstring)."""
    e = os.environ if env is None else env
    backend = (e.get("STFIG_LLM_BACKEND") or "").strip().lower()
    if backend == "openai":
        base = e.get("STFIG_LLM_BASE_URL") or e.get("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_URL
    else:
        base = e.get("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_URL
    return make_llm(backend, model=e.get("STFIG_LLM_MODEL"), base_url=base, api_key=e.get("STFIG_LLM_API_KEY") or None,
                    timeout=float(e.get("STFIG_LLM_TIMEOUT") or DEFAULT_TIMEOUT_S),
                    temperature=float(e.get("STFIG_LLM_TEMPERATURE") or 0.0),
                    max_tokens=int(e.get("STFIG_LLM_MAX_TOKENS") or 2000), client=client)


def describe(llm: LLMCallable | None) -> dict[str, Any]:
    """Non-secret description of a configured callable (for /health)."""
    if llm is None:
        return {"backend": "none"}
    return {"backend": getattr(llm, "backend", "custom"), "model": getattr(llm, "model", None),
            "base_url": getattr(llm, "base_url", None)}
