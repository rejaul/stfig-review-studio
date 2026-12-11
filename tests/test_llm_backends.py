"""LLM backend factory: Ollama native, OpenAI-compatible and Anthropic, all with mocked transports (no network)."""
import json
from types import SimpleNamespace

import httpx
import pytest

from stfig_studio.genai import llm_backends as lb


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler), timeout=5)


def test_ollama_native_chat():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"], seen["body"] = str(req.url), json.loads(req.content)
        return httpx.Response(200, json={"model": "m", "message": {"role": "assistant", "content": "hello"}, "done": True})
    llm = lb.ollama_llm("qwen2.5:14b-instruct", "http://gpu-box:11434/", client=_client(handler))
    assert llm("SYS", "USER") == "hello"
    assert seen["url"] == "http://gpu-box:11434/api/chat"
    b = seen["body"]
    assert b["model"] == "qwen2.5:14b-instruct" and b["stream"] is False
    assert b["messages"] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}]
    assert b["options"]["temperature"] == 0.0
    assert lb.describe(llm) == {"backend": "ollama", "model": "qwen2.5:14b-instruct", "base_url": "http://gpu-box:11434"}


@pytest.mark.parametrize("base", ["http://localhost:11434", "http://localhost:11434/v1", "http://localhost:11434/v1/"])
def test_openai_compatible_chat_completions(base):
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"], seen["auth"], seen["body"] = str(req.url), req.headers.get("authorization"), json.loads(req.content)
        return httpx.Response(200, json={"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]})
    llm = lb.openai_compatible_llm("m1", base, api_key="sk-test", client=_client(handler))
    assert llm("S", "U") == "ok"
    assert seen["url"] == "http://localhost:11434/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-test"
    assert seen["body"]["messages"][0] == {"role": "system", "content": "S"} and seen["body"]["stream"] is False


def test_openai_without_key_sends_no_auth_header():
    seen = {}

    def handler(req):
        seen["auth"] = req.headers.get("authorization")
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]})
    assert lb.openai_compatible_llm("m", client=_client(handler))("s", "u") == "x"
    assert seen["auth"] is None


def test_http_errors_and_bad_shapes_raise_backend_error():
    err = _client(lambda r: httpx.Response(500, text="boom"))
    with pytest.raises(lb.LLMBackendError, match="HTTP 500"):
        lb.ollama_llm("m", client=err)("s", "u")
    shape = _client(lambda r: httpx.Response(200, json={"unexpected": True}))
    with pytest.raises(lb.LLMBackendError, match="response shape"):
        lb.openai_compatible_llm("m", client=shape)("s", "u")
    with pytest.raises(lb.LLMBackendError, match="non-JSON"):
        lb.ollama_llm("m", client=_client(lambda r: httpx.Response(200, text="<html>")))("s", "u")

    def down(req):
        raise httpx.ConnectError("refused", request=req)
    with pytest.raises(lb.LLMBackendError, match="failed"):
        lb.ollama_llm("m", client=_client(down))("s", "u")


def test_llm_from_env_routing():
    calls = []

    def handler(req):
        calls.append(str(req.url))
        if req.url.path == "/api/chat":
            return httpx.Response(200, json={"message": {"content": "native"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "compat"}}]})
    c = _client(handler)
    assert lb.llm_from_env({}) is None
    assert lb.llm_from_env({"STFIG_LLM_BACKEND": "none"}) is None
    env = {"STFIG_LLM_BACKEND": "ollama", "STFIG_LLM_MODEL": "m", "OLLAMA_BASE_URL": "http://o:1"}
    assert lb.llm_from_env(env, client=c)("s", "u") == "native"
    env = {"STFIG_LLM_BACKEND": "openai", "STFIG_LLM_MODEL": "m", "OLLAMA_BASE_URL": "http://o:1"}
    assert lb.llm_from_env(env, client=c)("s", "u") == "compat"  # falls back to OLLAMA_BASE_URL
    env["STFIG_LLM_BASE_URL"] = "http://vllm:8000/v1"
    assert lb.llm_from_env(env, client=c)("s", "u") == "compat"
    assert calls == ["http://o:1/api/chat", "http://o:1/v1/chat/completions", "http://vllm:8000/v1/chat/completions"]
    with pytest.raises(lb.LLMBackendError, match="STFIG_LLM_MODEL"):
        lb.llm_from_env({"STFIG_LLM_BACKEND": "ollama"})
    with pytest.raises(lb.LLMBackendError, match="unknown"):
        lb.llm_from_env({"STFIG_LLM_BACKEND": "gpt-local"})


def test_anthropic_backend_with_fake_sdk_client():
    seen = {}

    def create(**kw):
        seen.update(kw)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="A"), SimpleNamespace(type="tool_use"),
                                        SimpleNamespace(type="text", text="B")])
    fake = SimpleNamespace(messages=SimpleNamespace(create=create))
    llm = lb.make_llm("anthropic", model="claude-x", client=fake)
    assert llm("SYS", "USER") == "AB"
    assert seen["system"] == "SYS" and seen["messages"] == [{"role": "user", "content": "USER"}] and seen["model"] == "claude-x"
    assert lb.describe(llm)["backend"] == "anthropic"


def test_env_llm_misconfiguration_does_not_break_api(monkeypatch):
    from stfig_studio.api import main
    monkeypatch.setenv("STFIG_LLM_BACKEND", "ollama")
    monkeypatch.delenv("STFIG_LLM_MODEL", raising=False)
    assert main._env_llm() is None and "STFIG_LLM_MODEL" in main.STATE.llm_error
    main.set_llm(None)
    monkeypatch.setenv("STFIG_LLM_MODEL", "qwen2.5:14b-instruct")
    llm = main._env_llm()
    assert lb.describe(llm)["backend"] == "ollama"  # built lazily; no request is sent until called
