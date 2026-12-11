"""Live smoke test of the local LLM backends through the API (POST /narrative/bound).

Runs the FastAPI app in-process (TestClient) on the bundled CDISC Pilot 01 data against a running
Ollama server, once per backend (native ``/api/chat`` and OpenAI-compatible ``/v1/chat/completions``),
and writes one JSON record per (backend, display) with the narrative source, attempts and the
attribution-check result.  No numbers come from the model: they are rendered from the ARD.

    ollama serve &                       # if not already running
    python scripts/smoke_local_llm.py --model qwen2.5:14b-instruct --out smoke_local_llm.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)
os.environ.setdefault("STFIG_SESSION_DB", f"sqlite:///{(Path(tempfile.mkdtemp()) / 'smoke.sqlite').as_posix()}")

import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from stfig_studio.api import main  # noqa: E402
from stfig_studio.genai.llm_backends import llm_from_env  # noqa: E402

DISPLAYS = [{"template_id": "STFIG_AE_OVERVIEW"}, {"template_id": "STFIG_EDISH"}]


def main_(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("STFIG_LLM_MODEL", "qwen2.5:14b-instruct"))
    ap.add_argument("--base-url", default=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"))
    ap.add_argument("--backends", default="ollama,openai")
    ap.add_argument("--timeout", default="600")
    ap.add_argument("--out", default="smoke_local_llm.json")
    a = ap.parse_args(argv)

    tags = httpx.get(f"{a.base_url.rstrip('/')}/api/tags", timeout=30).json()
    models = [m.get("name") for m in tags.get("models", [])]
    print(f"ollama models: {models}")
    client = TestClient(main.app)
    assert client.post("/datasets/demo", params={"source": "pilot"}).status_code == 200
    records = []
    for backend in a.backends.split(","):
        env = {"STFIG_LLM_BACKEND": backend, "STFIG_LLM_MODEL": a.model, "OLLAMA_BASE_URL": a.base_url,
               "STFIG_LLM_TIMEOUT": a.timeout}
        if backend == "openai":
            env["STFIG_LLM_BASE_URL"] = a.base_url.rstrip("/") + "/v1"
        main.set_llm(llm_from_env(env))
        health = client.get("/health").json()["llm"]
        for spec in DISPLAYS:
            t0 = time.time()
            r = client.post("/narrative/bound", json={"spec": spec})
            j = r.json()
            chk = j.get("attribution_check") or {}
            rec = {"backend": backend, "endpoint": health, "display": spec["template_id"], "http_status": r.status_code,
                   "source": j.get("source"), "attempts": j.get("attempts"), "used_fallback": j.get("used_fallback"),
                   "llm_error": j.get("llm_error"), "attribution_check_ok": chk.get("ok"),
                   "attribution_errors": chk.get("errors"), "n_placeholders": chk.get("n_placeholders"),
                   "n_attribution_fail": chk.get("n_attribution_fail"),
                   "proximity_audit": j.get("proximity_audit"), "membership_audit_passed": (j.get("membership_audit") or {}).get("passed"),
                   "membership_drift_rate": (j.get("membership_audit") or {}).get("drift_rate"),
                   "seconds": round(time.time() - t0, 1), "narrative": j.get("narrative"), "draft": j.get("draft")}
            records.append(rec)
            print(f"[{backend}] {spec['template_id']}: source={rec['source']} attempts={rec['attempts']} "
                  f"check_ok={rec['attribution_check_ok']} proximity={j.get('proximity_audit')} "
                  f"membership_passed={rec['membership_audit_passed']} ({rec['seconds']} s)")
    main.set_llm(None)
    Path(a.out).write_text(json.dumps({"model": a.model, "ollama_models": models, "records": records}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main_())
