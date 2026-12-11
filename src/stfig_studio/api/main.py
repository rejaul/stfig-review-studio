"""FastAPI backend for stfig-review-studio.

Single-workspace, in-process state (one DuckDB-backed ``AdamStore``); intended for a reviewer
workstation or a container per reviewer.  LLM access is optional: set ``STFIG_LLM_BACKEND`` to ``anthropic`` (+ ``ANTHROPIC_API_KEY``),
``ollama`` (native ``/api/chat`` at ``OLLAMA_BASE_URL``) or ``openai`` (any OpenAI-compatible
``/v1/chat/completions`` server at ``STFIG_LLM_BASE_URL``), plus ``STFIG_LLM_MODEL``; or inject a
callable with ``set_llm``.  Otherwise the offline rule-based planner and template narratives are used.
Executed displays, saved templates and exported reports are persisted in the session store
(``STFIG_SESSION_DB``, default ``sqlite:///data/stfig_sessions.sqlite``).

Endpoints
---------
GET  /health                      liveness
POST /datasets/demo               load bundled data (?source=pilot|sample|synthetic_edish)
POST /datasets/{domain}           upload .xpt/.csv/.parquet; strict ADaM validation
GET  /datasets                    loaded domains, row counts, validation + cross-domain issues
GET  /ocmq                        OCMQ dictionary metadata;  POST /ocmq uploads .xlsx/.json
POST /displays                    execute an ARSModificationSpec -> table + footnotes + ARD
POST /plan                        NL request -> validated spec/report or rejection
POST /narrative/audit             audit text against an ARD (0% drift gate)
POST /narrative/bound             fact-bound narrative (LLM cites fact IDs; template when no LLM)
POST /reports?fmt=docx|html       compose a report from a ReportSpec (recorded in the session store)
GET  /reports                     exported-report history
GET  /templates  POST /templates  saved ARSModificationSpec templates;  GET /templates/{name}
GET  /runs?limit=N                executed-display audit history (newest first)
"""
from __future__ import annotations

import logging
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field, model_validator

from stfig_studio import __version__
from stfig_studio.db.adam_loader import AdamStore, ADaMValidationError, read_adam_file
from stfig_studio.db.session_store import SessionStore, TemplateExistsError, get_store
from stfig_studio.engine.ocmq_mapper import OCMQDictionary, load_dictionary
from stfig_studio.engine.tables_stfig import DisplayError, run_display
from stfig_studio.genai import nl_to_ars as nl
from stfig_studio.genai.bound_narrative import bound_narrative, proximity_audit
from stfig_studio.genai.llm_backends import LLMBackendError, describe, llm_from_env
from stfig_studio.genai.narrative_guard import audit_narrative_against_ard, template_narrative
from stfig_studio.reporting.report_builder import SafetyReport, build_section, to_docx, to_html
from stfig_studio.spec import ARSModificationSpec, ReportSpec

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"

app = FastAPI(title="stfig-review-studio", version=__version__)


log = logging.getLogger("stfig_studio.api")


class _State:
    store: AdamStore = AdamStore()
    ocmq: OCMQDictionary | None = None
    llm: Callable[[str, str], str] | None = None
    llm_error: str | None = None
    sessions: SessionStore | None = None


STATE = _State()


def set_llm(fn: Callable[[str, str], str] | None) -> None:
    STATE.llm = fn
    STATE.llm_error = None


def set_session_store(store: SessionStore | None) -> None:
    """Inject a store (tests); ``None`` reverts to ``get_store()`` (``STFIG_SESSION_DB``)."""
    STATE.sessions = store


def _sessions() -> SessionStore:
    return STATE.sessions if STATE.sessions is not None else get_store()


def _env_llm() -> Callable[[str, str], str] | None:
    """LLM callable selected by ``STFIG_LLM_BACKEND`` (anthropic | ollama | openai); see ``genai.llm_backends``.
    A misconfiguration is logged and reported by ``/health`` instead of breaking app start-up."""
    try:
        return llm_from_env()
    except (LLMBackendError, ValueError, ImportError) as e:
        STATE.llm_error = str(e)
        log.warning("LLM backend disabled: %s", e)
        return None


STATE.llm = _env_llm()


def _data() -> dict:
    return dict(STATE.store.tables)


def _ocmq() -> OCMQDictionary:
    if STATE.ocmq is None:
        official = DATA / "ocmq_dictionary" / "fda_ocmq_v4_1.xlsx"
        STATE.ocmq = load_dictionary(official if official.exists() else DATA / "ocmq_dictionary" / "demo_ocmq_pilot.json")
    return STATE.ocmq


@app.get("/health")
def health() -> dict[str, Any]:
    out: dict[str, Any] = {"status": "ok", "version": __version__, "llm": describe(STATE.llm)}
    if STATE.llm_error:
        out["llm_error"] = STATE.llm_error
    return out


@app.post("/datasets/demo")
def load_demo(source: str = Query("pilot", pattern="^(pilot|sample|synthetic_edish)$")) -> dict[str, Any]:
    STATE.store = AdamStore()
    if source == "pilot":
        for dom in ("ADSL", "ADAE", "ADLB"):
            p = DATA / "cdisc_pilot" / f"{dom.lower()}.csv"
            if not p.exists():
                raise HTTPException(404, f"{p.name} missing; run scripts/fetch_project3_data.py")
            STATE.store.load(p, dom)
    elif source == "sample":
        STATE.store.load(DATA / "cdisc_pilot" / "sample_adsl.csv", "ADSL")
        STATE.store.load(DATA / "cdisc_pilot" / "sample_adae.csv", "ADAE")
    else:
        STATE.store.load(DATA / "synthetic" / "synthetic_adsl_edish.csv", "ADSL")
        STATE.store.load(DATA / "synthetic" / "synthetic_adlb_edish.csv", "ADLB")
    return datasets()


@app.get("/datasets")
def datasets() -> dict[str, Any]:
    return {"domains": {k: len(v) for k, v in STATE.store.tables.items()},
            "validation": {k: r.as_records() for k, r in STATE.store.reports.items()},
            "cross_domain": [i.__dict__ for i in STATE.store.cross_check()] if STATE.store.has("ADSL") else []}


@app.post("/datasets/{domain}")
async def upload_dataset(domain: str, file: UploadFile = File(...)) -> dict[str, Any]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (".xpt", ".csv", ".parquet"):
        raise HTTPException(415, "Upload .xpt, .csv or .parquet")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / f"upload{suffix}"
        p.write_bytes(await file.read())
        df = read_adam_file(p)
    try:
        rep = STATE.store.register(domain, df, strict=True)
    except ADaMValidationError as e:
        raise HTTPException(422, {"message": "ADaM validation failed", "issues": e.report.as_records()}) from e
    return {"domain": domain.upper(), "rows": len(df), "issues": rep.as_records()}


@app.get("/ocmq")
def ocmq_info() -> dict[str, Any]:
    d = _ocmq()
    return {"version": d.version, "source": d.source, "ocmq_names": d.ocmq_names,
            "algorithmic": sorted(d.algorithms), "n_terms": len(d.terms)}


@app.post("/ocmq")
async def upload_ocmq(file: UploadFile = File(...)) -> dict[str, Any]:
    suffix = Path(file.filename or "").suffix.lower()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / f"ocmq{suffix}"
        p.write_bytes(await file.read())
        try:
            STATE.ocmq = load_dictionary(p)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(422, f"Could not parse OCMQ dictionary: {e}") from e
    return ocmq_info()


def _execute(spec: ARSModificationSpec):
    try:
        return run_display(spec, _data(), _ocmq())
    except DisplayError as e:
        raise HTTPException(422, str(e)) from e


def _record(res, spec: ARSModificationSpec) -> dict[str, Any]:
    return _sessions().record_run(res.ard, spec, source="api")


@app.post("/displays")
def display(spec: ARSModificationSpec) -> dict[str, Any]:
    res = _execute(spec)
    run = _record(res, spec)
    return {"display_id": res.display_id, "title": res.title, "footnotes": res.footnotes,
            "table": res.table.fillna("").to_dict(orient="records"), "ard": res.ard.to_dict(),
            "run": {k: run[k] for k in ("id", "input_sha256", "ard_sha256", "n_records", "created_at")}}


class PlanRequest(BaseModel):
    text: str


@app.post("/plan")
def plan(req: PlanRequest) -> dict[str, Any]:
    if not STATE.store.has("ADSL"):
        raise HTTPException(409, "Load ADSL first")
    ctx = nl.build_context(_data(), _ocmq().ocmq_names)
    llm = STATE.llm
    if llm is None:
        nl.set_rule_context(ctx)
        llm = nl.rule_based_llm
    out = nl.plan_request(req.text, llm, ctx)
    return {"planner": "llm" if STATE.llm else "rule-based", **out.model_dump(mode="json", exclude={"raw_response"})}


class AuditRequest(BaseModel):
    text: str
    ard: dict


@app.post("/narrative/audit")
def narrative_audit(req: AuditRequest) -> dict[str, Any]:
    return audit_narrative_against_ard(req.text, req.ard).model_dump()


class BoundNarrativeRequest(BaseModel):
    """Either an ARS spec to execute on the loaded data, or a precomputed ARD (as in ``AuditRequest``)."""
    spec: ARSModificationSpec | None = None
    ard: dict | None = None
    title: str = ""
    max_repairs: int = Field(2, ge=0, le=5)

    @model_validator(mode="after")
    def _one_source(self) -> BoundNarrativeRequest:
        if (self.spec is None) == (self.ard is None):
            raise ValueError("provide exactly one of 'spec' or 'ard'")
        return self


@app.post("/narrative/bound")
def narrative_bound(req: BoundNarrativeRequest) -> dict[str, Any]:
    """Fact-bound narrative: the LLM writes placeholders that cite ARD facts, the engine renders numbers and
    checks arm/category attribution; drafts that fail after ``max_repairs`` fall back to the deterministic
    template.  With no LLM configured the template narrative is returned directly (never an error)."""
    run_id = None
    if req.spec is not None:
        res = _execute(req.spec)
        ard, title = res.ard.to_dict(), req.title or res.title
        run_id = _record(res, req.spec)["id"]
    else:
        ard, title = req.ard, req.title
    llm, llm_error, check, draft, attempts, fallback = STATE.llm, None, None, None, 0, False
    if llm is not None:
        try:
            b = bound_narrative(ard, llm, title=title, max_repairs=req.max_repairs)
            text, draft, attempts, fallback = b.text, b.draft, b.attempts, b.used_fallback
            check = {"ok": b.check.ok, "errors": b.check.errors, "n_placeholders": b.check.n_placeholders,
                     "n_attribution_fail": b.check.n_attribution_fail}
        except (LLMBackendError, ValueError, KeyError, TypeError) as e:  # backend down / malformed reply
            llm_error, fallback = str(e), True
            log.warning("bound narrative LLM call failed; using template: %s", e)
    if llm is None or llm_error is not None:
        text = template_narrative(ard, title)
    source = "llm-fact-bound" if (llm is not None and not fallback) else "template"
    return {"narrative": text, "source": source, "attempts": attempts, "used_fallback": fallback,
            "llm": describe(llm), "llm_error": llm_error, "draft": draft,
            "attribution_check": check,
            "proximity_audit": proximity_audit(text, ard),
            "membership_audit": audit_narrative_against_ard(text, ard).model_dump(),
            "display_id": ard.get("display_id"), "run_id": run_id}


REPORT_MEDIA = {"docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "html": "text/html"}


@app.post("/reports")
def report(spec: ReportSpec, fmt: str = Query("docx", pattern="^(docx|html)$")) -> Response:
    rep = SafetyReport(title=spec.title)
    run_ids = []
    for s in spec.displays:
        res = _execute(s)
        run_ids.append(_record(res, s)["id"])
        rep.sections.append(build_section(res, llm=STATE.llm if spec.include_narratives else None,
                                          auto_narrative=spec.include_narratives))
    content = to_docx(rep) if fmt == "docx" else to_html(rep).encode("utf-8")
    filename = f"safety_review_report.{fmt}"
    entry = _sessions().record_report(run_ids, fmt, filename, content)
    headers = {"X-STFIG-Report-Id": str(entry["id"]), "X-STFIG-Report-SHA256": entry["sha256"]}
    if fmt == "docx":
        headers["Content-Disposition"] = f"attachment; filename={filename}"
    return Response(content, media_type=REPORT_MEDIA[fmt], headers=headers)


@app.get("/reports")
def report_history(limit: int | None = Query(None, ge=1, le=10000)) -> list[dict[str, Any]]:
    return _sessions().list_reports(limit)


class TemplateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    spec: dict
    overwrite: bool = False


@app.get("/templates")
def list_templates() -> list[dict[str, Any]]:
    return _sessions().list_templates()


@app.post("/templates", status_code=201)
def save_template(req: TemplateRequest) -> dict[str, Any]:
    try:
        spec = ARSModificationSpec.model_validate(req.spec)
    except ValueError as e:  # pydantic.ValidationError
        raise HTTPException(422, {"message": "spec is not a valid ARSModificationSpec", "errors": str(e)}) from e
    try:
        return _sessions().save_template(req.name, spec, overwrite=req.overwrite)
    except TemplateExistsError as e:
        raise HTTPException(409, str(e)) from e


@app.get("/templates/{name}")
def get_template(name: str) -> dict[str, Any]:
    t = _sessions().get_template(name)
    if t is None:
        raise HTTPException(404, f"no template named {name!r}")
    return t


@app.get("/runs")
def list_runs(limit: int | None = Query(None, ge=1, le=10000)) -> list[dict[str, Any]]:
    return _sessions().list_runs(limit)
