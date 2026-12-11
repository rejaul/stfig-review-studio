"""API: POST /narrative/bound (fake LLM, no LLM, failing LLM) and the session-store endpoints."""
import pytest

from stfig_studio.db.session_store import SessionStore

VALID_DRAFT = ("Any TEAE was reported in [[F4.n]] of [[F4.N]] ([[F4.pct]]%) StudyDrug_High subjects and in [[F3.n]] of "
               "[[F3.N]] ([[F3.pct]]%) Placebo subjects. Serious TEAE occurred in [[F7.n]] of [[F7.N]] ([[F7.pct]]%) "
               "StudyDrug_High subjects and in [[F6.n]] of [[F6.N]] ([[F6.pct]]%) Placebo subjects.")


@pytest.fixture()
def api(tmp_path):
    from fastapi.testclient import TestClient

    from stfig_studio.api import main
    store = SessionStore(f"sqlite:///{(tmp_path / 's.sqlite').as_posix()}")
    main.set_llm(None)
    main.set_session_store(store)
    c = TestClient(main.app)
    assert c.post("/datasets/demo", params={"source": "sample"}).status_code == 200
    yield c, main, store
    main.set_llm(None)
    main.set_session_store(None)
    store.dispose()


def test_bound_narrative_without_llm_returns_template(api):
    c, main, _ = api
    r = c.post("/narrative/bound", json={"spec": {"template_id": "STFIG_AE_OVERVIEW"}})
    assert r.status_code == 200
    j = r.json()
    assert j["source"] == "template" and j["attempts"] == 0 and j["attribution_check"] is None
    assert "deterministic rendering from the ARD" in j["narrative"]
    assert j["membership_audit"]["passed"] and j["llm"] == {"backend": "none"}
    assert j["run_id"] is not None and c.get("/runs").json()[0]["id"] == j["run_id"]


def test_bound_narrative_with_fake_llm(api):
    c, main, _ = api
    calls = []

    def fake(system, user):
        calls.append(user)
        assert "FACT TABLE" in user and "[[F" in system
        return VALID_DRAFT
    main.set_llm(fake)
    j = c.post("/narrative/bound", json={"spec": {"template_id": "STFIG_AE_OVERVIEW"}}).json()
    assert j["source"] == "llm-fact-bound" and j["attempts"] == 1 and not j["used_fallback"] and len(calls) == 1
    assert j["attribution_check"] == {"ok": True, "errors": [], "n_placeholders": 12, "n_attribution_fail": 0}
    assert j["narrative"].startswith("Any TEAE was reported in 3 of 3 (100.0%) StudyDrug_High subjects")
    assert j["draft"] == VALID_DRAFT and j["proximity_audit"]["passed"] and j["membership_audit"]["passed"]


def test_bound_narrative_repairs_then_falls_back_and_accepts_ard(api):
    c, main, _ = api
    ard = c.post("/displays", json={"template_id": "STFIG_AE_OVERVIEW"}).json()["ard"]
    swapped = VALID_DRAFT.replace("[[F4.n]]", "[[F3.n]]", 1)  # Placebo count attached to StudyDrug_High
    main.set_llm(lambda s, u: swapped)
    j = c.post("/narrative/bound", json={"ard": ard, "title": "AE overview", "max_repairs": 1}).json()
    assert j["source"] == "template" and j["used_fallback"] and j["attempts"] == 2
    assert not j["attribution_check"]["ok"] and j["attribution_check"]["n_attribution_fail"] >= 1
    assert j["narrative"].startswith("AE overview. Key results") and j["run_id"] is None


def test_bound_narrative_backend_failure_falls_back(api):
    from stfig_studio.genai.llm_backends import LLMBackendError
    c, main, _ = api

    def down(s, u):
        raise LLMBackendError("connection refused")
    main.set_llm(down)
    j = c.post("/narrative/bound", json={"spec": {"template_id": "STFIG_DEMO"}}).json()
    assert j["source"] == "template" and "connection refused" in j["llm_error"]


def test_bound_narrative_request_validation(api):
    c, _, _ = api
    assert c.post("/narrative/bound", json={}).status_code == 422
    assert c.post("/narrative/bound", json={"spec": {"template_id": "STFIG_DEMO"}, "ard": {}}).status_code == 422
    assert c.post("/narrative/bound", json={"spec": {"template_id": "STFIG_DEMO", "bogus": 1}}).status_code == 422


def test_templates_endpoints(api):
    c, _, store = api
    assert c.get("/templates").json() == []
    r = c.post("/templates", json={"name": "women-30d", "spec": {"template_id": "STFIG_AE_OVERVIEW", "teae_window_days": 30,
                                   "cohort_filters": [{"variable": "SEX", "op": "==", "value": "F"}]}})
    assert r.status_code == 201 and r.json()["spec"]["teae_window_days"] == 30
    assert c.post("/templates", json={"name": "women-30d", "spec": {"template_id": "STFIG_DEMO"}}).status_code == 409
    assert c.post("/templates", json={"name": "women-30d", "spec": {"template_id": "STFIG_DEMO"},
                                      "overwrite": True}).status_code == 201
    assert c.post("/templates", json={"name": "bad", "spec": {"template_id": "STFIG_DEMO", "pvalue": True}}).status_code == 422
    assert c.post("/templates", json={"name": "bad", "spec": {"template_id": "NOPE"}}).status_code == 422
    assert [t["name"] for t in c.get("/templates").json()] == ["women-30d"]
    assert c.get("/templates/women-30d").json()["spec"]["template_id"] == "STFIG_DEMO"
    assert c.get("/templates/missing").status_code == 404
    assert store.load_spec("women-30d").template_id == "STFIG_DEMO"


def test_runs_and_report_history(api):
    c, _, store = api
    d1 = c.post("/displays", json={"template_id": "STFIG_DEMO"}).json()
    d2 = c.post("/displays", json={"template_id": "STFIG_AE_OVERVIEW"}).json()
    assert d2["run"]["id"] > d1["run"]["id"] and len(d2["run"]["ard_sha256"]) == 64
    runs = c.get("/runs").json()
    assert [r["id"] for r in runs] == [d2["run"]["id"], d1["run"]["id"]]
    assert runs[0]["input_sha256"] == d2["run"]["input_sha256"] and runs[0]["display_id"] == d2["display_id"]
    assert len(c.get("/runs", params={"limit": 1}).json()) == 1
    assert c.get("/runs", params={"limit": 0}).status_code == 422
    r = c.post("/reports", params={"fmt": "html"}, json={"displays": [{"template_id": "STFIG_DEMO"}, {"template_id": "STFIG_OCMQ"}]})
    assert r.status_code == 200
    [h] = c.get("/reports").json()
    import hashlib
    assert h["format"] == "html" and h["sha256"] == hashlib.sha256(r.content).hexdigest() == r.headers["x-stfig-report-sha256"]
    assert len(h["run_ids"]) == 2 and c.get("/runs").json()[0]["id"] == max(h["run_ids"])
    r = c.post("/reports", params={"fmt": "docx"}, json={"displays": [{"template_id": "STFIG_DEMO"}]})
    assert r.content[:2] == b"PK" and c.get("/reports").json()[0]["format"] == "docx"


def test_health_reports_llm_backend(api):
    c, main, _ = api
    assert c.get("/health").json()["llm"] == {"backend": "none"}
