"""SQLAlchemy review-session store: templates, runs, reports; persistence across engine restarts."""
import hashlib

import pytest

from stfig_studio.db.session_store import SessionStore, TemplateExistsError, ard_fingerprints
from stfig_studio.engine.tables_stfig import run_display
from stfig_studio.spec import ARSModificationSpec as S


@pytest.fixture()
def url(tmp_path):
    return f"sqlite:///{(tmp_path / 'sub' / 'sessions.sqlite').as_posix()}"


def test_persistence_across_restart(url, sample_data, sample_ocmq):
    spec = S(template_id="STFIG_OCMQ", ocmq_scope="Broad", control_arm="Placebo")
    res = run_display(spec, sample_data, sample_ocmq)
    st = SessionStore(url)
    st.save_template("broad-30d", spec)
    run = st.record_run(res.ard, spec)
    rep = st.record_report([run["id"]], "html", "r.html", b"<html>x</html>")
    st.dispose()

    st2 = SessionStore(url)  # fresh engine on the same file
    [t] = st2.list_templates()
    assert t["name"] == "broad-30d" and S.model_validate(t["spec"]) == spec
    assert st2.load_spec("broad-30d") == spec
    [r] = st2.list_runs()
    fp = ard_fingerprints(res.ard)
    assert r["id"] == run["id"] and r["display_id"] == res.display_id == fp["display_id"]
    assert r["input_sha256"] == fp["input_sha256"] and len(r["input_sha256"]) == 64
    assert r["input_fingerprints"] == res.ard.to_dict()["input_fingerprints"] and r["input_fingerprints"]
    assert r["ard_sha256"] == fp["ard_sha256"] and r["n_records"] == len(res.ard.records) > 0
    assert r["template_id"] == "STFIG_OCMQ" and r["created_at"].endswith("+00:00")
    [x] = st2.list_reports()
    assert x["id"] == rep["id"] and x["run_ids"] == [run["id"]] and x["format"] == "html"
    assert x["sha256"] == hashlib.sha256(b"<html>x</html>").hexdigest()
    st2.dispose()


def test_fingerprints_are_deterministic_and_input_sensitive(sample_data, sample_ocmq):
    a = run_display(S(template_id="STFIG_AE_OVERVIEW"), sample_data, sample_ocmq)
    b = run_display(S(template_id="STFIG_AE_OVERVIEW"), sample_data, sample_ocmq)
    assert ard_fingerprints(a.ard) == ard_fingerprints(b.ard)
    adae = sample_data["ADAE"].iloc[1:]
    c = run_display(S(template_id="STFIG_AE_OVERVIEW"), {**sample_data, "ADAE": adae}, sample_ocmq)
    assert ard_fingerprints(c.ard)["input_sha256"] != ard_fingerprints(a.ard)["input_sha256"]


def test_templates_unique_validated_and_overwrite(url):
    st = SessionStore(url)
    st.save_template("a", {"template_id": "STFIG_DEMO"})
    with pytest.raises(TemplateExistsError):
        st.save_template("a", {"template_id": "STFIG_AE_OVERVIEW"})
    st.save_template("a", {"template_id": "STFIG_AE_OVERVIEW"}, overwrite=True)
    assert st.get_template("a")["spec"]["template_id"] == "STFIG_AE_OVERVIEW"
    with pytest.raises(ValueError):
        st.save_template("b", {"template_id": "STFIG_DEMO", "pvalue": True})  # extra='forbid'
    with pytest.raises(ValueError):
        st.save_template("  ", {"template_id": "STFIG_DEMO"})
    assert st.get_template("missing") is None and st.delete_template("a") and st.list_templates() == []
    with pytest.raises(ValueError):
        st.record_report([], "pdf", "x.pdf", b"")
    st.dispose()


def test_runs_newest_first_and_limit(url, sample_data, sample_ocmq):
    st = SessionStore(url)
    for tid in ("STFIG_DEMO", "STFIG_AE_OVERVIEW", "STFIG_OCMQ"):
        st.record_run(run_display(S(template_id=tid), sample_data, sample_ocmq).ard)  # spec taken from ARD
    runs = st.list_runs()
    assert [r["template_id"] for r in runs] == ["STFIG_OCMQ", "STFIG_AE_OVERVIEW", "STFIG_DEMO"]
    assert [r["id"] for r in st.list_runs(limit=2)] == [runs[0]["id"], runs[1]["id"]]
    assert st.get_run(runs[-1]["id"])["template_id"] == "STFIG_DEMO"
    st.dispose()
