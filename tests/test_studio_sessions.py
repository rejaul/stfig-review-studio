"""Studio sidebar 'Saved Templates & Audit History': save, load, run history (store from STFIG_SESSION_DB)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

APP = str(Path(__file__).resolve().parents[1] / "src/stfig_studio/ui/studio_app.py")


def test_studio_templates_and_audit_history(pilot_data):
    from streamlit.testing.v1 import AppTest

    from stfig_studio.db.session_store import get_store
    store = get_store()
    n_before = len(store.list_runs())
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    runs = store.list_runs()
    assert len(runs) - n_before == 6 and {r["source"] for r in runs[:6]} == {"studio"}
    assert any("Recent runs" in m.value for m in at.sidebar.markdown)
    assert any(runs[0]["input_sha256"][:12] in m.value for m in at.sidebar.markdown)

    at.text_input(key="tpl_name").input("studio-ocmq").run()
    at.selectbox(key="tpl_pick_6").set_value("3. OCMQ").run()
    next(b for b in at.button if b.label == "Save current spec as template").click().run()
    assert not at.exception and store.get_template("studio-ocmq")["spec"]["template_id"] == "STFIG_OCMQ"
    at.run()  # identical rerun must not duplicate run records
    assert len(store.list_runs()) - n_before == 6

    at.selectbox(key="tpl_load_name").set_value("studio-ocmq").run()
    next(b for b in at.button if b.label == "Load template").click().run()
    assert not at.exception and len(at.tabs) == 1
    next(b for b in at.button if b.label == "Compose report").click().run()
    assert not at.exception
    fmts = [r["format"] for r in store.list_reports(limit=2)]
    assert sorted(fmts) == ["docx", "html"]
