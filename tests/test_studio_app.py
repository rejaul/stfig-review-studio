from pathlib import Path

import pytest

pytest.importorskip("streamlit")


def test_studio_renders_and_composes_report(pilot_data):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "src/stfig_studio/ui/studio_app.py"), default_timeout=180).run()
    assert not at.exception
    assert len(at.tabs) == 6 and len(at.dataframe) == 6
    at.text_input[0].input("Broad OCMQ forest plot for women aged 65 and older").run()
    next(b for b in at.button if b.label == "Plan").click().run()
    assert at.success and not at.exception
    next(b for b in at.button if b.label == "Apply co-pilot spec(s)").click().run()
    assert len(at.tabs) == 1 and not at.exception
    next(b for b in at.button if b.label == "Compose report").click().run()
    assert not at.exception and at.session_state["report_docx"][:2] == b"PK"
