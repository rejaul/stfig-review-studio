import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)  # tests use project-relative data paths

# Isolation: tests never touch data/stfig_sessions.sqlite and never reach a configured LLM server.
_SESSION_TMP = Path(tempfile.mkdtemp(prefix="stfig_sessions_"))
os.environ["STFIG_SESSION_DB"] = f"sqlite:///{(_SESSION_TMP / 'sessions.sqlite').as_posix()}"
for _var in ("STFIG_LLM_BACKEND", "STFIG_LLM_MODEL", "STFIG_LLM_BASE_URL", "STFIG_LLM_API_KEY"):
    os.environ.pop(_var, None)

OFFICIAL_OCMQ = ROOT / "data" / "ocmq_dictionary" / "fda_ocmq_v4_1.xlsx"

from stfig_studio.db.adam_loader import read_adam_file  # noqa: E402
from stfig_studio.engine.ocmq_mapper import load_dictionary  # noqa: E402

PILOT = ROOT / "data" / "cdisc_pilot"


@pytest.fixture(scope="session")
def sample_data():
    return {"ADSL": read_adam_file(PILOT / "sample_adsl.csv"), "ADAE": read_adam_file(PILOT / "sample_adae.csv")}


@pytest.fixture(scope="session")
def sample_ocmq():
    return load_dictionary(ROOT / "data" / "ocmq_dictionary" / "sample_ocmq_v4_1.json")


@pytest.fixture(scope="session")
def pilot_data():
    if not (PILOT / "adsl.csv").exists():
        pytest.skip("CDISC Pilot 01 data not exported (run scripts/fetch_project3_data.py)")
    return {d: read_adam_file(PILOT / f"{d.lower()}.csv") for d in ("ADSL", "ADAE", "ADLB")}


@pytest.fixture(scope="session")
def demo_ocmq():
    return load_dictionary(ROOT / "data" / "ocmq_dictionary" / "demo_ocmq_pilot.json")
