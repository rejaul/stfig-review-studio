"""Checks against the official FDA OCMQ v4.1 workbook (skipped if the user has not supplied it)."""
from pathlib import Path

import pandas as pd
import pytest

from stfig_studio.engine.ocmq_mapper import AlgorithmNotComputable, load_dictionary
from stfig_studio.engine.tables_stfig import run_display
from stfig_studio.spec import ARSModificationSpec as S

WB = Path("data/ocmq_dictionary/fda_ocmq_v4_1.xlsx")
pytestmark = pytest.mark.skipif(not WB.exists(), reason="FDA OCMQ workbook not supplied")


@pytest.fixture(scope="module")
def fda():
    return load_dictionary(WB)


def test_structure(fda):
    assert fda.version == "4.1" and len(fda.ocmq_names) == 104
    assert set(fda.terms["category"]) == {"Narrow", "Broad", "AlgorithmicOnly"}
    # consolidated list == union of per-OCMQ sheets is verified once at import; here: broad superset of narrow
    for n in fda.ocmq_names:
        assert fda.pts(n, "Narrow") <= fda.pts(n, "Broad")


def test_algorithmic_only_terms_excluded_from_searches(fda):
    alg_only = set(fda.terms.loc[fda.terms["category"] == "AlgorithmicOnly", "pt"])
    assert len(alg_only) == 43
    assert not (alg_only & fda.pts("Hypersensitivity", "Broad"))
    rule = fda.algorithms["Hypersensitivity"]
    assert rule.kind == "category_pairs" and alg_only <= set(rule.pt_category)


def test_hypersensitivity_pair_window(fda):
    rule = fda.algorithms["Hypersensitivity"]
    b = next(pt for pt, c in rule.pt_category.items() if c == "B")
    c = next(pt for pt, c_ in rule.pt_category.items() if c_ == "C")
    ae = pd.DataFrame({"USUBJID": ["x", "x", "y", "y"], "AEDECOD": [b, c, b, c],
                       "ASTDT": ["2020-01-01", "2020-01-07", "2020-01-01", "2020-01-20"]})
    assert fda.algorithmic_subjects("Hypersensitivity", ae) == {"x"}  # 6 days apart counts, 19 days does not


def test_not_computable_algorithms(fda, pilot_data):
    for n in ("Hyperglycemia", "Muscle Injury"):
        with pytest.raises(AlgorithmNotComputable):
            fda.algorithmic_subjects(n, pilot_data["ADAE"])
    r = run_display(S(template_id="STFIG_OCMQ", ocmq_scope="Both", include_algorithmic=True,
                      ocmq_names=["Hypersensitivity", "Muscle Injury"]), pilot_data, fda)
    assert any("not computed" in f and "Muscle Injury" in f for f in r.footnotes)
    assert set(r.table["Scope"]) == {"Narrow", "Broad", "Algorithmic"}


def test_hypoglycemia_algorithm(fda):
    rule = fda.algorithms["Hypoglycemia"]
    assert rule.kind == "hypoglycemia" and len(rule.supplemental) == 22 and "HYPERHIDROSIS" in rule.supplemental
    ae = pd.DataFrame({"USUBJID": ["a", "b", "c", "c"], "AEDECOD": ["HYPERHIDROSIS", "FATIGUE", "TREMOR", "HUNGER"],
                       "ASTDT": ["2020-01-10", "2020-01-10", "2020-01-01", "2020-03-01"]})
    lb = pd.DataFrame({"USUBJID": ["a", "b", "c", "c", "d"], "PARAMCD": ["GLUC"] * 5,
                       "PARAM": ["Glucose (mmol/L)"] * 5,
                       "AVAL": [3.8, 3.8, 3.8, 3.7, 2.9],  # 3.8 mmol/L = 68.5 mg/dL; 2.9 mmol/L = 52.2 mg/dL
                       "ADT": ["2020-01-15", "2020-02-20", "2020-02-01", "2020-05-01", "2020-01-01"]})
    # a: supplemental AE + low glucose 5 days apart; b: 41 days apart (no); c: >=2 AEs and >=2 lows; d: < 54 mg/dL
    assert fda.algorithmic_subjects("Hypoglycemia", ae, lb) == {"a", "c", "d"}
