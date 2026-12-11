import json

import pandas as pd
import pytest
from pydantic import ValidationError

from stfig_studio.engine.ocmq_mapper import OCMQDictionary, load_dictionary
from stfig_studio.engine.tables_stfig import DisplayError, run_display
from stfig_studio.spec import ARSModificationSpec as S
from stfig_studio.spec import CohortFilter, ReportSpec


# ----------------------------------------------------------------------- OCMQ mapper
def test_broad_includes_narrow(sample_ocmq):
    assert sample_ocmq.pts("Abdominal Pain", "Narrow") == {"ABDOMINAL DISCOMFORT", "ABDOMINAL PAIN"}
    assert sample_ocmq.pts("Abdominal Pain", "Broad") == {"ABDOMINAL DISCOMFORT", "ABDOMINAL PAIN", "NAUSEA"}


def test_map_adae_scopes(sample_data, sample_ocmq):
    n = sample_ocmq.map_adae(sample_data["ADAE"], "Narrow")
    b = sample_ocmq.map_adae(sample_data["ADAE"], "Broad")
    assert set(n["OCMQ"]) == {"Abdominal Pain", "Hepatic Injury", "Headache"}
    assert len(b) == len(n) + 1  # NAUSEA enters Abdominal Pain only under Broad


def test_algorithmic_rule(demo_ocmq):
    adae = pd.DataFrame({"USUBJID": ["a", "b", "b", "c"], "AEDECOD": ["GAMMA-GLUTAMYLTRANSFERASE INCREASED",
                                                                    "GAMMA-GLUTAMYLTRANSFERASE INCREASED", "BLOOD BILIRUBIN INCREASED", "RASH"]})
    adlb = pd.DataFrame({"USUBJID": ["c", "d"], "PARAMCD": ["ALT", "ALT"], "AVAL": [130.0, 50.0], "ANRHI": [40.0, 40.0]})
    hits = demo_ocmq.algorithmic_subjects("Hepatic Injury", adae, adlb)
    assert hits == {"b", "c"}  # b: 2 distinct broad-only PTs; c: ALT 3.25 x ULN; a: only 1 broad PT


def test_excel_loader(tmp_path):
    wb = pd.DataFrame({"OCMQ Name": ["Rash", "Rash", "Rash"], "PT Name": ["Rash", "Erythema", "Urticaria"],
                       "Narrow/Broad": ["Narrow", "Broad", "Narrow"]})
    p = tmp_path / "ocmq.xlsx"
    wb.to_excel(p, index=False)
    d = load_dictionary(p)
    assert d.pts("Rash", "Narrow") == {"RASH", "URTICARIA"} and "ERYTHEMA" in d.pts("Rash", "Broad")


def test_bad_category_rejected():
    with pytest.raises(ValueError):
        OCMQDictionary(pd.DataFrame({"ocmq_name": ["X"], "category": ["Wide"], "pt": ["Y"]}))


# ----------------------------------------------------------------------- spec validation
def test_spec_rejects_unknown_fields_and_bad_filters():
    with pytest.raises(ValidationError):
        S(template_id="STFIG_DEMO", made_up=1)
    with pytest.raises(ValidationError):
        S(template_id="STFIG_PK")
    with pytest.raises(ValidationError):
        CohortFilter(variable="BMIBL", op=">=", value=30)
    with pytest.raises(ValidationError):
        CohortFilter(variable="SEX", op=">=", value="F")
    with pytest.raises(ValidationError):
        S(template_id="STFIG_DEMO", alpha=0.2)
    with pytest.raises(ValidationError):
        S(template_id="STFIG_AE_OVERVIEW", teae_window_days=900)
    with pytest.raises(ValidationError):
        ReportSpec(displays=[])


# ----------------------------------------------------------------------- tables on bundled sample
def test_ae_overview_sample_counts(sample_data, sample_ocmq):
    r = run_display(S(template_id="STFIG_AE_OVERVIEW"), sample_data, sample_ocmq)
    assert r.ard.get(analysis_id="AEOV_ANY", group1_level="StudyDrug_High", stat_name="n") == 3
    assert r.ard.get(analysis_id="AEOV_ANY", group1_level="Placebo", stat_name="n") == 1
    assert r.ard.get(analysis_id="AEOV_SER", group1_level="StudyDrug_High", stat_name="n") == 1
    rd = r.ard.get(analysis_id="AEOV_ANY", group1_level="StudyDrug_High vs Placebo", stat_name="risk_diff")
    assert rd == pytest.approx(1 - 1 / 3)


def test_ocmq_table_sample(sample_data, sample_ocmq):
    r = run_display(S(template_id="STFIG_OCMQ", ocmq_scope="Both"), sample_data, sample_ocmq)
    get = lambda s: r.ard.get(analysis_id=f"OCMQ_{s.upper()}", variable_level="Abdominal Pain",  # noqa: E731
                              group1_level="StudyDrug_High", stat_name="n")
    assert get("Narrow") == 1 and get("Broad") == 2


def test_teae_window_changes_counts(pilot_data, demo_ocmq):
    n = {}
    for w in (0, 30, 365):
        r = run_display(S(template_id="STFIG_AE_OVERVIEW", teae_window_days=w), pilot_data, demo_ocmq)
        n[w] = sum(r.ard.get(analysis_id="AEOV_ANY", group1_level=a, stat_name="n")
                   for a in ("Placebo", "Xanomeline High Dose", "Xanomeline Low Dose"))
    assert n[0] <= n[30] <= n[365]


def test_cohort_filter_and_errors(pilot_data, demo_ocmq):
    r = run_display(S(template_id="STFIG_DEMO", cohort_filters=[CohortFilter(variable="SEX", op="==", value="F")]),
                    pilot_data, demo_ocmq)
    assert r.ard.get(analysis_id="BIGN", group1_level="Total", stat_name="N") == 143
    with pytest.raises(DisplayError, match="Unknown level"):
        run_display(S(template_id="STFIG_DEMO", cohort_filters=[CohortFilter(variable="SEX", op="==", value="X")]),
                    pilot_data, demo_ocmq)
    with pytest.raises(DisplayError, match="Control arm"):
        run_display(S(template_id="STFIG_AE_OVERVIEW", control_arm="Nope"), pilot_data, demo_ocmq)
    with pytest.raises(DisplayError, match="ITTFL"):
        run_display(S(template_id="STFIG_DEMO", population_flag="ITTFL"), pilot_data, demo_ocmq)
    with pytest.raises(DisplayError, match="requires ADLB"):
        run_display(S(template_id="STFIG_EDISH"), {"ADSL": pilot_data["ADSL"]}, demo_ocmq)


def test_ard_json_deterministic(pilot_data, demo_ocmq):
    a = run_display(S(template_id="STFIG_OCMQ", ocmq_scope="Both"), pilot_data, demo_ocmq).ard.to_json()
    b = run_display(S(template_id="STFIG_OCMQ", ocmq_scope="Both"), pilot_data, demo_ocmq).ard.to_json()
    assert a == b
    d = json.loads(a)
    assert len(d["input_fingerprints"]["ADSL"]) == 64 and d["results"]


def test_edish_synthetic_stress():
    from stfig_studio.db.adam_loader import read_adam_file
    syn = "data/synthetic/"
    try:
        adsl, adlb = read_adam_file(syn + "synthetic_adsl_edish.csv"), read_adam_file(syn + "synthetic_adlb_edish.csv")
    except FileNotFoundError:
        pytest.skip("run scripts/fetch_project3_data.py --offline-demo")
    truth = pd.read_csv(syn + "synthetic_edish_truth.csv")
    r = run_display(S(template_id="STFIG_EDISH"), {"ADSL": adsl, "ADLB": adlb})
    m = truth.merge(r.plot_data[["USUBJID", "QUADRANT"]], on="USUBJID")
    assert len(m) == 300 and (m["TRUE_QUADRANT"] == m["QUADRANT"]).all()
    assert r.ard.get(analysis_id="EDISH_QUAD", group1_level="StudyDrug_High", variable_level="Potential Hy's Law", stat_name="n") == 10
    assert r.ard.get(analysis_id="EDISH_QUAD", group1_level="Placebo", variable_level="Potential Hy's Law", stat_name="n") == 0


def test_tier1_concordance_against_r_reference():
    import sys
    from pathlib import Path
    ref = Path("validation/reference_outputs/r_pharmaverse_reference_ard.csv")
    if not ref.exists() or not Path("data/cdisc_pilot/adsl.csv").exists():
        pytest.skip("R reference or pilot data missing")
    if not Path("data/ocmq_dictionary/fda_ocmq_v4_1.xlsx").exists():
        pytest.skip("FDA OCMQ workbook not supplied (the R reference ARD uses official OCMQ v4.1 names)")
    sys.path.insert(0, "validation")
    import verify_concordance as vc
    table, detail, summary = vc.compare(vc.python_ard(), pd.read_csv(ref, dtype=str, keep_default_na=False))
    assert summary["n_unmatched_keys"] == 0
    assert summary["all_pass"] and summary["max_abs_delta_overall"] <= 1e-6
    assert summary["n_displays"] == 6
