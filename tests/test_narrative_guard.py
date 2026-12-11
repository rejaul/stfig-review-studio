import pytest

from stfig_studio.engine.tables_stfig import run_display
from stfig_studio.genai.narrative_guard import audit_narrative_against_ard, extract_numbers, guarded_narrative, template_narrative
from stfig_studio.spec import ARSModificationSpec as S


def test_grounded_narrative_has_zero_drift():
    ard = {"arm": "StudyDrug_High", "n": 3, "ae_count": 2, "pct": 0.667, "risk_diff": 0.333}
    text = "In StudyDrug_High (N=3), 2 subjects (66.7%) reported TEAEs, a risk difference of 33.3%."
    res = audit_narrative_against_ard(text, ard)
    assert res.passed
    assert res.drift_rate == 0.0


def test_drifted_number_is_blocked():
    ard = {"arm": "StudyDrug_High", "n": 3, "ae_count": 2, "pct": 0.667}
    bad_text = "In StudyDrug_High (N=3), 2 subjects (75.4%) reported TEAEs."
    res = audit_narrative_against_ard(bad_text, ard)
    assert not res.passed
    assert 75.4 in res.unmatched_numbers


def test_precision_aware_matching():
    ard = {"p": 0.94444}
    assert audit_narrative_against_ard("94.4%", ard).passed
    assert audit_narrative_against_ard("94.44%", ard).passed
    assert not audit_narrative_against_ard("94.5%", ard).passed  # wrong rounding is drift


def test_negative_numbers_and_ranges():
    toks = extract_numbers("RD -2.3 (95% CI \u22128.1 to 2.8); age group 18-64; TRT01A arm C3")
    vals = [t.value for t in toks]
    assert -2.3 in vals and -8.1 in vals and 18.0 in vals and 64.0 in vals and 1.0 not in vals and 3.0 not in vals
    ard = {"rd": -0.023, "lo": -0.081, "hi": 0.028, "conf": 0.95, "lev": "18-64"}
    assert audit_narrative_against_ard("RD -2.3 (95% CI -8.1 to 2.8) in 18-64", ard).passed
    assert not audit_narrative_against_ard("RD 2.3 (95% CI -8.1 to 2.8)", ard).passed  # sign flip


def test_template_narrative_always_passes(sample_data, sample_ocmq):
    for t in ("STFIG_DEMO", "STFIG_AE_OVERVIEW", "STFIG_OCMQ", "STFIG_FOREST", "STFIG_SUBGROUP"):
        r = run_display(S(template_id=t, ocmq_scope="Both"), sample_data, sample_ocmq)
        assert audit_narrative_against_ard(template_narrative(r.ard, r.title, max_facts=500), r.ard).passed


def test_repair_loop_and_fallback(sample_data, sample_ocmq):
    r = run_display(S(template_id="STFIG_AE_OVERVIEW"), sample_data, sample_ocmq)
    calls = []

    def drifting_then_good(system, user):
        calls.append(user)
        return "Any TEAE in 3 of 3 (100.0%) StudyDrug_High subjects, 77.7% placebo." if len(calls) == 1 \
            else "Any TEAE occurred in 3 of 3 (100.0%) StudyDrug_High subjects."
    g = guarded_narrative(r.ard, drifting_then_good)
    assert g.audit.passed and g.attempts == 2 and not g.used_fallback and "77.7" in calls[1]

    g2 = guarded_narrative(r.ard, lambda s, u: "Rate was 12.345%.", max_repairs=2)
    assert g2.used_fallback and g2.audit.passed and g2.attempts == 3


def test_legacy_tolerance_mode():
    assert audit_narrative_against_ard("66.70", {"p": 0.667}, tol=1e-2).passed


@pytest.mark.parametrize("text", ["", "No numbers here."])
def test_no_numbers(text):
    assert audit_narrative_against_ard(text, {"n": 1}).passed
