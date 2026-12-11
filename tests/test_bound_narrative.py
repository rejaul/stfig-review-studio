import pytest

from stfig_studio.engine.tables_stfig import run_display
from stfig_studio.genai import bound_narrative as bn
from stfig_studio.genai.narrative_guard import audit_narrative_against_ard
from stfig_studio.spec import ARSModificationSpec as S


@pytest.fixture()
def aeov(pilot_data, demo_ocmq):
    r = run_display(S(template_id="STFIG_AE_OVERVIEW"), pilot_data, demo_ocmq)
    facts, conf = bn.fact_table(r.ard)
    ids = {(f.label, f.arm): f.fid for f in facts}
    return r, facts, conf, ids


def test_correct_draft_renders_and_passes_membership(aeov):
    r, facts, conf, ids = aeov
    p, h = ids[("any TEAE", "Placebo")], ids[("any TEAE", "Xanomeline High Dose")]
    rd = ids[("any TEAE risk difference (percentage points)", "Xanomeline High Dose vs Placebo")]
    d = (f"Any TEAE occurred in [[{p}.n]] of [[{p}.N]] ([[{p}.pct]]%) placebo subjects and in [[{h}.n]] of [[{h}.N]] "
         f"([[{h}.pct]]%) Xanomeline High Dose subjects; the risk difference for Xanomeline High Dose versus placebo was "
         f"[[{rd}.rd]] percentage points ([[CI]]% CI [[{rd}.lo]], [[{rd}.hi]]).")
    assert bn.check_bound(d, facts).ok
    text = bn.render(d, facts, conf)
    assert "65 of 86 (75.6%)" in text and "95% CI 8.1, 29.8" in text
    assert audit_narrative_against_ard(text, r.ard).passed and bn.proximity_audit(text, r.ard)["passed"]


def test_cross_arm_swap_flagged(aeov):
    _, facts, _, ids = aeov
    p, h = ids[("any TEAE", "Placebo")], ids[("any TEAE", "Xanomeline High Dose")]
    d = f"Any TEAE occurred in [[{h}.n]] of [[{p}.N]] placebo subjects and [[{p}.n]] of [[{h}.N]] Xanomeline High Dose subjects."
    c = bn.check_bound(d, facts)
    assert not c.ok and c.n_attribution_fail == 2  # only the two n's are swapped; each N sits with its own arm


def test_comparison_needs_active_arm(aeov):
    _, facts, _, ids = aeov
    lo_rd = ids[("any TEAE risk difference (percentage points)", "Xanomeline Low Dose vs Placebo")]
    d = f"For Xanomeline High Dose versus placebo the risk difference was [[{lo_rd}.rd]] percentage points."
    assert any("active arm" in e for e in bn.check_bound(d, facts).errors)


def test_respectively_free_digits_invalid_placeholders(aeov):
    _, facts, _, ids = aeov
    p, h = ids[("any TEAE", "Placebo")], ids[("any TEAE", "Xanomeline High Dose")]
    resp = f"Rates were [[{p}.pct]]% and [[{h}.pct]]% in the placebo and Xanomeline High Dose arms, respectively."
    assert not bn.check_bound(resp, facts).ok
    assert any("free digits" in e for e in bn.check_bound(f"In 12 placebo subjects [[{p}.n]] events.", facts).errors)
    assert any("invalid placeholder" in e for e in bn.check_bound("Placebo [[F999.n]].", facts).errors)


def test_parenthetical_and_lead_in_attribution(aeov):
    _, facts, _, ids = aeov
    p, h, lo = (ids[("serious TEAE", a)] for a in ("Placebo", "Xanomeline High Dose", "Xanomeline Low Dose"))
    d1 = (f"Serious TEAEs were reported for Xanomeline High Dose ([[{h}.n]] of [[{h}.N]], [[{h}.pct]]%) and "
          f"Xanomeline Low Dose ([[{lo}.n]] of [[{lo}.N]], [[{lo}.pct]]%) than for Placebo ([[{p}.n]] of [[{p}.N]], [[{p}.pct]]%).")
    d2 = f"Among subjects receiving Xanomeline Low Dose, serious TEAEs occurred in [[{lo}.n]] of [[{lo}.N]] compared with Placebo."
    assert bn.check_bound(d1, facts).ok and bn.check_bound(d2, facts).ok


def test_bound_loop_repair_and_fallback(aeov):
    r, facts, _, ids = aeov
    p, h = ids[("any TEAE", "Placebo")], ids[("any TEAE", "Xanomeline High Dose")]
    calls = []

    def llm(system, user):
        calls.append(user)
        return (f"Placebo had [[{h}.n]] events." if len(calls) == 1 else f"Placebo had [[{p}.n]] subjects with any TEAE.")
    b = bn.bound_narrative(r.ard, llm)
    assert b.attempts == 2 and not b.used_fallback and b.text == "Placebo had 65 subjects with any TEAE."
    fb = bn.bound_narrative(r.ard, lambda s, u: "Placebo had 99 events.")
    assert fb.used_fallback and audit_narrative_against_ard(fb.text, r.ard).passed


def test_category_binding_catches_same_arm_swap(aeov):
    _, facts, _, ids = aeov
    a, s = ids[("any TEAE", "Xanomeline High Dose")], ids[("serious TEAE", "Xanomeline High Dose")]
    good = (f"Any TEAE occurred in [[{a}.n]] Xanomeline High Dose subjects. "
            f"Serious TEAEs occurred in [[{s}.n]] Xanomeline High Dose subjects.")
    swapped = good.replace(f"[[{a}.n]]", "@@").replace(f"[[{s}.n]]", f"[[{a}.n]]").replace("@@", f"[[{s}.n]]")
    assert bn.check_bound(good, facts).ok
    errs = bn.check_bound(swapped, facts).errors
    assert len(errs) == 2 and all("category" in e for e in errs)


def test_ocmq_scope_binding(pilot_data, demo_ocmq):
    r = run_display(S(template_id="STFIG_OCMQ", ocmq_scope="Both", ocmq_names=["Rash"]), pilot_data, demo_ocmq)
    facts, _ = bn.fact_table(r.ard)
    ids = {(f.label, f.scope, f.arm): f.fid for f in facts}
    n = ids[("Rash", "OCMQ_SCOPE=Narrow", "Placebo")]
    b = ids[("Rash", "OCMQ_SCOPE=Broad", "Placebo")]
    ok = f"Under the narrow Rash OCMQ, [[{n}.n]] placebo subjects; under the broad Rash OCMQ, [[{b}.n]] placebo subjects."
    assert bn.check_bound(ok, facts).ok
    bad = ok.replace(f"[[{n}.n]]", "@@").replace(f"[[{b}.n]]", f"[[{n}.n]]").replace("@@", f"[[{b}.n]]")
    assert any("scope" in e for e in bn.check_bound(bad, facts).errors)


def test_sentence_split_ignores_parentheses():
    assert bn._sentences("A (x; Y) b. C d.") == [(0, 11), (12, 16)]
