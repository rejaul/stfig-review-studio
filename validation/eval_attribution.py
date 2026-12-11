"""Tier 3c: attribution - fact-bound narratives vs free-text auditing.

Developed after Tier 3 showed that the membership audit detects 0% of swapped values.  Same 24
display contexts as Tier 3; LLM responses cached in validation/llm_cache/narratives_bound.jsonl.

Measures
* Bound arm (B): LLM writes [[Fk.field]] placeholders; structural + attribution check; <=2 repairs;
  template fallback.  First-attempt and final pass rates.
* Free-text arm (U2 = guarded narratives from Tier 3, which needed no repair): share of numbers whose
  value matches a fact of the clause's arm (proximity audit).  Low values here mostly reflect
  "respectively"-style phrasing, i.e. *unverifiable* attribution, not necessarily errors.
* Swap injection (seed 2026, up to 10 per narrative): two numbers (free text) or two placeholders with
  the same field name (bound drafts) exchanged; split into cross-arm vs same-arm swaps.  Detection by
  (a) membership audit, (b) proximity audit on free text, (c) bound check on placeholder drafts.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "validation"))

import eval_nl_prompts as ev  # noqa: E402

from stfig_studio.engine.tables_stfig import run_display  # noqa: E402
from stfig_studio.genai import bound_narrative as bn  # noqa: E402
from stfig_studio.genai.narrative_guard import audit_narrative_against_ard, extract_numbers  # noqa: E402

OUT = ROOT / "manuscript" / "validation_tables"


def _swap_text(text: str, a, b) -> str:
    first, second = sorted([a, b], key=lambda t: t.start)
    return text[:first.start] + second.text + text[first.end:second.start] + first.text + text[second.end:]


def free_text_swaps(text: str, ard, rng: random.Random, k: int = 10) -> list[dict]:
    facts, conf = bn.fact_table(ard)
    arms = sorted({a for f in facts for a in f.arms})
    toks = [t for t in extract_numbers(text) if not (t.decimals == 0 and t.value == round(100 * conf))]
    out = []
    for _ in range(k * 3):
        if len(out) >= k or len(toks) < 2:
            break
        a, b = rng.sample(toks, 2)
        if a.value == b.value:
            continue
        cross = bn._nearest_arm(text, a.start, arms) != bn._nearest_arm(text, b.start, arms)
        t2 = _swap_text(text, a, b)
        out.append({"cross_arm": cross, "membership_detected": not audit_narrative_against_ard(t2, ard).passed,
                    "proximity_detected": bn.proximity_audit(t2, ard)["attributed"] < bn.proximity_audit(text, ard)["attributed"]})
    return out


def bound_swaps(draft: str, facts, rng: random.Random, k: int = 10, ard=None, conf: float = 0.95) -> list[dict]:
    by = {f.fid: f for f in facts}
    phs = [m for m in bn.PH_RE.finditer(draft) if m.group(1) != "CI"]
    out = []
    for _ in range(k * 5):
        if len(out) >= k:
            break
        pairs = [(a, b) for a in phs for b in phs if a.start() < b.start() and a.group(2) == b.group(2) and a.group(1) != b.group(1)]
        if not pairs:
            break
        a, b = rng.choice(pairs)
        if by[a.group(1)].render(a.group(2)) == by[b.group(1)].render(b.group(2)):
            continue
        d2 = draft[:a.start()] + b.group(0) + draft[a.end():b.start()] + a.group(0) + draft[b.end():]
        cross = by[a.group(1)].arms != by[b.group(1)].arms
        out.append({"cross_arm": cross, "bound_detected": not bn.check_bound(d2, facts).ok,
                    "membership_detected": (not audit_narrative_against_ard(bn.render(d2, facts, conf), ard).passed) if ard is not None else np.nan})
    return out


def heldout_contexts():
    """16 contexts never used while developing the attribution checker (frozen before this evaluation)."""
    from stfig_studio.spec import ARSModificationSpec as S
    from stfig_studio.spec import CohortFilter as F
    fem, male = F(variable="SEX", op="==", value="F"), F(variable="SEX", op="==", value="M")
    old = F(variable="AGEGR65", op="==", value=">=65")
    white = F(variable="RACE", op="==", value="WHITE")
    return [
        ("H AEOV 14d", S(template_id="STFIG_AE_OVERVIEW", teae_window_days=14)),
        ("H AEOV white", S(template_id="STFIG_AE_OVERVIEW", cohort_filters=[white])),
        ("H AEOV 99% CI", S(template_id="STFIG_AE_OVERVIEW", alpha=0.01)),
        ("H AEOV ctrl high dose", S(template_id="STFIG_AE_OVERVIEW", control_arm="Xanomeline High Dose")),
        ("H AEOV female >=65", S(template_id="STFIG_AE_OVERVIEW", cohort_filters=[fem, old])),
        ("H OCMQ prur/rash broad male", S(template_id="STFIG_OCMQ", ocmq_scope="Broad", ocmq_names=["Pruritus", "Rash"], cohort_filters=[male])),
        ("H OCMQ narrow 30d", S(template_id="STFIG_OCMQ", teae_window_days=30)),
        ("H OCMQ headache+MI both", S(template_id="STFIG_OCMQ", ocmq_scope="Both", ocmq_names=["Headache", "Myocardial Infarction"])),
        ("H FOREST GI both", S(template_id="STFIG_FOREST", ocmq_scope="Both", ocmq_names=["Abdominal Pain", "Nausea", "Vomiting"])),
        ("H FOREST hypersens alg", S(template_id="STFIG_FOREST", ocmq_scope="Both", include_algorithmic=True, ocmq_names=["Hypersensitivity"])),
        ("H SUBGROUP race", S(template_id="STFIG_SUBGROUP", subgroup_variables=["RACE"])),
        ("H SUBGROUP sex white", S(template_id="STFIG_SUBGROUP", subgroup_variables=["SEX"], cohort_filters=[white])),
        ("H EDISH AST", S(template_id="STFIG_EDISH", edish_x_param="AST")),
        ("H EDISH female", S(template_id="STFIG_EDISH", cohort_filters=[fem])),
        ("H DEMO >=65", S(template_id="STFIG_DEMO", cohort_filters=[old])),
        ("H DEMO male", S(template_id="STFIG_DEMO", cohort_filters=[male])),
    ]


def run(backend, model_tag: str, split: str = "dev") -> dict:
    data, ocmq = ev.load_all()
    specs = ev.narrative_contexts() if split == "dev" else heldout_contexts()
    ctxs = [(n, s, run_display(s, data, ocmq)) for n, s in specs]
    llm = ev.CachedLLM("narratives_bound", model_tag)
    outs = ev.run_with_cache(ctxs, lambda it, L: bn.bound_narrative(it[2].ard, L, title=it[2].title), llm, backend)
    if split == "dev":
        t3 = pd.read_csv(OUT / "tier3_narrative_level.csv")
    else:  # free-text U2 drafts generated with the unchanged Tier-3 pipeline (first draft of guarded_narrative)
        from stfig_studio.genai.narrative_guard import guarded_narrative
        g = ev.run_with_cache(ctxs, lambda it, L: guarded_narrative(it[2].ard, L, title=it[2].title),
                              ev.CachedLLM("narratives", model_tag), backend)
        t3 = pd.DataFrame({"context": [c[0] for c in ctxs], "G_text": [ev.narrative_only(x.history[0]["text"]) for x in g]})
    rows, swaps = [], []
    rng = random.Random(2026)
    for (name, _spec, res), b in zip(ctxs, outs, strict=False):
        facts, _ = bn.fact_table(res.ard)
        u2 = t3.loc[t3.context == name, "G_text"].iloc[0]
        pu = bn.proximity_audit(u2, res.ard)
        pb = bn.proximity_audit(b.text, res.ard) if not b.used_fallback else {"n_numbers": np.nan, "attributed": np.nan}
        rows.append({"context": name, "B_first_ok": not b.history[0]["errors"], "B_final_ok": b.check.ok,
                     "B_attempts": b.attempts, "B_fallback": b.used_fallback, "B_placeholders": b.check.n_placeholders,
                     "B_membership_pass": audit_narrative_against_ard(b.text, res.ard).passed,
                     "B_proximity_numbers": pb["n_numbers"], "B_proximity_attributed": pb["attributed"],
                     "U2_numbers": pu["n_numbers"], "U2_attributed": pu["attributed"], "U2_unmatched": pu["unmatched"],
                     "U2_uses_respectively": "respectively" in u2.lower(),
                     "B_first_errors": " | ".join(b.history[0]["errors"][:4]), "B_text": b.text, "B_draft": b.draft})
        for s in free_text_swaps(u2, res.ard, rng):
            swaps.append({"context": name, "target": "free text (U2)", **s})
        if b.check.ok:
            for s in bound_swaps(b.draft, facts, rng, ard=res.ard, conf=bn.fact_table(res.ard)[1]):
                swaps.append({"context": name, "target": "bound draft (B)", **s})
    det, sw = pd.DataFrame(rows), pd.DataFrame(swaps)
    tab = []
    for (target, cross), g in sw.groupby(["target", "cross_arm"]):
        r = {"Swap target": target, "Swap type": "cross-arm" if cross else "same-arm", "Trials": len(g)}
        if target.startswith("free"):
            r.update({"Membership audit": g["membership_detected"].mean(), "Proximity audit": g["proximity_detected"].mean(),
                      "Bound check": np.nan})
        else:
            r.update({"Membership audit": g["membership_detected"].mean(), "Proximity audit": np.nan, "Bound check": g["bound_detected"].mean()})
        tab.append(r)
    tab = pd.DataFrame(tab)
    summ = {
        "model": model_tag, "n_contexts": len(det),
        "B_first_attempt_pass": float(det["B_first_ok"].mean()), "B_final_pass": float(det["B_final_ok"].mean()),
        "B_fallback_rate": float(det["B_fallback"].mean()), "B_mean_attempts": float(det["B_attempts"].mean()),
        "B_membership_pass": float(det["B_membership_pass"].mean()),
        "B_proximity_attribution": float(det["B_proximity_attributed"].sum() / det["B_proximity_numbers"].sum()),
        "U2_proximity_attribution": float(det["U2_attributed"].sum() / det["U2_numbers"].sum()),
        "U2_share_using_respectively": float(det["U2_uses_respectively"].mean()),
        "swap_detection": {f"{r['Swap target']} / {r['Swap type']}": {k: (None if pd.isna(r[k]) else float(r[k]))
                                                                      for k in ("Membership audit", "Proximity audit", "Bound check")}
                           for _, r in tab.iterrows()},
    }
    summ["split"] = split
    det.to_csv(OUT / f"tier3c_attribution_narratives_{split}.csv", index=False)
    sw.to_csv(OUT / f"tier3c_swap_trials_{split}.csv", index=False)
    tab.to_csv(OUT / f"table3c_swap_detection_{split}.csv", index=False)
    (OUT / f"tier3c_summary_{split}.json").write_text(json.dumps(summ, indent=2))
    figure(tab, split)
    return summ


def figure(tab: pd.DataFrame, split: str = "dev") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [("Membership audit\n(free text)", "free text (U2)", "Membership audit"),
            ("Proximity audit\n(free text)", "free text (U2)", "Proximity audit"),
            ("Bound check\n(placeholder drafts)", "bound draft (B)", "Bound check")]
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    x = np.arange(len(rows))
    for i, (typ, col) in enumerate((("cross-arm", "#1f4e79"), ("same-arm", "#c55a11"))):
        vals = []
        for _, target, metric in rows:
            g = tab[(tab["Swap target"] == target) & (tab["Swap type"] == typ)]
            vals.append(100 * float(g[metric].iloc[0]) if len(g) else np.nan)
        ax.bar(x + (i - 0.5) * 0.38, vals, 0.38, label=typ, color=col)
        for xi, v in zip(x, vals, strict=False):
            if not np.isnan(v):
                ax.text(xi + (i - 0.5) * 0.38, v + 1.5, f"{v:.0f}%", ha="center", fontsize=7.5)
    ax.set_xticks(x, [r[0] for r in rows], fontsize=8)
    ax.set_ylabel("Swapped values detected (%)")
    ax.set_ylim(0, 112)
    ax.legend(frameon=False, fontsize=8, title="Swap", title_fontsize=8)
    ax.set_title(f"Swap detection ({split} contexts)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / f"fig_tier3c_swap_detection_{split}.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    tag = (ev.CACHE_DIR / "model.txt").read_text().strip()
    print(json.dumps({sp: run(None, tag, sp) for sp in ("dev", "heldout")}, indent=2))
