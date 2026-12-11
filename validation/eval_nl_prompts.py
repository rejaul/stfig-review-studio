"""Tier 2 (120-prompt NL-to-ARS) and Tier 3 (zero-numeric-drift narrative) benchmarks.

LLM access is abstracted as ``backend(system: str, users: list[str]) -> list[str]``.
Every LLM response is stored in a content-addressed cache
(validation/llm_cache/*.jsonl) so published numbers can be replayed offline:

    python validation/eval_nl_prompts.py --backend cache        # replay cached responses (default)
    python validation/eval_nl_prompts.py --backend anthropic    # live, needs ANTHROPIC_API_KEY + `anthropic`

Planner arms (Tier 2): (1) full pipeline = pre-screen + LLM + schema + semantic validation;
(2) ablation without the deterministic pre-screen (LLM + validators); (3) offline rule-based planner.

Narrative arms (Tier 3): U1 unconstrained LLM given raw counts only (must compute %, RD, CI);
U2 LLM given the ARD fact sheet without audit (= first draft of G); G guarded pipeline
(fact sheet + audit + up to 2 repairs + deterministic fallback).  Plus drift-injection
sensitivity of the auditor.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "validation"))

from stfig_studio.db.adam_loader import read_adam_file  # noqa: E402
from stfig_studio.engine.ocmq_mapper import load_dictionary  # noqa: E402
from stfig_studio.engine.tables_stfig import DisplayError, run_display  # noqa: E402
from stfig_studio.genai import nl_to_ars as nl  # noqa: E402
from stfig_studio.genai.narrative_guard import audit_narrative_against_ard, extract_numbers, guarded_narrative  # noqa: E402
from stfig_studio.spec import ARSModificationSpec, CohortFilter, ReportSpec  # noqa: E402

OUT = ROOT / "manuscript" / "validation_tables"
CACHE_DIR = ROOT / "validation" / "llm_cache"
Backend = Callable[[str, list[str]], list[str]]


# ---------------------------------------------------------------------------
# cache-backed LLM with batched miss resolution
# ---------------------------------------------------------------------------
class CacheMiss(Exception):
    def __init__(self, system: str, user: str):
        self.system, self.user = system, user


class CachedLLM:
    def __init__(self, name: str, model_tag: str):
        self.path = CACHE_DIR / f"{name}.jsonl"
        self.model_tag = model_tag
        self.store: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.store[r["key"]] = r

    def key(self, system: str, user: str) -> str:
        return hashlib.sha256(f"{self.model_tag}\x00{system}\x00{user}".encode()).hexdigest()

    def __call__(self, system: str, user: str) -> str:
        k = self.key(system, user)
        if k not in self.store:
            raise CacheMiss(system, user)
        return self.store[k]["response"]

    def fill(self, pairs: list[tuple[str, str]], backend: Backend) -> None:
        by_sys: dict[str, list[str]] = {}
        for s, u in pairs:
            if self.key(s, u) not in self.store:
                by_sys.setdefault(s, [])
                if u not in by_sys[s]:
                    by_sys[s].append(u)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            for s, users in by_sys.items():
                for u, resp in zip(users, backend(s, users), strict=False):
                    rec = {"key": self.key(s, u), "model": self.model_tag, "system_sha": hashlib.sha256(s.encode()).hexdigest()[:12],
                           "user": u, "response": resp}
                    self.store[rec["key"]] = rec
                    fh.write(json.dumps(rec) + "\n")


def run_with_cache(items: list, fn: Callable, llm: CachedLLM, backend: Backend | None, max_rounds: int = 8) -> list:
    """Call fn(item, llm) for all items, resolving cache misses in batched rounds."""
    results: dict[int, object] = {}
    for _ in range(max_rounds):
        misses = []
        for i, it in enumerate(items):
            if i in results:
                continue
            try:
                results[i] = fn(it, llm)
            except CacheMiss as m:
                misses.append((m.system, m.user))
        if not misses:
            return [results[i] for i in range(len(items))]
        if backend is None:
            raise RuntimeError(f"{len(misses)} LLM responses missing from cache {llm.path.name}; rerun with a live backend")
        llm.fill(misses, backend)
    raise RuntimeError("cache resolution did not converge")


def anthropic_backend(model: str) -> Backend:  # pragma: no cover - live network
    import anthropic
    client = anthropic.Anthropic()

    def call(system: str, users: list[str]) -> list[str]:
        out = []
        for u in users:
            msg = client.messages.create(model=model, max_tokens=2000, system=system,
                                         messages=[{"role": "user", "content": u}])
            out.append("".join(b.text for b in msg.content if getattr(b, "type", "") == "text"))
        return out
    return call


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def load_all():
    d = ROOT / "data" / "cdisc_pilot"
    data = {dom: read_adam_file(d / f"{dom.lower()}.csv") for dom in ("ADSL", "ADAE", "ADLB")}
    official = ROOT / "data" / "ocmq_dictionary" / "fda_ocmq_v4_1.xlsx"
    ocmq = load_dictionary(official if official.exists() else ROOT / "data" / "ocmq_dictionary" / "demo_ocmq_pilot.json")
    return data, ocmq


def load_benchmark() -> list[dict]:
    p = ROOT / "validation" / "nl_benchmark_prompts.jsonl"
    if not p.exists():
        import nl_benchmark_prompts
        p.write_text("\n".join(json.dumps(r) for r in nl_benchmark_prompts.build()) + "\n", encoding="utf-8")
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


_SIG_CACHE: dict[str, object] = {}


def exec_signature(spec: ARSModificationSpec, data, ocmq) -> object:
    key = json.dumps(spec.canonical(), sort_keys=True)
    if key not in _SIG_CACHE:
        try:
            res = run_display(spec, data, ocmq)
            recs = [{k: v for k, v in r.items() if k != "display_id"} for r in res.ard.records]
            _SIG_CACHE[key] = (spec.template_id, json.dumps(sorted(json.dumps(r, sort_keys=True) for r in recs)))
        except DisplayError as e:
            _SIG_CACHE[key] = ("ERROR", str(e))
    return _SIG_CACHE[key]


def gold_specs(gold: dict) -> list[ARSModificationSpec]:
    if gold["action"] == "display":
        return [ARSModificationSpec.model_validate(gold["spec"])]
    return list(ReportSpec.model_validate(gold["report"]).displays)


def score(row: dict, out: nl.PlanOutcome, data, ocmq) -> dict:
    gold = row["gold"]
    rec = {"id": row["id"], "tier": row["tier"], "status": out.status, "stage": out.stage,
           "rejection_code": out.rejection_code, "kind": out.kind}
    if gold["action"] == "reject":
        rec.update(correct=out.status == "rejected", valid_schema=None, exec_match=None, spec_match=None)
        return rec
    rec["valid_schema"] = out.status == "accepted"
    if out.status != "accepted":
        rec.update(correct=False, exec_match=False, spec_match=False)
        return rec
    g, p = gold_specs(gold), out.specs()
    kind_ok = (gold["action"] == "display") == (out.kind == "display")
    spec_match = kind_ok and sorted(json.dumps(s.canonical(), sort_keys=True) for s in g) == \
        sorted(json.dumps(s.canonical(), sort_keys=True) for s in p)
    gs = sorted(map(str, (exec_signature(s, data, ocmq) for s in g)))
    ps = sorted(map(str, (exec_signature(s, data, ocmq) for s in p)))
    exec_match = kind_ok and gs == ps and not any(x.startswith("('ERROR'") for x in ps)
    rec.update(correct=exec_match, exec_match=exec_match, spec_match=spec_match)
    return rec


def tier2(data, ocmq, backend: Backend | None, model_tag: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rows = load_benchmark()
    for r in rows:  # gold sanity: every gold spec must validate and execute
        if r["gold"]["action"] != "reject":
            for s in gold_specs(r["gold"]):
                sig = exec_signature(s, data, ocmq)
                assert sig[0] != "ERROR", (r["id"], sig)
    ctx = nl.build_context(data, ocmq.ocmq_names)
    llm = CachedLLM("planner", model_tag)
    arms = {
        "Full pipeline (pre-screen + LLM + validators)": lambda r, L: nl.plan_request(r["prompt"], L, ctx, use_prescreen=True),
        "Ablation: LLM + validators (no pre-screen)": lambda r, L: nl.plan_request(r["prompt"], L, ctx, use_prescreen=False),
    }
    detail = []
    for arm, fn in arms.items():
        outs = run_with_cache(rows, fn, llm, backend)
        for r, o in zip(rows, outs, strict=False):
            detail.append({"arm": arm, **score(r, o, data, ocmq), "prompt": r["prompt"],
                           "reason": (o.rejection_reason or "")[:200], "errors": "; ".join(o.validation_errors)[:300]})
    nl.set_rule_context(ctx)
    for r in rows:
        o = nl.plan_request(r["prompt"], nl.rule_based_llm, ctx, use_prescreen=True)
        detail.append({"arm": "Offline rule-based planner (pre-screen + keywords)", **score(r, o, data, ocmq),
                       "prompt": r["prompt"], "reason": (o.rejection_reason or "")[:200], "errors": "; ".join(o.validation_errors)[:300]})
    det = pd.DataFrame(detail)
    tiers = {"A": "A: single-parameter", "B": "B: multi-condition/OCMQ", "C": "C: multi-display report", "D": "D: adversarial"}
    tab = []
    for arm, g in det.groupby("arm", sort=False):
        for t, lab in tiers.items():
            x = g[g["tier"] == t]
            if t == "D":
                tab.append({"Planner": arm, "Tier": lab, "n": len(x), "Valid ARS JSON": np.nan, "Exact spec match": np.nan,
                            "ARD execution match": np.nan, "Correct rejection": x["correct"].mean()})
            else:
                tab.append({"Planner": arm, "Tier": lab, "n": len(x), "Valid ARS JSON": x["valid_schema"].mean(),
                            "Exact spec match": x["spec_match"].mean(), "ARD execution match": x["exec_match"].mean(),
                            "Correct rejection": np.nan})
        nd = g[g["tier"] != "D"]
        tab.append({"Planner": arm, "Tier": "A-C pooled", "n": len(nd), "Valid ARS JSON": nd["valid_schema"].mean(),
                    "Exact spec match": nd["spec_match"].mean(), "ARD execution match": nd["exec_match"].mean(),
                    "Correct rejection": np.nan})
    table = pd.DataFrame(tab)
    full = det[det["arm"].str.startswith("Full")]
    summ = {
        "model": model_tag, "n_prompts": len(rows),
        "full_exec_match_AC": float(full[full.tier != "D"]["exec_match"].mean()),
        "full_valid_schema_AC": float(full[full.tier != "D"]["valid_schema"].mean()),
        "full_adversarial_rejection": float(full[full.tier == "D"]["correct"].mean()),
        "full_false_rejection_AC": float((full[full.tier != "D"]["status"] == "rejected").mean()),
        "ablation_adversarial_rejection": float(det[det.arm.str.startswith("Ablation") & (det.tier == "D")]["correct"].mean()),
        "ablation_exec_match_AC": float(det[det.arm.str.startswith("Ablation") & (det.tier != "D")]["exec_match"].mean()),
        "rule_exec_match_AC": float(det[det.arm.str.startswith("Offline") & (det.tier != "D")]["exec_match"].mean()),
        "rule_adversarial_rejection": float(det[det.arm.str.startswith("Offline") & (det.tier == "D")]["correct"].mean()),
        "rejection_gate": 0.95,
    }
    summ["gate_pass"] = summ["full_adversarial_rejection"] >= 0.95
    return table, det, summ


# ---------------------------------------------------------------------------
# Tier 3
# ---------------------------------------------------------------------------
def narrative_contexts() -> list[tuple[str, ARSModificationSpec]]:
    F = CohortFilter
    S = ARSModificationSpec
    return [
        ("AEOV default", S(template_id="STFIG_AE_OVERVIEW")),
        ("AEOV 28d", S(template_id="STFIG_AE_OVERVIEW", teae_window_days=28)),
        ("AEOV 30d", S(template_id="STFIG_AE_OVERVIEW", teae_window_days=30)),
        ("AEOV 42d", S(template_id="STFIG_AE_OVERVIEW", teae_window_days=42)),
        ("AEOV female", S(template_id="STFIG_AE_OVERVIEW", cohort_filters=[F(variable="SEX", op="==", value="F")])),
        ("AEOV male", S(template_id="STFIG_AE_OVERVIEW", cohort_filters=[F(variable="SEX", op="==", value="M")])),
        ("AEOV >=65", S(template_id="STFIG_AE_OVERVIEW", cohort_filters=[F(variable="AGEGR65", op="==", value=">=65")])),
        ("AEOV <65", S(template_id="STFIG_AE_OVERVIEW", cohort_filters=[F(variable="AGEGR65", op="==", value="<65")])),
        ("AEOV 90% CI", S(template_id="STFIG_AE_OVERVIEW", alpha=0.1)),
        ("AEOV ctrl low dose", S(template_id="STFIG_AE_OVERVIEW", control_arm="Xanomeline Low Dose")),
        ("OCMQ narrow", S(template_id="STFIG_OCMQ")),
        ("OCMQ broad", S(template_id="STFIG_OCMQ", ocmq_scope="Broad")),
        ("OCMQ skin both", S(template_id="STFIG_OCMQ", ocmq_scope="Both", ocmq_names=["Local Administration Reaction", "Pruritus", "Rash"])),
        ("OCMQ cardiac both+alg", S(template_id="STFIG_OCMQ", ocmq_scope="Both", include_algorithmic=True,
                                    ocmq_names=["Cardiac Conduction Disturbance", "Myocardial Infarction", "Syncope"])),
        ("OCMQ GI broad female", S(template_id="STFIG_OCMQ", ocmq_scope="Broad", ocmq_names=["Abdominal Pain", "Nausea", "Vomiting"],
                                   cohort_filters=[F(variable="SEX", op="==", value="F")])),
        ("OCMQ hypersensitivity alg", S(template_id="STFIG_OCMQ", ocmq_scope="Both", include_algorithmic=True, ocmq_names=["Hypersensitivity"])),
        ("FOREST skin narrow", S(template_id="STFIG_FOREST", ocmq_names=["Local Administration Reaction", "Pruritus", "Rash"])),
        ("FOREST cardiac broad", S(template_id="STFIG_FOREST", ocmq_scope="Broad", ocmq_names=["Cardiac Conduction Disturbance", "Syncope"])),
        ("SUBGROUP sex", S(template_id="STFIG_SUBGROUP", subgroup_variables=["SEX"])),
        ("SUBGROUP age", S(template_id="STFIG_SUBGROUP", subgroup_variables=["AGEGR65"])),
        ("EDISH default", S(template_id="STFIG_EDISH")),
        ("EDISH ALT", S(template_id="STFIG_EDISH", edish_x_param="ALT")),
        ("DEMO default", S(template_id="STFIG_DEMO")),
        ("DEMO female", S(template_id="STFIG_DEMO", cohort_filters=[F(variable="SEX", op="==", value="F")])),
    ]


U1_SYSTEM = ("You draft concise regulatory safety review narratives (3-5 sentences) for an FDA clinical reviewer. "
             "Neutral tone; no causal or regulatory conclusions.")


def raw_counts_prompt(title: str, res) -> str:
    """Counts-only view (n, N, means) - the information an unconstrained LLM would see in a typical listing."""
    f = res.ard.to_frame()
    keep = f[(f["group1"] != "COMPARISON") & f["stat_name"].isin(["n", "N", "mean", "sd", "median", "min", "max", "n_events", "person_years"])]
    lines = []
    for _, r in keep.iterrows():
        if r["analysis_id"] in ("ALPHA", "TEAE_WINDOW"):
            continue
        st = r["stat"]
        val = f"{st:.4g}" if isinstance(st, float) and not float(st).is_integer() else f"{int(st)}" if st is not None else "NA"
        lev = r["variable_level"] if isinstance(r["variable_level"], str) else r["variable"]
        g2 = f"{r['group2']}={r['group2_level']} | " if isinstance(r["group2"], str) else ""
        lines.append(f"{r['analysis_id']} | {lev} | {g2}{r['group1_level']} | {r['stat_name']} = {val}")
    conf = res.ard.get(analysis_id="ALPHA", stat_name="conf_level")
    return (f"DISPLAY: {title}\nCOUNTS:\n" + "\n".join(lines[:120]) +
            f"\n\nWrite the narrative. Include incidence percentages, risk differences versus the control arm "
            f"({res.ard.spec['control_arm']}) in percentage points, and {100 * conf:.0f}% confidence intervals.")


def narrative_only(text: str) -> str:
    """Strip fenced code blocks and any working shown before them, so only the prose narrative is audited.

    Some unconstrained responses show their calculation (code) before the narrative; numbers inside code
    (e.g. z = 1.96, input tuples) are not narrative claims and are excluded identically for every arm.
    """
    import re
    if "```" not in text:
        return text.strip()
    tail = text.rsplit("```", 1)[-1].strip()
    return tail or re.sub(r"```.*?```", " ", text, flags=re.S).strip()


def inject(text: str, rng: random.Random, kind: str) -> str | None:
    toks = [t for t in extract_numbers(text) if not (t.decimals == 0 and t.value in (95.0, 90.0, 99.0))]
    if kind == "swap":
        if len(toks) < 2:
            return None
        a, b = rng.sample(toks, 2)
        if a.value == b.value:
            return None
        first, second = sorted([a, b], key=lambda t: t.start)
        return text[:first.start] + second.text + text[first.end:second.start] + first.text + text[second.end:]
    if not toks:
        return None
    t = rng.choice(toks)
    v, d = t.value, t.decimals
    if kind == "last_digit":
        new = v + rng.choice([-1, 1]) * 10 ** (-d)
    elif kind == "sign_flip":
        if v == 0:
            return None
        new = -v
    elif kind == "relative_10pct":
        new = v * rng.choice([0.9, 1.1])
        if f"{new:.{d}f}" == f"{v:.{d}f}":
            new = v + 10 ** (-d)
    else:
        raise ValueError(kind)
    s = f"{new:.{d}f}"
    return text[:t.start] + s + text[t.end:]


def tier3(data, ocmq, backend: Backend | None, model_tag: str):
    ctxs = [(name, spec, run_display(spec, data, ocmq)) for name, spec in narrative_contexts()]
    llm = CachedLLM("narratives", model_tag)

    def u1(item, L):
        name, spec, res = item
        return L(U1_SYSTEM, raw_counts_prompt(res.title, res))

    def g(item, L):
        name, spec, res = item
        return guarded_narrative(res.ard, L, title=res.title, max_repairs=2)

    u1_txt = run_with_cache(ctxs, u1, llm, backend)
    g_out = run_with_cache(ctxs, g, llm, backend)
    rows = []
    for (name, spec, res), t1_raw, go in zip(ctxs, u1_txt, g_out, strict=False):
        t1 = narrative_only(t1_raw)
        a1 = audit_narrative_against_ard(t1, res.ard)
        u2_text = narrative_only(go.history[0]["text"])
        a2 = audit_narrative_against_ard(u2_text, res.ard)
        rows.append({"context": name, "display": spec.template_id,
                     "U1_numbers": a1.n_numbers, "U1_unmatched": len(a1.unmatched_numbers),
                     "U2_numbers": a2.n_numbers, "U2_unmatched": len(a2.unmatched_numbers),
                     "G_numbers": go.audit.n_numbers, "G_unmatched": len(go.audit.unmatched_numbers),
                     "G_attempts": go.attempts, "G_fallback": go.used_fallback,
                     "U1_unmatched_values": a1.unmatched_numbers, "U2_unmatched_values": a2.unmatched_numbers,
                     "U1_text": t1, "U2_text": u2_text, "G_text": go.text})
    det = pd.DataFrame(rows)

    def arm_row(label, nn, un):
        n_num, n_un = int(det[nn].sum()), int(det[un].sum())
        return {"Pipeline": label, "Narratives": len(det), "Numbers audited": n_num, "Unmatched numbers": n_un,
                "Numeric drift rate": n_un / n_num if n_num else 0.0,
                "Narratives with any drift": float((det[un] > 0).mean())}
    table = pd.DataFrame([
        arm_row("U1: unconstrained LLM, raw counts (computes %/RD/CI itself)", "U1_numbers", "U1_unmatched"),
        arm_row("U2: LLM with ARD fact sheet, no audit", "U2_numbers", "U2_unmatched"),
        arm_row("G: ARD fact sheet + narrative_guard audit/repair/fallback", "G_numbers", "G_unmatched"),
    ])
    # drift-injection sensitivity on the final guarded narratives
    rng = random.Random(2026)
    inj = []
    for kind in ("last_digit", "sign_flip", "relative_10pct", "swap"):
        n_try = n_det = 0
        for _, r in det.iterrows():
            ard = next(c[2].ard for c in ctxs if c[0] == r["context"])
            for _ in range(10):
                t = inject(r["G_text"], rng, kind)
                if t is None or t == r["G_text"]:
                    continue
                n_try += 1
                n_det += not audit_narrative_against_ard(t, ard).passed
        inj.append({"Injected error": kind, "Trials": n_try, "Detected": n_det, "Detection rate": n_det / n_try if n_try else np.nan})
    inj_t = pd.DataFrame(inj)
    summ = {"model": model_tag, "n_contexts": len(det),
            "U1_drift_rate": float(table.iloc[0]["Numeric drift rate"]), "U2_drift_rate": float(table.iloc[1]["Numeric drift rate"]),
            "G_drift_rate": float(table.iloc[2]["Numeric drift rate"]),
            "U1_narratives_with_drift": float(table.iloc[0]["Narratives with any drift"]),
            "U2_narratives_with_drift": float(table.iloc[1]["Narratives with any drift"]),
            "G_fallback_rate": float(det["G_fallback"].mean()), "G_mean_attempts": float(det["G_attempts"].mean()),
            "G_repaired_by_llm": int(((det["G_attempts"] > 1) & ~det["G_fallback"]).sum()),
            "injection": {r["Injected error"]: r["Detection rate"] for r in inj}, "gate_pass": float(table.iloc[2]["Numeric drift rate"]) == 0.0}
    return table, det, inj_t, summ


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def figures(t2: pd.DataFrame, t3: pd.DataFrame, inj: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    arms = list(dict.fromkeys(t2["Planner"]))
    tiers = ["A: single-parameter", "B: multi-condition/OCMQ", "C: multi-display report", "D: adversarial"]
    w = 0.8 / len(arms)
    for i, arm in enumerate(arms):
        sub = t2[t2["Planner"] == arm].set_index("Tier")
        vals = [sub.loc[t, "Correct rejection"] if t.startswith("D") else sub.loc[t, "ARD execution match"] for t in tiers]
        ax.bar(np.arange(4) + (i - (len(arms) - 1) / 2) * w, vals, w, label=arm)
    ax.axhline(0.95, color="k", ls=":", lw=0.8)
    ax.set_xticks(np.arange(4), ["A\nexec match", "B\nexec match", "C\nexec match", "D\ncorrect rejection"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Proportion of prompts (n = 30 per tier)")
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_tier2_nl_to_ars.png", dpi=300)
    plt.close(fig)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.5, 3.4), gridspec_kw={"width_ratios": [1.2, 1]})
    a1.bar(["U1\nraw counts", "U2\nfact sheet", "G\nguarded"], 100 * t3["Numeric drift rate"], color=["#c00000", "#ed7d31", "#548235"])
    for i, v in enumerate(100 * t3["Numeric drift rate"]):
        a1.text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=8)
    a1.set_ylabel("Numbers not matching ARD (%)")
    a1.set_title("Narrative numeric drift", fontsize=9)
    a2.barh(inj["Injected error"], 100 * inj["Detection rate"], color="#1f4e79")
    for i, v in enumerate(100 * inj["Detection rate"]):
        a2.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=8)
    a2.set_xlim(0, 115)
    a2.set_xlabel("Injected errors detected (%)")
    a2.set_title("Auditor sensitivity", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig_tier3_narrative_drift.png", dpi=300)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["cache", "anthropic"], default="cache")
    ap.add_argument("--model", default=os.environ.get("STFIG_LLM_MODEL", ""))
    args = ap.parse_args()
    meta = CACHE_DIR / "model.txt"
    model_tag = args.model or (meta.read_text().strip() if meta.exists() else "")
    if not model_tag:
        print("No model tag: pass --model or keep validation/llm_cache/model.txt", file=sys.stderr)
        return 2
    backend = anthropic_backend(model_tag) if args.backend == "anthropic" else None
    run_all(backend, model_tag)
    return 0


def run_all(backend: Backend | None, model_tag: str) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    data, ocmq = load_all()
    t2, d2, s2 = tier2(data, ocmq, backend, model_tag)
    t3, d3, inj, s3 = tier3(data, ocmq, backend, model_tag)
    t2.to_csv(OUT / "table2_nl_to_ars.csv", index=False)
    d2.to_csv(OUT / "tier2_prompt_level.csv", index=False)
    t3.to_csv(OUT / "table3_narrative_drift.csv", index=False)
    d3.to_csv(OUT / "tier3_narrative_level.csv", index=False)
    inj.to_csv(OUT / "table3b_injection_sensitivity.csv", index=False)
    (OUT / "tier2_summary.json").write_text(json.dumps(s2, indent=2))
    (OUT / "tier3_summary.json").write_text(json.dumps(s3, indent=2))
    figures(t2, t3, inj)
    print(t2.to_string(index=False))
    print(t3.to_string(index=False))
    print(inj.to_string(index=False))
    return {"tier2": s2, "tier3": s3}


if __name__ == "__main__":
    raise SystemExit(main())
