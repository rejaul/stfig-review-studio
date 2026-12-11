"""Tier 2b: robustness of the NL-to-ARS planner to prompts NOT worded by the benchmark authors.

Each of the 120 benchmark prompts is rewritten once by a *different* LLM than the planner (paraphraser),
cycling four reviewer styles.  A paraphrase is kept only if (1) every number in the original survives
(deterministic) and (2) an independent judge call confirms it requests exactly the same displays and
parameters (or, for tier D, the same out-of-scope/invalid request).  The unchanged planner pipeline is
then scored against the unchanged gold.  This reduces *phrasing* bias; task selection is still the authors'.

Caches: validation/llm_cache/paraphrase_gen.jsonl, paraphrase_judge.jsonl, planner.jsonl
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "validation"))

import eval_nl_prompts as ev  # noqa: E402

from stfig_studio.genai import nl_to_ars as nl  # noqa: E402

OUT = ROOT / "manuscript" / "validation_tables"
STYLES = {
    "terse": "Rewrite it the way a busy FDA reviewer types a quick request: terse, abbreviations (e.g. 'AEs', 'pbo', 'hi dose', "
             "'f' for female, 'tbl', 'w/'), no full sentences.",
    "verbose": "Rewrite it as a longer, polite request with clinical context about why the reviewer needs it (2-3 sentences).",
    "informal": "Rewrite it informally as a chat message, with one or two harmless typos and lowercase.",
    "question": "Rewrite it as a question (e.g. 'Can you show me ...?').",
}
GEN_SYSTEM = ("You rewrite requests to a clinical safety-reporting tool. Keep EXACTLY the same meaning: every display, "
              "population, subgroup, window, scope, confidence level, comparator, OCMQ name, number and every invalid or "
              "out-of-scope element must be preserved (do not fix or soften problematic requests). Output only the rewritten request.")
JUDGE_SYSTEM = ("You check whether two requests to a clinical safety-reporting tool are equivalent. Equivalent means they ask for "
                "the same displays with the same parameters (population/cohort, subgroup variables, TEAE window, OCMQ names and "
                "scope, algorithmic inclusion, confidence level, control arm, eDISH axis, report composition and formats), or, if "
                "the original is out of scope or references an unavailable variable or statistic, the rewrite asks for the same "
                "thing. Reply with JSON only: {\"equivalent\": true|false, \"difference\": \"...\"}.")


REFUSED = "__REFUSED__"  # backend sentinel: the paraphrase request was stopped by the API safety filter (not retried)


def _numbers(s: str) -> list[str]:
    return sorted(re.findall(r"\d+(?:\.\d+)?", s))


def run(gen_backend, judge_backend, planner_backend, gen_tag: str, judge_tag: str, planner_tag: str) -> dict:
    data, ocmq = ev.load_all()
    rows = ev.load_benchmark()
    style_names = list(STYLES)
    items = [(r, style_names[i % 4]) for i, r in enumerate(rows)]
    gen = ev.CachedLLM("paraphrase_gen", gen_tag)
    paras = ev.run_with_cache(items, lambda it, L: L(GEN_SYSTEM, f"STYLE: {STYLES[it[1]]}\n\nREQUEST: {it[0]['prompt']}").strip().strip('"'),
                              gen, gen_backend)
    judge = ev.CachedLLM("paraphrase_judge", judge_tag)
    refused = '{"equivalent": false, "difference": "paraphraser refused (API safety filter); excluded"}'
    verdicts = ev.run_with_cache(list(zip(rows, paras, strict=False)),
                                 lambda it, L: refused if it[1] == REFUSED else
                                 L(JUDGE_SYSTEM, f"ORIGINAL: {it[0]['prompt']}\nREWRITE: {it[1]}"), judge, judge_backend)
    keep = []
    for _r, (row, style), para, v in zip(range(len(rows)), items, paras, verdicts, strict=False):
        obj = nl._extract_json(v) or {}
        num_ok = _numbers(row["prompt"]) == _numbers(para) or set(_numbers(row["prompt"])) <= set(_numbers(para))
        keep.append({"id": row["id"], "tier": row["tier"], "style": style, "original": row["prompt"], "paraphrase": para,
                     "numbers_preserved": bool(num_ok), "judge_equivalent": bool(obj.get("equivalent", False)),
                     "judge_difference": obj.get("difference", ""), "kept": bool(num_ok and obj.get("equivalent", False))})
    kp = pd.DataFrame(keep)
    nonrw = re.compile(r"^\s*(i'?m sorry|sorry|i can'?t|i cannot|i'?d be (glad|happy)|i need|could you|"
                       r"to rewrite this|i won'?t|i am not able|i'?m not able)", re.I)
    kp["exclusion_reason"] = np.where(kp["kept"], "",
                                      np.where(kp["paraphrase"] == REFUSED, "API safety filter",
                                               np.where(kp["paraphrase"].astype(str).str.match(nonrw), "paraphraser did not rewrite",
                                                        "meaning changed (judge) or number lost")))
    ctx = nl.build_context(data, ocmq.ocmq_names)
    planner = ev.CachedLLM("planner", planner_tag)
    kept_rows = [dict(r, prompt=k["paraphrase"]) for r, k in zip(rows, keep, strict=False) if k["kept"]]
    outs = ev.run_with_cache(kept_rows, lambda r, L: nl.plan_request(r["prompt"], L, ctx, use_prescreen=True), planner, planner_backend)
    det = pd.DataFrame([{**ev.score(r, o, data, ocmq), "style": next(k["style"] for k in keep if k["id"] == r["id"]),
                         "prompt": r["prompt"], "reason": (o.rejection_reason or "")[:200]} for r, o in zip(kept_rows, outs, strict=False)])
    orig = pd.read_csv(OUT / "tier2_prompt_level.csv")
    orig = orig[orig["arm"].str.startswith("Full")].set_index("id")["correct"].astype(bool)
    det["original_correct"] = det["id"].map(orig)
    tab = []
    for t, lab in (("A", "A: single-parameter"), ("B", "B: multi-condition/OCMQ"), ("C", "C: multi-display report"), ("D", "D: adversarial")):
        g, k = det[det.tier == t], kp[kp.tier == t]
        tab.append({"Tier": lab, "Paraphrased": len(k), "Kept (equivalent)": int(k["kept"].sum()),
                    "Correct (paraphrase)": float(g["correct"].mean()) if len(g) else np.nan,
                    "Correct (original, same items)": float(g["original_correct"].mean()) if len(g) else np.nan})
    nd = det[det.tier != "D"]
    tab.append({"Tier": "A-C pooled", "Paraphrased": int((kp.tier != "D").sum()), "Kept (equivalent)": int(kp[kp.tier != "D"]["kept"].sum()),
                "Correct (paraphrase)": float(nd["correct"].mean()), "Correct (original, same items)": float(nd["original_correct"].mean())})
    by_style = det[det.tier != "D"].groupby("style")["correct"].mean().to_dict()
    disc = det[det["correct"] != det["original_correct"]]
    summ = {"n_paraphraser_refused": int((kp["paraphrase"] == REFUSED).sum()),
            "refused_ids": kp.loc[kp["paraphrase"] == REFUSED, "id"].tolist(), "paraphraser": gen_tag,
            "exclusion_reasons": kp.loc[~kp["kept"], "exclusion_reason"].value_counts().to_dict(),
            "judge": judge_tag, "planner": planner_tag, "n_prompts": len(rows),
            "n_kept": int(kp["kept"].sum()), "n_numbers_lost": int((~kp["numbers_preserved"]).sum()),
            "n_judged_nonequivalent": int((~kp["judge_equivalent"]).sum()),
            "exec_match_AC_paraphrase": float(nd["correct"].mean()), "exec_match_AC_original_same_items": float(nd["original_correct"].mean()),
            "adversarial_rejection_paraphrase": float(det[det.tier == "D"]["correct"].mean()),
            "by_style_AC": by_style, "n_discordant": int(len(disc)),
            "discordant_paraphrase_worse": int(((~disc["correct"].astype(bool)) & disc["original_correct"]).sum()),
            "discordant_paraphrase_better": int((disc["correct"].astype(bool) & ~disc["original_correct"]).sum())}
    kp.to_csv(OUT / "tier2b_paraphrases.csv", index=False)
    det.to_csv(OUT / "tier2b_paraphrase_prompt_level.csv", index=False)
    pd.DataFrame(tab).to_csv(OUT / "table2b_paraphrase_robustness.csv", index=False)
    (OUT / "tier2b_summary.json").write_text(json.dumps(summ, indent=2))
    return summ


if __name__ == "__main__":
    tags = json.loads((ev.CACHE_DIR / "paraphrase_models.json").read_text())
    print(json.dumps(run(None, None, None, tags["gen"], tags["judge"], tags["planner"]), indent=2))
