"""Build manuscript/paper3_draft.md from paper3_outline.md structure, pulling EVERY validation metric
programmatically from manuscript/validation_tables/ (no hand-typed numbers).

    python manuscript/build_draft.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VT = ROOT / "manuscript" / "validation_tables"


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def md_table(df: pd.DataFrame, floatfmt: dict | None = None) -> str:
    floatfmt = floatfmt or {}
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                if pd.isna(v):
                    cells.append("–")
                elif c in floatfmt:
                    cells.append(floatfmt[c](v))
                else:
                    cells.append(f"{v:.3g}")
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> None:
    t1 = pd.read_csv(VT / "table1_concordance.csv")
    s1 = json.loads((VT / "tier1_summary.json").read_text())
    t2 = pd.read_csv(VT / "table2_nl_to_ars.csv")
    s2 = json.loads((VT / "tier2_summary.json").read_text())
    d2 = pd.read_csv(VT / "tier2_prompt_level.csv")
    t3 = pd.read_csv(VT / "table3_narrative_drift.csv")
    inj = pd.read_csv(VT / "table3b_injection_sensitivity.csv")
    s3 = json.loads((VT / "tier3_summary.json").read_text())
    d3 = pd.read_csv(VT / "tier3_narrative_level.csv")
    s3c = {sp: json.loads((VT / f"tier3c_summary_{sp}.json").read_text()) for sp in ("dev", "heldout")}
    t3c = pd.concat([pd.read_csv(VT / f"table3c_swap_detection_{sp}.csv").assign(Contexts=sp) for sp in ("dev", "heldout")])
    t3c = t3c[["Contexts", "Swap target", "Swap type", "Trials", "Membership audit", "Proximity audit", "Bound check"]]
    hx = s3c["heldout"]["swap_detection"]
    oc = json.loads((VT / "ocmq_official_summary.json").read_text())
    s2b = json.loads((VT / "tier2b_summary.json").read_text())
    t2b = pd.read_csv(VT / "table2b_paraphrase_robustness.csv")
    arm_only = pd.read_csv(VT / "archive_demo_dictionary_v1" / "table3c_swap_detection_heldout.csv")
    ao = {(r["Swap type"]): r["Bound check"] for _, r in arm_only[arm_only["Swap target"].str.startswith("bound")].iterrows()}
    allc = pd.read_csv(VT / "ocmq_official_all_comparisons.csv")
    hypo = allc[(allc.ocmq == "Hypoglycemia") & (allc.scope == "Algorithmic")].set_index("comparison")
    hypo_n = {a: int(hypo.iloc[0][f"n_{a}"]) for a in ("Placebo", "Xanomeline High Dose", "Xanomeline Low Dose")}
    hypo_ld = hypo.loc["Xanomeline Low Dose vs Placebo"]
    hy = oc["hypersensitivity_hd"]
    def rdci(x):
        return f"{100 * x['risk_diff']:.1f} percentage points (95% CI {100 * x['rd_ci_low']:.1f} to {100 * x['rd_ci_high']:.1f})"
    rver = (ROOT / "validation" / "reference_outputs" / "r_session_versions.txt").read_text().strip().splitlines()
    inv_readme = ROOT / "validation" / "llm_cache" / "invalidated_run1_angle_bracket_transport" / "README.txt"
    d1 = pd.read_csv(inv_readme.parent / "tier2_prompt_level.csv")
    f1 = d1[d1.arm.str.startswith("Full") & (d1.tier != "D")]
    run1_exec = f1["exec_match"].astype(bool).mean()
    run1_sem = int((f1["rejection_code"] == "SEMANTIC_INVALID").sum())
    full = d2[d2.arm.str.startswith("Full")]
    fails = full[(full.tier != "D") & (~full.correct.astype(bool))]
    n_false_rej = int((fails.status == "rejected").sum())
    n_wrong_acc = int((fails.status == "accepted").sum())
    stress = s1["edish_stress"]
    model = s2["model"].split("|")[0]
    t2_main = t2[t2.Planner.str.startswith("Full")].drop(columns="Planner")
    t2_cmp = t2[t2.Tier.isin(["A-C pooled", "D: adversarial"])]
    pfmt = {c: (lambda v: pct(v)) for c in ("Membership audit", "Proximity audit", "Bound check", "Valid ARS JSON", "Exact spec match", "ARD execution match", "Correct rejection",
                                           "Numeric drift rate", "Narratives with any drift", "Detection rate")}
    t1f = t1.copy()
    t1f["Max |delta| (non-count)"] = t1f["Max |delta| (non-count)"].map(lambda v: f"{v:.1e}")
    t1f = t1f.rename(columns={"Max |delta| (non-count)": "Max abs. difference (non-count)"})
    u1_ci_examples = d3.loc[d3.context == "AEOV default", "U1_unmatched_values"].iloc[0]

    txt = f"""# Executable Regulatory Safety Reporting: Combining CDISC ADaM, FDA OCMQ v4.1, and Guardrailed Generative AI for Standard Safety Tables and Figures

*Draft generated programmatically by `manuscript/build_draft.py` from `manuscript/validation_tables/`. Target venue: Therapeutic Innovation & Regulatory Science. All numbers below are read from validation outputs; do not edit them by hand.*

## Abstract

**Background.** FDA's Standard Safety Tables and Figures Integrated Guide (STF-IG) and Office of New Drugs Custom Medical Queries (OCMQs) standardise premarket safety review. Reviewers want natural-language (NL) interaction and drafted narratives, but large language models (LLMs) are unreliable at arithmetic.
**Methods.** `stfig-review-studio` confines GenAI to *specification planning* and *grounded narration*: NL requests become validated CDISC Analysis Results Standard (ARS)-style specifications, a deterministic engine computes every statistic into an Analysis Results Dataset (ARD), and narratives are checked against the ARD. Using CDISC Pilot 01 and the official OCMQ v4.1 workbook ({oc['n_ocmq']} queries), we tested concordance with an independent R implementation, a 120-prompt NL-to-ARS benchmark with LLM-reworded variants, and narrative numeric drift and attribution.
**Results.** {s1['n_statistics_compared']} ARD statistics matched the R reference (all {s1['n_count_statistics']} counts exact; maximum difference {s1['max_abs_delta_overall']:.1e}). The planner pipeline matched {pct(s2['full_exec_match_AC'])} of 90 in-scope prompts on executed ARD ({pct(s2b['exec_match_AC_paraphrase'])} of {int((t2b.loc[t2b.Tier == 'A-C pooled', 'Kept (equivalent)']).iloc[0])} prompts reworded by another LLM) and rejected {pct(s2['full_adversarial_rejection'])} of 30 adversarial prompts. An unconstrained LLM produced narratives with {pct(s3['U1_drift_rate'])} unmatched numbers; ARD-grounded narratives had {pct(s3['U2_drift_rate'])}. Auditing numbers for membership in the ARD missed all value swaps; a fact-bound mode with deterministic arm and category attribution detected {pct(hx['bound draft (B) / cross-arm']['Bound check'])} of cross-arm and {pct(hx['bound draft (B) / same-arm']['Bound check'])} of within-arm swaps in held-out contexts.
**Conclusions.** Separating GenAI planning from deterministic ARD execution gives exact, reproducible STF-IG outputs. Grounding, not post-hoc numeric auditing, removed narrative drift, and binding cited numbers to ARD facts addressed misattribution.

## 1. Introduction

The STF-IG [1] defines standard displays for clinical safety review, and OND's OCMQs group MedDRA preferred terms (PTs) into Narrow and Broad queries, with Algorithmic components for selected conditions (MAPP 6025.8; OCMQ v4.1) [2–4]. Generative AI could reduce the cost of re-specifying displays (windows, cohorts, query scopes) and of drafting review text, but LLM-computed statistics are not reproducible and can be silently wrong. We therefore enforce a *Zero-LLM-Math rule*: the LLM may only propose an analysis specification or prose that cites pre-computed numbers; every statistic comes from deterministic code and is serialised in a CDISC ARS-aligned ARD [7].

## 2. Architecture of `stfig-review-studio` (Figure 1)

1. **ADaM layer** (`db/adam_loader.py`): `.xpt`/`.csv`/`.parquet` ingestion into DuckDB; strict validation of required variables, numeric types, Y/N flag codelists, one-record-per-subject ADSL, ADLB ULN > 0, and cross-domain referential/arm consistency.
2. **Deterministic engine** (`engine/`): six STF-IG displays; Miettinen–Nurminen (MN) score CIs [5,6] for risk differences (closed-form restricted MLE, Brent root-finding at $10^{{-14}}$), MN and log CIs for relative risks, exact-Poisson exposure-adjusted incidence rates (EAIR), OCMQ Narrow/Broad (broad = narrow ∪ broad-only PTs) Algorithmic OCMQs read from the FDA workbook (Hypersensitivity category pairs within 7 days; Hypoglycemia glucose thresholds and AE–laboratory timing; algorithms needing unavailable data are reported as not computed rather than approximated) or simple JSON-declared rules for custom dictionaries, and eDISH quadrants [9,10]. Every display emits an ARD (long format, unrounded, deterministic JSON with SHA-256 input fingerprints).
3. **Specification schema** (`spec.py`): `ARSModificationSpec` (template, population flag, TEAE window, OCMQ scope/names/algorithmic, typed cohort filters, subgroup variables, control arm, α, eDISH axis) and `ReportSpec`; `extra='forbid'` everywhere.
4. **Guarded GenAI**: `nl_to_ars.py` (deterministic pre-screen → LLM planner returning JSON → Pydantic schema validation → semantic validation against loaded data); `narrative_guard.py` (precision-aware numeric audit → LLM repair loop → deterministic template fallback, so no unmatched number can be emitted); `bound_narrative.py` (default: the LLM cites ARD facts by identifier, the engine renders numbers, and a deterministic checker enforces arm and category attribution).
5. **Studio and reporting**: FastAPI service, Streamlit studio (drag-and-drop ADaM, live OCMQ Narrow/Broad toggles, Plotly forest and eDISH, co-pilot), and DOCX/HTML report composer embedding the full ARS/ARD JSON bundle.

## 3. Validation methodology

**Data.** CDISC Pilot 01 ADaM from `pharmaverseadam` [11] (254 safety-population subjects in three arms). OCMQ analyses use the official FDA OCMQ v4.1 workbook ({oc['n_ocmq']} queries; {oc['n_terms_narrow']} Narrow, {oc['n_terms_broad']} Broad and {oc['n_terms_alg_only']} algorithmic-only PT assignments after collapsing case-variant duplicates), read from its Consolidated List sheet; Broad searches comprise Narrow plus Broad terms, and algorithmic-only terms enter only the algorithm. Of the four algorithmic OCMQs, Hypersensitivity is defined from AE data alone (any Narrow term, or terms from two of categories B upper-airway/respiratory, C angioedema/topical and D systemic with onset within 7 days) and was implemented. Hypoglycemia was also implemented from AE and ADLB data: any Narrow term; plasma glucose < 54 mg/dL; a Broad-only or one of the workbook's 22 supplemental terms (parsed from the workbook text) starting within 7 days of a glucose < 70 mg/dL; or at least two such AE records and two glucose values < 70 mg/dL (pilot glucose is reported in mmol/L and converted at 18.016 mg/dL per mmol/L; post-baseline values; the pilot does not flag fasting status and its chemistry glucose was treated as plasma glucose). Hyperglycemia (concomitant diabetes medications, fasting glucose) and Muscle Injury (CK-MB, urine myoglobin) need data that CDISC Pilot 01 does not provide and were not computed. Pilot preferred terms (an older MedDRA version) matched {oc['pilot_teae_pts_matched']}/{oc['pilot_teae_pts']} TEAE PTs to at least one OCMQ, covering {pct(oc['pilot_teae_records_covered'])} of TEAE records. All GenAI benchmarks below use v4.1 names; an earlier run with a 10-query demonstration dictionary is archived (`validation_tables/archive_demo_dictionary_v1/`).

**Tier 1 – concordance.** An independent R implementation ({', '.join(rver)}) parsed the OCMQ workbook itself with `readxl` and used `cards::ard_continuous/ard_categorical` (demographics), dplyr (subject-level incidence), [8] `ratesci::scoreci(contrast = "RD", skew = FALSE, bcf = TRUE)` (MN CIs) and `poisson.test` (EAIR CIs). Ten configurations covered all six displays including TEAE windows of 28, 30 and 42 days and a filtered cohort (female, age ≥ 65). Statistics were joined on (configuration, display, analysis, group, level, statistic); acceptance required 100% key coverage, exact counts and $|\\Delta| \\le 10^{{-6}}$. A 300-subject synthetic ADLB with planted potential Hy's Law and Temple's corollary cases tested eDISH classification against a known truth key. The MN implementation was additionally checked on a 34-cell grid including zero and boundary cells against `ratesci` (precision 12) and `DescTools`.

**Tier 2 – NL-to-ARS benchmark.** 120 reviewer-style prompts (30 per tier: A single-parameter, B multi-condition/OCMQ, C multi-display reports, D adversarial: invalid variables, unsupported statistics, out-of-scope/unsafe requests) with gold specifications. The deterministic pre-screen was frozen before any prompt was written (`validation/PRESCREEN_FREEZE.txt`). Planner LLM: {model} (thinking disabled, provider-default temperature; one sample per prompt; all responses cached for exact replay). Metrics: valid ARS JSON (accepted after all validators), exact spec match (canonicalised), ARD execution match (both specs executed; identical ARD records), and correct rejection for tier D. Arms: full pipeline; ablation without pre-screen; offline keyword planner.

**Tier 3 – narrative drift.** For 24 display contexts we compared (U1) an unconstrained LLM given only counts and asked for percentages, risk differences and CIs; (U2) the LLM given the ARD fact sheet without audit; and (G) the guarded pipeline (audit, ≤ 2 repairs, template fallback). Drift = numbers in the prose that do not equal an ARD value at the displayed precision (code blocks emitted before the prose were excluded identically for all arms). Auditor sensitivity was measured by injecting single errors into the guarded narratives (10 trials per narrative per error type, seed 2026).

**Tier 2b – phrasing robustness.** Each benchmark prompt was rewritten once by a different LLM ({s2b['paraphraser'].split('|')[0]}) in one of four reviewer styles (terse with abbreviations, verbose with clinical context, informal with typos, question form). A rewrite was kept only if every number survived and an independent judge model ({s2b['judge'].split('|')[0]}) found it equivalent in displays and parameters (or in its out-of-scope content); the unchanged planner was scored against the unchanged gold. This reduces phrasing bias; the tasks remain author-selected.

**Tier 3c – attribution (follow-up, developed after Tier 3).** `genai/bound_narrative.py` gives the LLM a numbered fact table derived from the ARD and requires placeholders (`[[F12.pct]]`) instead of digits; the engine renders the numbers. A deterministic check rejects free digits and invalid placeholders and requires each placeholder to be attributed, by a hierarchical clause/parenthesis rule, to its own arm (comparisons must also name their active arm) and, when a display has more than one value of a dimension, to its own category: AE category, OCMQ name and Narrow/Broad/Algorithmic scope, subgroup level or eDISH quadrant (demographics are checked for arm only). ≤ 2 repairs, then template fallback. The same rules applied to free text give a *proximity audit*. An arm-only first version was developed over three iterations and evaluated once on held-out contexts (cross-arm swap detection {pct(ao['cross-arm'])}, same-arm {pct(ao['same-arm'])}); category binding was then added, refined over one further iteration on the 24 development contexts (correcting a sentence splitter that broke inside parentheses), frozen (`validation/ATTRIBUTION_CHECKER_FREEZE.txt`), and evaluated on 16 held-out contexts with different windows, cohorts, OCMQ subsets, comparators and CI levels. Swap injection exchanged two numbers (free text) or two same-field placeholders (bound drafts), classified as cross-arm or same-arm (seed 2026, ≤ 10 per narrative).

## 4. Results

### Table 1. Numerical concordance of six STF-IG displays vs independent R `{{pharmaverse}}` reference

{md_table(t1f)}

Overall: {s1['n_statistics_compared']} statistics, {s1['n_unmatched_keys']} unmatched keys, max $|\\Delta|$ = {s1['max_abs_delta_overall']:.1e}. eDISH stress test: quadrant agreement {pct(stress['quadrant_agreement'])} for {stress['n_subjects']} subjects; potential Hy's Law {stress['hys_law_detected']}/{stress['hys_law_planted']} detected, {stress['hys_law_false_positive']} false positives; Temple's corollary {stress['temples_detected']}/{stress['temples_planted']}.

### OCMQ v4.1 findings in CDISC Pilot 01 (screening, unadjusted)

{oc['ocmq_with_any_teae']} of {oc['n_ocmq']} OCMQs contained at least one TEAE. Of {oc['n_comparisons']} OCMQ × scope × comparison risk differences, {oc['n_lower_ci_above_zero']} had a lower 95% confidence bound above zero (no multiplicity adjustment; screening use as in the STF-IG), involving {', '.join(oc['ocmq_with_lower_ci_above_zero'])}. The largest was {oc['top']['ocmq']} ({oc['top']['scope']}, {oc['top']['comparison']}): {rdci({'risk_diff': oc['top']['rd'], 'rd_ci_low': oc['top']['lo'], 'rd_ci_high': oc['top']['hi']})}. For Hypersensitivity (Xanomeline High Dose vs Placebo) the Broad query was elevated, {rdci(hy['Broad'])}, whereas the Narrow query, {rdci(hy['Narrow'])}, and the algorithm, {rdci(hy['Algorithmic'])}, were not; the category-pair criterion added {oc['hypersensitivity_pairs_added_subjects']} subjects beyond the Narrow terms because no subject had an upper-airway/respiratory or systemic hypersensitivity term. The Broad excess therefore consisted of isolated topical reactions rather than multi-system patterns the algorithm is designed to flag (Figure 2a). The Hypoglycemia algorithm identified {hypo_n['Placebo']}, {hypo_n['Xanomeline High Dose']} and {hypo_n['Xanomeline Low Dose']} subjects in the placebo, high-dose and low-dose arms (low dose vs placebo {rdci(hypo_ld)}); no subject had a Hypoglycemia OCMQ term, so all came from the laboratory and supplemental-term criteria.

### Table 2. NL-to-ARS accuracy and adversarial rejection (full pipeline)

{md_table(t2_main, pfmt)}

Comparison of planner arms (pooled in-scope tiers and adversarial tier):

{md_table(t2_cmp, pfmt)}

Of the {len(fails)} in-scope failures of the full pipeline, {n_false_rej} were false rejections (the model refusing numeric AGE thresholds such as "75 or older") and {n_wrong_acc} were accepted specifications that executed to a different ARD (wrong scope or template; in one report the model also attached the requested 42-day window to demographics and eDISH, where it has no effect but is recorded in the ARD, which strict execution matching counts as a mismatch); none produced a number.

### Table 2b. Phrasing robustness (Tier 2b)

{md_table(t2b, {c: (lambda v: pct(v)) for c in ("Correct (paraphrase)", "Correct (original, same items)")})}

Of {s2b['n_prompts']} rewrites, {s2b['n_kept']} were kept; exclusions: {', '.join(f"{v} {k}" for k, v in s2b['exclusion_reasons'].items())}. On kept in-scope items, execution match was {pct(s2b['exec_match_AC_paraphrase'])} for the rewrites and {pct(s2b['exec_match_AC_original_same_items'])} for the original wording of the same items ({s2b['n_discordant']} discordant items, {s2b['discordant_paraphrase_worse']} worse and {s2b['discordant_paraphrase_better']} better under rewriting); all kept adversarial rewrites were rejected ({pct(s2b['adversarial_rejection_paraphrase'])}). Removing the deterministic pre-screen changed no outcome on this benchmark (adversarial rejection {pct(s2['ablation_adversarial_rejection'])}), so its value here is defence-in-depth only.

### Table 3. Narrative numeric drift

{md_table(t3, pfmt)}

In the AE-overview context, the unconstrained narrative's percentages all matched the ARD; its unmatched values ({u1_ci_examples}) were confidence bounds (the model computed Wald rather than MN intervals) and EAIRs expressed on a different scale. Other contexts were not individually classified (narrative-level text is in `tier3_narrative_level.csv`). With the ARD fact sheet (U2) no drift occurred, so the guard's repair loop and fallback were never triggered ({s3['G_repaired_by_llm']} repairs, fallback rate {pct(s3['G_fallback_rate'])}); the 0.0% of arm G is guaranteed by construction.

### Table 3b. Auditor sensitivity to injected errors

{md_table(inj, pfmt)}

### Table 3d. Swap detection by auditing approach (Tier 3c)

{md_table(t3c, pfmt)}

On held-out contexts, {pct(s3c['heldout']['B_first_attempt_pass'])} of fact-bound drafts passed the checks at the first attempt and {pct(s3c['heldout']['B_final_pass'])} after repair (fallback {pct(s3c['heldout']['B_fallback_rate'])}); all rendered narratives passed the membership audit by construction (development contexts: first attempt {pct(s3c['dev']['B_first_attempt_pass'])}, final {pct(s3c['dev']['B_final_pass'])}, fallback {pct(s3c['dev']['B_fallback_rate'])}). Of the free-text narratives, {pct(s3c['heldout']['U2_share_using_respectively'])} (held-out) used "respectively" constructions, whose attribution no proximity rule can verify; only {pct(s3c['heldout']['U2_proximity_attribution'])} of their numbers were attributable to a matching fact of the nearest arm.

**Figure 2.** (a) `fig2a_forest_ocmq_narrow_broad.png`: OCMQ v4.1 Narrow/Broad/Algorithmic risk differences, Xanomeline High Dose vs Placebo, for OCMQs with any lower bound above zero plus the two implemented algorithmic OCMQs (Hypersensitivity, Hypoglycemia); (b) `fig2b_edish_pilot.png`: eDISH. Benchmark figures: `fig_tier2_nl_to_ars.png`, `fig_tier3_narrative_drift.png`, `fig_tier3c_swap_detection_heldout.png` (all 300 DPI).

## 5. Discussion

Separating planning from execution makes GenAI assistance auditable: every number in a report is traceable to an ARD record and input-data fingerprint, consistent with CDISC ARS and 21 CFR Part 11-inspired traceability. Three findings qualify the GenAI claims. First, the decisive control against numeric drift was *grounding* (supplying pre-computed values), not post-hoc auditing. Second, membership-based auditing is a weak detector of plausible errors: a wrong number frequently coincides with another ARD value, and value swaps are invisible ({pct(s3['injection']['swap'], 0)} detection). Binding each cited number to its ARD record closes most of this gap for errors *across* arms ({pct(hx['bound draft (B) / cross-arm']['Bound check'])} detection on held-out contexts) at the cost of stricter phrasing rules and some fallbacks; adding category binding raised detection of misattribution *within* an arm (e.g. one OCMQ's rate cited for another) from {pct(ao['same-arm'])} to {pct(hx['bound draft (B) / same-arm']['Bound check'])}. Undetected swaps are those between facts that share arm and category but differ in a dimension the checker does not bind (e.g. demographic levels). Third, the residual planner errors were conservative (mostly false rejections); none bypassed validation.

**Limitations.** (i) Two of four algorithmic OCMQs (Hyperglycemia, Muscle Injury) could not be computed from CDISC Pilot 01; the Hypoglycemia algorithm treats unflagged chemistry glucose as plasma glucose; and the pilot's older MedDRA coding left {pct(1 - oc['pilot_teae_records_covered'])} of TEAE records outside every OCMQ. (ii) The R reference was written by the same team from the same derivation rules; it independently tests arithmetic and CI algorithms (cards, ratesci), not the rules' regulatory correctness. (iii) The benchmark tasks are author-selected and English-only, and the planner was one LLM with one sample per prompt; rewording by another model (Tier 2b) addresses phrasing but not task selection, and the rewrites and equivalence judge are themselves LLM outputs. Confidence intervals on tier-level proportions (n = 30) are wide. (iv) A first benchmark run was invalidated because the LLM gateway replaced '<'/'>' in system prompts (AGE levels '>=65', '<65'); in run 1, {run1_sem}/90 in-scope prompts were rejected for that reason and execution match was {pct(run1_exec)}. Run 2 sent the identical instructions in the user turn; both runs' caches are archived. (v) The attribution checker is rule-based English clause parsing developed on our own contexts; the held-out set (n = 16) is small and drawn from the same study. (vi) CDISC Pilot 01 lacks action-taken data (AEACN), so "TEAE leading to drug withdrawal" is 0 by construction.

## 6. Conclusion

A deterministic, ARD-emitting STF-IG/OCMQ engine with GenAI confined to specification and grounded narration reproduces an independent R implementation to {s1['max_abs_delta_overall']:.0e}, plans {pct(s2['full_exec_match_AC'], 0)} of in-scope reviewer requests exactly, rejects all adversarial requests in our benchmark, eliminates narrative numeric drift observed with unconstrained LLM use, and, with fact binding, detects most misattributed numbers that a numeric audit cannot see.

## Reproducibility

```
python scripts/fetch_project3_data.py            # pharmaverseadam export (Rscript) + synthetic eDISH
Rscript validation/r_reference/stfig_reference.R .
python validation/verify_concordance.py          # Tier 1
python validation/eval_nl_prompts.py             # Tier 2/3 replay from validation/llm_cache
python validation/eval_paraphrase.py             # Tier 2b replay
python validation/eval_attribution.py            # Tier 3c replay (dev + held-out)
python manuscript/build_draft.py
pytest -q
```

## References
1. U.S. Food and Drug Administration. Standard Safety Tables and Figures: Integrated Guide, version 2.0. April 2025. https://www.fda.gov/media/187065/download
2. U.S. Food and Drug Administration, Center for Drug Evaluation and Research. MAPP 6025.8. Good Review Practices: OND Custom Medical Queries. Effective 13 June 2025. https://www.fda.gov/media/187067/download
3. U.S. Food and Drug Administration. Office of New Drugs Custom Medical Queries (OCMQs), version 4.1 workbook. https://www.fda.gov/drugs/development-resources/office-new-drugs-custom-medical-queries-ocmqs
4. Proestel S, Popat V, Unger EF, Jeng LJB. The development and use of Office of New Drugs Custom Medical Queries for safety analyses of clinical trial data. Drug Saf. 2025;48(12):1331–1337. doi:10.1007/s40264-025-01582-1
5. Miettinen O, Nurminen M. Comparative analysis of two rates. Stat Med. 1985;4(2):213–226. doi:10.1002/sim.4780040211
6. Farrington CP, Manning G. Test statistics and sample size formulae for comparative binomial trials with null hypothesis of non-zero risk difference or non-unity relative risk. Stat Med. 1990;9(12):1447–1454. doi:10.1002/sim.4780091208
7. CDISC. Analysis Results Standard (ARS), version 1.0. https://github.com/cdisc-org/analysis-results-standard
8. Laud PJ. Equal-tailed confidence intervals for comparison of rates. Pharm Stat. 2017;16(5):334–348. doi:10.1002/pst.1813
9. Watkins PB, Desai M, Berkowitz SD, Peters G, Horsmans Y, Larrey D, et al. Evaluation of drug-induced serious hepatotoxicity (eDISH). Drug Saf. 2011;34(3):243–252. doi:10.2165/11586600-000000000-00000
10. U.S. Food and Drug Administration. Guidance for Industry. Drug-Induced Liver Injury: Premarketing Clinical Evaluation. July 2009.
11. pharmaverse. pharmaverseadam: ADaM test data sets (R package, version 1.4.0), derived from the CDISC SDTM/ADaM Pilot 01 study; cards (version 0.9.0) and cardx (R packages).
"""
    (ROOT / "manuscript" / "paper3_draft.md").write_text(txt, encoding="utf-8")
    print("wrote manuscript/paper3_draft.md")


if __name__ == "__main__":
    main()
