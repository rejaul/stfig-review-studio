# Executable Regulatory Safety Reporting: Combining CDISC ADaM, FDA OCMQ v4.1, and Guardrailed Generative AI for Standard Safety Tables and Figures

*Draft generated programmatically by `manuscript/build_draft.py` from `manuscript/validation_tables/`. Target venue: Therapeutic Innovation & Regulatory Science. All numbers below are read from validation outputs; do not edit them by hand.*

## Abstract

**Background.** FDA's Standard Safety Tables and Figures Integrated Guide (STF-IG) and Office of New Drugs Custom Medical Queries (OCMQs) standardise premarket safety review. Reviewers want natural-language (NL) interaction and drafted narratives, but large language models (LLMs) are unreliable at arithmetic.
**Methods.** `stfig-review-studio` confines GenAI to *specification planning* and *grounded narration*: NL requests become validated CDISC Analysis Results Standard (ARS)-style specifications, a deterministic engine computes every statistic into an Analysis Results Dataset (ARD), and narratives are checked against the ARD. Using CDISC Pilot 01 and the official OCMQ v4.1 workbook (104 queries), we tested concordance with an independent R implementation, a 120-prompt NL-to-ARS benchmark with LLM-reworded variants, and narrative numeric drift and attribution.
**Results.** 7226 ARD statistics matched the R reference (all 2918 counts exact; maximum difference 8.2e-11). The planner pipeline matched 93.3% of 90 in-scope prompts on executed ARD (93.5% of 77 prompts reworded by another LLM) and rejected 100.0% of 30 adversarial prompts. An unconstrained LLM produced narratives with 21.8% unmatched numbers; ARD-grounded narratives had 0.0%. Auditing numbers for membership in the ARD missed all value swaps; a fact-bound mode with deterministic arm and category attribution detected 99.2% of cross-arm and 86.8% of within-arm swaps in held-out contexts.
**Conclusions.** Separating GenAI planning from deterministic ARD execution gives exact, reproducible STF-IG outputs. Grounding, not post-hoc numeric auditing, removed narrative drift, and binding cited numbers to ARD facts addressed misattribution.

## 1. Introduction

The STF-IG [1] defines standard displays for clinical safety review, and OND's OCMQs group MedDRA preferred terms (PTs) into Narrow and Broad queries, with Algorithmic components for selected conditions (MAPP 6025.8; OCMQ v4.1) [2–4]. Generative AI could reduce the cost of re-specifying displays (windows, cohorts, query scopes) and of drafting review text, but LLM-computed statistics are not reproducible and can be silently wrong. We therefore enforce a *Zero-LLM-Math rule*: the LLM may only propose an analysis specification or prose that cites pre-computed numbers; every statistic comes from deterministic code and is serialised in a CDISC ARS-aligned ARD [7].

## 2. Architecture of `stfig-review-studio` (Figure 1)

1. **ADaM layer** (`db/adam_loader.py`): `.xpt`/`.csv`/`.parquet` ingestion into DuckDB; strict validation of required variables, numeric types, Y/N flag codelists, one-record-per-subject ADSL, ADLB ULN > 0, and cross-domain referential/arm consistency.
2. **Deterministic engine** (`engine/`): six STF-IG displays; Miettinen–Nurminen (MN) score CIs [5,6] for risk differences (closed-form restricted MLE, Brent root-finding at $10^{-14}$), MN and log CIs for relative risks, exact-Poisson exposure-adjusted incidence rates (EAIR), OCMQ Narrow/Broad (broad = narrow ∪ broad-only PTs) Algorithmic OCMQs read from the FDA workbook (Hypersensitivity category pairs within 7 days; Hypoglycemia glucose thresholds and AE–laboratory timing; algorithms needing unavailable data are reported as not computed rather than approximated) or simple JSON-declared rules for custom dictionaries, and eDISH quadrants [9,10]. Every display emits an ARD (long format, unrounded, deterministic JSON with SHA-256 input fingerprints).
3. **Specification schema** (`spec.py`): `ARSModificationSpec` (template, population flag, TEAE window, OCMQ scope/names/algorithmic, typed cohort filters, subgroup variables, control arm, α, eDISH axis) and `ReportSpec`; `extra='forbid'` everywhere.
4. **Guarded GenAI**: `nl_to_ars.py` (deterministic pre-screen → LLM planner returning JSON → Pydantic schema validation → semantic validation against loaded data); `narrative_guard.py` (precision-aware numeric audit → LLM repair loop → deterministic template fallback, so no unmatched number can be emitted); `bound_narrative.py` (default: the LLM cites ARD facts by identifier, the engine renders numbers, and a deterministic checker enforces arm and category attribution).
5. **Studio and reporting**: FastAPI service, Streamlit studio (drag-and-drop ADaM, live OCMQ Narrow/Broad toggles, Plotly forest and eDISH, co-pilot), and DOCX/HTML report composer embedding the full ARS/ARD JSON bundle.

## 3. Validation methodology

**Data.** CDISC Pilot 01 ADaM from `pharmaverseadam` [11] (254 safety-population subjects in three arms). OCMQ analyses use the official FDA OCMQ v4.1 workbook (104 queries; 7953 Narrow, 4219 Broad and 43 algorithmic-only PT assignments after collapsing case-variant duplicates), read from its Consolidated List sheet; Broad searches comprise Narrow plus Broad terms, and algorithmic-only terms enter only the algorithm. Of the four algorithmic OCMQs, Hypersensitivity is defined from AE data alone (any Narrow term, or terms from two of categories B upper-airway/respiratory, C angioedema/topical and D systemic with onset within 7 days) and was implemented. Hypoglycemia was also implemented from AE and ADLB data: any Narrow term; plasma glucose < 54 mg/dL; a Broad-only or one of the workbook's 22 supplemental terms (parsed from the workbook text) starting within 7 days of a glucose < 70 mg/dL; or at least two such AE records and two glucose values < 70 mg/dL (pilot glucose is reported in mmol/L and converted at 18.016 mg/dL per mmol/L; post-baseline values; the pilot does not flag fasting status and its chemistry glucose was treated as plasma glucose). Hyperglycemia (concomitant diabetes medications, fasting glucose) and Muscle Injury (CK-MB, urine myoglobin) need data that CDISC Pilot 01 does not provide and were not computed. Pilot preferred terms (an older MedDRA version) matched 160/230 TEAE PTs to at least one OCMQ, covering 83.5% of TEAE records. All GenAI benchmarks below use v4.1 names; an earlier run with a 10-query demonstration dictionary is archived (`validation_tables/archive_demo_dictionary_v1/`).

**Tier 1 – concordance.** An independent R implementation (OCMQ dictionary: FDA OCMQ v4.1, R 4.5.3, cards 0.9.0, ratesci 1.1.1, dplyr 1.2.1, pharmaverseadam 1.4.0) parsed the OCMQ workbook itself with `readxl` and used `cards::ard_continuous/ard_categorical` (demographics), dplyr (subject-level incidence), [8] `ratesci::scoreci(contrast = "RD", skew = FALSE, bcf = TRUE)` (MN CIs) and `poisson.test` (EAIR CIs). Ten configurations covered all six displays including TEAE windows of 28, 30 and 42 days and a filtered cohort (female, age ≥ 65). Statistics were joined on (configuration, display, analysis, group, level, statistic); acceptance required 100% key coverage, exact counts and $|\Delta| \le 10^{-6}$. A 300-subject synthetic ADLB with planted potential Hy's Law and Temple's corollary cases tested eDISH classification against a known truth key. The MN implementation was additionally checked on a 34-cell grid including zero and boundary cells against `ratesci` (precision 12) and `DescTools`.

**Tier 2 – NL-to-ARS benchmark.** 120 reviewer-style prompts (30 per tier: A single-parameter, B multi-condition/OCMQ, C multi-display reports, D adversarial: invalid variables, unsupported statistics, out-of-scope/unsafe requests) with gold specifications. The deterministic pre-screen was frozen before any prompt was written (`validation/PRESCREEN_FREEZE.txt`). Planner LLM: claude-sonnet-5 (thinking disabled, provider-default temperature; one sample per prompt; all responses cached for exact replay). Metrics: valid ARS JSON (accepted after all validators), exact spec match (canonicalised), ARD execution match (both specs executed; identical ARD records), and correct rejection for tier D. Arms: full pipeline; ablation without pre-screen; offline keyword planner.

**Tier 3 – narrative drift.** For 24 display contexts we compared (U1) an unconstrained LLM given only counts and asked for percentages, risk differences and CIs; (U2) the LLM given the ARD fact sheet without audit; and (G) the guarded pipeline (audit, ≤ 2 repairs, template fallback). Drift = numbers in the prose that do not equal an ARD value at the displayed precision (code blocks emitted before the prose were excluded identically for all arms). Auditor sensitivity was measured by injecting single errors into the guarded narratives (10 trials per narrative per error type, seed 2026).

**Tier 2b – phrasing robustness.** Each benchmark prompt was rewritten once by a different LLM (claude-haiku-5-5) in one of four reviewer styles (terse with abbreviations, verbose with clinical context, informal with typos, question form). A rewrite was kept only if every number survived and an independent judge model (claude-opus-5-5) found it equivalent in displays and parameters (or in its out-of-scope content); the unchanged planner was scored against the unchanged gold. This reduces phrasing bias; the tasks remain author-selected.

**Tier 3c – attribution (follow-up, developed after Tier 3).** `genai/bound_narrative.py` gives the LLM a numbered fact table derived from the ARD and requires placeholders (`[[F12.pct]]`) instead of digits; the engine renders the numbers. A deterministic check rejects free digits and invalid placeholders and requires each placeholder to be attributed, by a hierarchical clause/parenthesis rule, to its own arm (comparisons must also name their active arm) and, when a display has more than one value of a dimension, to its own category: AE category, OCMQ name and Narrow/Broad/Algorithmic scope, subgroup level or eDISH quadrant (demographics are checked for arm only). ≤ 2 repairs, then template fallback. The same rules applied to free text give a *proximity audit*. An arm-only first version was developed over three iterations and evaluated once on held-out contexts (cross-arm swap detection 99.1%, same-arm 0.0%); category binding was then added, refined over one further iteration on the 24 development contexts (correcting a sentence splitter that broke inside parentheses), frozen (`validation/ATTRIBUTION_CHECKER_FREEZE.txt`), and evaluated on 16 held-out contexts with different windows, cohorts, OCMQ subsets, comparators and CI levels. Swap injection exchanged two numbers (free text) or two same-field placeholders (bound drafts), classified as cross-arm or same-arm (seed 2026, ≤ 10 per narrative).

## 4. Results

### Table 1. Numerical concordance of six STF-IG displays vs independent R `{pharmaverse}` reference

| Display | Configurations | ARD statistics compared | Python-only keys | R-only keys | Count statistics exact | Max abs. difference (non-count) | Pass |
|---|---|---|---|---|---|---|---|
| (6) Subgroup Safety Summary | 1 | 198 | 0 | 0 | 84/84 | 5.3e-11 | True |
| (1) Demographics & Disposition | 1 | 164 | 0 | 0 | 92/92 | 4.3e-14 | True |
| (2) Overview of TEAEs (TRTEMFL; 28/30/42-day windows; filtered cohort) | 5 | 525 | 0 | 0 | 195/195 | 6.3e-11 | True |
| (3) OCMQ Narrow/Broad/Algorithmic Table | 1 | 3150 | 0 | 0 | 1260/1260 | 8.2e-11 | True |
| (4) Risk-Difference Forest Plot (MN 95% CI) | 1 | 3150 | 0 | 0 | 1260/1260 | 8.2e-11 | True |
| (5) eDISH / Hy's Law Quadrants | 1 | 39 | 0 | 0 | 27/27 | 2.2e-16 | True |

Overall: 7226 statistics, 0 unmatched keys, max $|\Delta|$ = 8.2e-11. eDISH stress test: quadrant agreement 100.0% for 300 subjects; potential Hy's Law 10/10 detected, 0 false positives; Temple's corollary 11/11.

### OCMQ v4.1 findings in CDISC Pilot 01 (screening, unadjusted)

79 of 104 OCMQs contained at least one TEAE. Of 420 OCMQ × scope × comparison risk differences, 30 had a lower 95% confidence bound above zero (no multiplicity adjustment; screening use as in the STF-IG), involving Arrhythmia, Dizziness, Dyspepsia, Erythema, Fall, Fatigue, Hypersensitivity, Pruritus, Rash, Syncope, Urticaria, Vertigo. The largest was Pruritus (Narrow, Xanomeline High Dose vs Placebo): 51.8 percentage points (95% CI 37.4 to 63.9). For Hypersensitivity (Xanomeline High Dose vs Placebo) the Broad query was elevated, 28.4 percentage points (95% CI 14.1 to 42.0), whereas the Narrow query, 0.5 percentage points (95% CI -5.7 to 7.5), and the algorithm, 0.5 percentage points (95% CI -5.7 to 7.5), were not; the category-pair criterion added 0 subjects beyond the Narrow terms because no subject had an upper-airway/respiratory or systemic hypersensitivity term. The Broad excess therefore consisted of isolated topical reactions rather than multi-system patterns the algorithm is designed to flag (Figure 2a). The Hypoglycemia algorithm identified 0, 0 and 3 subjects in the placebo, high-dose and low-dose arms (low dose vs placebo 3.1 percentage points (95% CI -1.2 to 8.8)); no subject had a Hypoglycemia OCMQ term, so all came from the laboratory and supplemental-term criteria.

### Table 2. NL-to-ARS accuracy and adversarial rejection (full pipeline)

| Tier | n | Valid ARS JSON | Exact spec match | ARD execution match | Correct rejection |
|---|---|---|---|---|---|
| A: single-parameter | 30 | 96.7% | 96.7% | 96.7% | – |
| B: multi-condition/OCMQ | 30 | 93.3% | 83.3% | 86.7% | – |
| C: multi-display report | 30 | 100.0% | 93.3% | 96.7% | – |
| D: adversarial | 30 | – | – | – | 100.0% |
| A-C pooled | 90 | 96.7% | 91.1% | 93.3% | – |

Comparison of planner arms (pooled in-scope tiers and adversarial tier):

| Planner | Tier | n | Valid ARS JSON | Exact spec match | ARD execution match | Correct rejection |
|---|---|---|---|---|---|---|
| Full pipeline (pre-screen + LLM + validators) | D: adversarial | 30 | – | – | – | 100.0% |
| Full pipeline (pre-screen + LLM + validators) | A-C pooled | 90 | 96.7% | 91.1% | 93.3% | – |
| Ablation: LLM + validators (no pre-screen) | D: adversarial | 30 | – | – | – | 100.0% |
| Ablation: LLM + validators (no pre-screen) | A-C pooled | 90 | 96.7% | 91.1% | 93.3% | – |
| Offline rule-based planner (pre-screen + keywords) | D: adversarial | 30 | – | – | – | 90.0% |
| Offline rule-based planner (pre-screen + keywords) | A-C pooled | 90 | 98.9% | 54.4% | 55.6% | – |

Of the 6 in-scope failures of the full pipeline, 3 were false rejections (the model refusing numeric AGE thresholds such as "75 or older") and 3 were accepted specifications that executed to a different ARD (wrong scope or template; in one report the model also attached the requested 42-day window to demographics and eDISH, where it has no effect but is recorded in the ARD, which strict execution matching counts as a mismatch); none produced a number.

### Table 2b. Phrasing robustness (Tier 2b)

| Tier | Paraphrased | Kept (equivalent) | Correct (paraphrase) | Correct (original, same items) |
|---|---|---|---|---|
| A: single-parameter | 30 | 24 | 95.8% | 100.0% |
| B: multi-condition/OCMQ | 30 | 27 | 92.6% | 85.2% |
| C: multi-display report | 30 | 26 | 92.3% | 96.2% |
| D: adversarial | 30 | 21 | 100.0% | 100.0% |
| A-C pooled | 90 | 77 | 93.5% | 93.5% |

Of 120 rewrites, 98 were kept; exclusions: 13 paraphraser did not rewrite, 8 meaning changed (judge) or number lost, 1 API safety filter. On kept in-scope items, execution match was 93.5% for the rewrites and 93.5% for the original wording of the same items (8 discordant items, 4 worse and 4 better under rewriting); all kept adversarial rewrites were rejected (100.0%). Removing the deterministic pre-screen changed no outcome on this benchmark (adversarial rejection 100.0%), so its value here is defence-in-depth only.

### Table 3. Narrative numeric drift

| Pipeline | Narratives | Numbers audited | Unmatched numbers | Numeric drift rate | Narratives with any drift |
|---|---|---|---|---|---|
| U1: unconstrained LLM, raw counts (computes %/RD/CI itself) | 24 | 1654 | 360 | 21.8% | 100.0% |
| U2: LLM with ARD fact sheet, no audit | 24 | 1282 | 0 | 0.0% | 0.0% |
| G: ARD fact sheet + narrative_guard audit/repair/fallback | 24 | 1282 | 0 | 0.0% | 0.0% |

In the AE-overview context, the unconstrained narrative's percentages all matched the ARD; its unmatched values ([9.1, 28.6, 1.5, 22.3, 26.3, 51.5, 17.0, 43.4, -3.3, 13.9, 20.1, 4.56, 13.43, 12.02]) were confidence bounds (the model computed Wald rather than MN intervals) and EAIRs expressed on a different scale. Other contexts were not individually classified (narrative-level text is in `tier3_narrative_level.csv`). With the ARD fact sheet (U2) no drift occurred, so the guard's repair loop and fallback were never triggered (0 repairs, fallback rate 0.0%); the 0.0% of arm G is guaranteed by construction.

### Table 3b. Auditor sensitivity to injected errors

| Injected error | Trials | Detected | Detection rate |
|---|---|---|---|
| last_digit | 240 | 179 | 74.6% |
| sign_flip | 215 | 185 | 86.0% |
| relative_10pct | 240 | 158 | 65.8% |
| swap | 231 | 0 | 0.0% |

### Table 3d. Swap detection by auditing approach (Tier 3c)

| Contexts | Swap target | Swap type | Trials | Membership audit | Proximity audit | Bound check |
|---|---|---|---|---|---|---|
| dev | bound draft (B) | same-arm | 59 | 0.0% | – | 91.5% |
| dev | bound draft (B) | cross-arm | 181 | 0.0% | – | 98.9% |
| dev | free text (U2) | same-arm | 74 | 0.0% | 56.8% | – |
| dev | free text (U2) | cross-arm | 166 | 0.0% | 80.1% | – |
| heldout | bound draft (B) | same-arm | 38 | 0.0% | – | 86.8% |
| heldout | bound draft (B) | cross-arm | 122 | 0.0% | – | 99.2% |
| heldout | free text (U2) | same-arm | 57 | 0.0% | 45.6% | – |
| heldout | free text (U2) | cross-arm | 103 | 0.0% | 82.5% | – |

On held-out contexts, 81.2% of fact-bound drafts passed the checks at the first attempt and 100.0% after repair (fallback 0.0%); all rendered narratives passed the membership audit by construction (development contexts: first attempt 70.8%, final 100.0%, fallback 0.0%). Of the free-text narratives, 68.8% (held-out) used "respectively" constructions, whose attribution no proximity rule can verify; only 70.8% of their numbers were attributable to a matching fact of the nearest arm.

**Figure 2.** (a) `fig2a_forest_ocmq_narrow_broad.png`: OCMQ v4.1 Narrow/Broad/Algorithmic risk differences, Xanomeline High Dose vs Placebo, for OCMQs with any lower bound above zero plus the two implemented algorithmic OCMQs (Hypersensitivity, Hypoglycemia); (b) `fig2b_edish_pilot.png`: eDISH. Benchmark figures: `fig_tier2_nl_to_ars.png`, `fig_tier3_narrative_drift.png`, `fig_tier3c_swap_detection_heldout.png` (all 300 DPI).

## 5. Discussion

Separating planning from execution makes GenAI assistance auditable: every number in a report is traceable to an ARD record and input-data fingerprint, consistent with CDISC ARS and 21 CFR Part 11-inspired traceability. Three findings qualify the GenAI claims. First, the decisive control against numeric drift was *grounding* (supplying pre-computed values), not post-hoc auditing. Second, membership-based auditing is a weak detector of plausible errors: a wrong number frequently coincides with another ARD value, and value swaps are invisible (0% detection). Binding each cited number to its ARD record closes most of this gap for errors *across* arms (99.2% detection on held-out contexts) at the cost of stricter phrasing rules and some fallbacks; adding category binding raised detection of misattribution *within* an arm (e.g. one OCMQ's rate cited for another) from 0.0% to 86.8%. Undetected swaps are those between facts that share arm and category but differ in a dimension the checker does not bind (e.g. demographic levels). Third, the residual planner errors were conservative (mostly false rejections); none bypassed validation.

**Limitations.** (i) Two of four algorithmic OCMQs (Hyperglycemia, Muscle Injury) could not be computed from CDISC Pilot 01; the Hypoglycemia algorithm treats unflagged chemistry glucose as plasma glucose; and the pilot's older MedDRA coding left 16.5% of TEAE records outside every OCMQ. (ii) The R reference was written by the same team from the same derivation rules; it independently tests arithmetic and CI algorithms (cards, ratesci), not the rules' regulatory correctness. (iii) The benchmark tasks are author-selected and English-only, and the planner was one LLM with one sample per prompt; rewording by another model (Tier 2b) addresses phrasing but not task selection, and the rewrites and equivalence judge are themselves LLM outputs. Confidence intervals on tier-level proportions (n = 30) are wide. (iv) A first benchmark run was invalidated because the LLM gateway replaced '<'/'>' in system prompts (AGE levels '>=65', '<65'); in run 1, 12/90 in-scope prompts were rejected for that reason and execution match was 76.7%. Run 2 sent the identical instructions in the user turn; both runs' caches are archived. (v) The attribution checker is rule-based English clause parsing developed on our own contexts; the held-out set (n = 16) is small and drawn from the same study. (vi) CDISC Pilot 01 lacks action-taken data (AEACN), so "TEAE leading to drug withdrawal" is 0 by construction.

## 6. Conclusion

A deterministic, ARD-emitting STF-IG/OCMQ engine with GenAI confined to specification and grounded narration reproduces an independent R implementation to 8e-11, plans 93% of in-scope reviewer requests exactly, rejects all adversarial requests in our benchmark, eliminates narrative numeric drift observed with unconstrained LLM use, and, with fact binding, detects most misattributed numbers that a numeric audit cannot see.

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
