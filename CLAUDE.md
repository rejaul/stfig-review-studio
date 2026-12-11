# Project: stfig-review-studio (CDER/NCTR Standard Safety Tables & Figures App + GenAI)

## Mission
Build a database-backed full-stack web application and validation study enabling CDER drug reviewers to apply CDISC ADaM datasets (`ADSL`, `ADAE`, `ADLB`, `ADVS`) to FDA Standard Safety Tables and Figures Integrated Guide (STF-IG) templates using **FDA Office of New Drugs Custom Medical Queries (OCMQs v4.1, MAPP 6025.8 — renamed from FMQs in Jan 2025)**, manipulate cohorts/windows interactively, and export custom safety review reports powered by guardrailed GenAI.

## Architecture & Scientific Gates
1. **Zero-LLM-Math Rule**: ALL statistics (counts, percentages, risk differences, relative risks, Miettinen-Nurminen 95% CIs, exposure-adjusted incidence rates, Hy's Law quadrants) MUST execute deterministically inside `src/stfig_studio/engine/` and emit a machine-readable **CDISC Analysis Results Dataset (ARD)** JSON (`cdisc-org/analysis-results-standard` aligned).
2. **FDA STF-IG + OCMQ v4.1 Coverage**: Implement 6 core regulatory displays:
   - (1) Demographics & Disposition (`ADSL`)
   - (2) Overview of Treatment-Emergent Adverse Events (`ADAE`) with configurable cutoff window (e.g., 28d vs. 42d)
   - (3) **OCMQ v4.1 Narrow & Broad Grouped AE Table** (supporting Narrow, Broad, and Algorithmic OCMQ flags per MAPP 6025.8)
   - (4) Interactive Risk-Difference Forest Plot with Miettinen-Nurminen 95% CIs
   - (5) **eDISH / Hy's Law DILI Quadrant Plot** (`ADLB` peak ALT/AST vs. Total Bilirubin $\times$ ULN)
   - (6) Subgroup-Faceted Safety Summary (Age $\ge 65$, Sex, Race)
3. **Guardrailed GenAI (`nl_to_ars.py` + `narrative_guard.py`)**:
   - Natural-language reviewer requests translate ONLY into Pydantic-validated ARS Modification JSON (rejecting invalid ADaM variables or unsupported statistical requests).
   - Generated narrative summaries undergo regex numeric extraction and programmatic assertion against the computed ARD JSON; **any numeric mismatch is blocked (0.0% numeric drift gate)**.
4. **3-Tier Validation Suite (`validation/`)**:
   - Tier 1: Concordance verification vs. reference CDISC Pilot 01 / R `{pharmaverse}` (`{cards}`/`{tern}`) outputs (tolerance $\le 10^{-6}$).
   - Tier 2: 120-prompt NL-to-ARS accuracy + adversarial rejection benchmark (30 single-filter, 30 multi-condition/OCMQ, 30 custom report, 30 out-of-scope adversarial; rejection target $\ge 95\%$).
   - Tier 3: Zero-Numeric-Drift Narrative Audit comparing unconstrained LLM vs. `narrative_guard.py`.
5. **Custom Report Composer**: Export `.docx` and `.html` safety review reports bundling selected tables, high-res figures, verified narratives, and an appendix containing the reproducible ARS/ARD JSON.
6. **Automated Test Gate**: `pytest -q` must pass 100%, including negative tests confirming invalid ADaM schemas and numeric drift in LLM narratives are caught deterministically.
