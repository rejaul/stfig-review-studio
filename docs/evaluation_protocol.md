# Gold-Standard Evaluation Protocol — `stfig-review-studio`

Aligned with FDA **MAPP 6025.8** (effective June 13, 2025; *Good Review Practices: OND Custom Medical Queries*), **OCMQ v4.1** (104 queries across Narrow, Broad, and Algorithmic categories; Proestel et al., *Drug Saf.* 2025;48(12):1331-1337), and **CDISC Analysis Results Standard (ARS/ARD)** (`cdisc-org/analysis-results-standard`).

## Tier 1 — Deterministic Statistical & CDISC Concordance (`validation/verify_concordance.py`)
- Verify 6 core FDA STF-IG outputs on CDISC Pilot 01 (`pharmaverseadam`) against independent R `{pharmaverse}` (`{cards}`, `{cardx}`, `{tern}`) reference runs:
  1. Demographics & Disposition (`ADSL`)
  2. Overview of Treatment-Emergent AEs (`ADAE`, configurable 30d vs. 42d TEAE cutoffs)
  3. OCMQ v4.1 Narrow & Broad Grouped AE Table
  4. Risk-Difference Forest Plot with Miettinen-Nurminen 95% CIs
  5. eDISH / Hy's Law Hepatotoxicity Quadrant Plot (`ADLB` ALT/AST vs. Total Bilirubin $\times$ ULN)
  6. Subgroup-Faceted Safety Table (Age $\ge 65$, Sex, Race)
- **Acceptance Gate**: 100% exact count concordance and floating-point agreement within $\le 10^{-6}$, serialized as CDISC ARD JSON.

## Tier 2 — GenAI NL-to-ARS Planning Benchmark (`validation/eval_nl_prompts.py`)
- Curate $N = 120$ realistic CDER reviewer prompts across 4 tiers:
  - Tier A ($n=30$): Single-parameter filter/window change.
  - Tier B ($n=30$): Multi-condition subgroup + OCMQ Narrow/Broad toggle.
  - Tier C ($n=30$): Multi-display custom report assembly.
  - Tier D ($n=30$): Out-of-scope / invalid-variable adversarial prompts.
- **Metrics**: Valid ARS JSON Schema Rate, Exact ARD Execution Match, Adversarial Rejection Rate (gate $\ge 0.95$).

## Tier 3 — Zero-Numeric-Drift Narrative Audit
- Compare unconstrained LLM safety commentary vs. `narrative_guard.py` (ARD-bound programmatic numeric verification + repair).
- **Acceptance Gate**: **0.0%** numeric drift rate on counts, percentages, risk differences, and 95% CIs.
