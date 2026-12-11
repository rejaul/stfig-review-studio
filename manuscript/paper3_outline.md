# Manuscript Outline — Paper 3
**Target Venue**: *Therapeutic Innovation & Regulatory Science* (TIRS) or *JAMIA*
**Working Title**: *Executable Regulatory Safety Reporting: Combining CDISC ADaM, FDA OCMQ v4.1, and Guardrailed Generative AI for Standard Safety Tables and Figures*

## Sections
1. **Introduction**: FDA Standard Safety Tables and Figures Integrated Guide (STF-IG) and the 2025–2026 transition from FMQs to Office of New Drugs Custom Medical Queries (OCMQs v4.1, MAPP 6025.8); risks of direct LLM arithmetic; decoupling GenAI specification planning from deterministic CDISC ARS/ARD execution.
2. **Architecture of `stfig-review-studio`**: ADaM database & schema validator; deterministic STF-IG + OCMQ v4.1 calculation engine emitting CDISC ARD JSON; guardrailed GenAI (`nl_to_ars.py` + `narrative_guard.py`); interactive studio & DOCX/HTML report composer.
3. **Validation Methodology**: 3-tier verification protocol (CDISC Pilot 01 / `{pharmaverse}` concordance, 120-prompt NL-to-ARS benchmark, synthetic eDISH Hy's Law stress testing).
4. **Results**:
   - *Table 1*: Exact Numerical Concordance Across 6 STF-IG Displays vs. Reference `{pharmaverse}` Runs (max $|\Delta| \le 10^{-6}$).
   - *Table 2*: NL-to-ARS Execution Accuracy and Adversarial Rejection Across Prompt Complexity Tiers.
   - *Table 3*: Safety Narrative Numeric Drift — Unconstrained LLM vs. ARD-Guarded Pipeline (0.0% drift).
   - *Figure 1*: System Architecture (ADaM + OCMQ v4.1 + ARS Spec + Deterministic Engine + Narrative Guard).
   - *Figure 2*: Interactive OCMQ v4.1 Narrow vs. Broad Risk-Difference Forest Plot & eDISH Hy's Law Quadrant Display.
5. **Discussion**: Alignment with CDER/NCTR modernization, CDISC ARS, and 21 CFR Part 11-inspired traceability; extensions to oncology (`admiralonco`) and long-half-life biologics.
