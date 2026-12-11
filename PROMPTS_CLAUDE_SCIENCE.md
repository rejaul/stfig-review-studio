# Claude Science Sequential Execution Prompts — Project 3 (`stfig-review-studio`)

Run these 3 prompts sequentially inside Claude Science after uploading/unzipping this workspace.

---
## Prompt 1 — ADaM Validator, OCMQ v4.1 Mapper & Deterministic STF-IG Engine
> Read `CLAUDE.md` and `docs/evaluation_protocol.md`. Complete `scripts/fetch_project3_data.py` (supporting `--offline-demo` using the bundled sample ADaM/OCMQ files + synthetic eDISH Hy's Law generator). Implement `src/stfig_studio/db/adam_loader.py` (supporting `.xpt`, `.csv`, `.parquet` with strict CDISC ADaM schema validation), `src/stfig_studio/engine/stats_core.py` (risk diff, RR, Miettinen-Nurminen 95% CIs, EAIR), `src/stfig_studio/engine/ocmq_mapper.py`, `src/stfig_studio/engine/tables_stfig.py`, and `src/stfig_studio/engine/figures_stfig.py` emitting CDISC ARD JSON. Verify `pytest -q` passes 100%.

---
## Prompt 2 — Guardrailed GenAI (`nl_to_ars` + `narrative_guard`) & 3-Tier Validation
> Implement:
> 1. `src/stfig_studio/genai/nl_to_ars.py` (Pydantic-validated ARS specification planner with explicit out-of-scope/invalid-variable rejection).
> 2. `src/stfig_studio/genai/narrative_guard.py` (ARD-bound numeric extractor + zero-drift verifier + automated repair loop).
> 3. `validation/verify_concordance.py` and `validation/eval_nl_prompts.py` (full 120-prompt benchmark across 4 difficulty tiers), exporting publication tables and 300-DPI figures to `manuscript/validation_tables/`.
> Ensure `tests/test_narrative_guard.py` and `tests/test_stfig_math.py` pass 100%.

---
## Prompt 3 — Reviewer Studio Web App, DOCX Report Composer & Manuscript Draft
> Implement `src/stfig_studio/reporting/report_builder.py` (DOCX + HTML export with embedded ARS/ARD JSON appendix), `src/stfig_studio/api/main.py` (FastAPI), and `src/stfig_studio/ui/studio_app.py` (interactive drag-and-drop ADaM validator, live OCMQ Narrow/Broad toggles, Forest + eDISH Plotly charts, GenAI co-pilot panel, and one-click report composer). Then draft `manuscript/paper3_draft.md` from `manuscript/paper3_outline.md` pulling all validation metrics programmatically from `manuscript/validation_tables/`. Re-run `pytest -q`.
