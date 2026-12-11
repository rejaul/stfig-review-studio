# CHANGES (Figures track)

All paths are relative to the project root `stfig-review-studio/`.

## Added
- `manuscript/regenerate_tirs_figures.py`: regenerates the six TIRS figures from saved results only (no LLM calls, no benchmark re-runs). It writes a 600-DPI PNG and a vector PDF (TrueType/Type 42 fonts embedded) per figure into `manuscript/figures_tirs/`. Style: Arial 6–9 pt, 7.2 in (double column) or 3.5 in (single column) wide, Okabe-Ito colour-blind-safe palette, bold panel letters, no in-plot titles that repeat the captions. Every proportion bar carries a 95% Wilson CI and a percentage label, with k/n recomputed from the prompt-level and trial-level files (`tier2_prompt_level.csv`, `tier2b_paraphrase_prompt_level.csv`, `tier3c_swap_trials_{dev,heldout}.csv`) or from count columns (`table3_narrative_drift.csv`, `table3b_injection_sensitivity.csv`). Figure 2b reuses `stfig_studio.engine.tables_stfig.edish_subject_peaks` on `data/cdisc_pilot` (spec `STFIG_EDISH`, control Placebo, x = ALT_OR_AST), which is the same computation behind the engine's eDISH display and `fig2b_edish_pilot.png`. Run with `python manuscript/regenerate_tirs_figures.py`; needs `src/` on the path (the script adds it).
- `manuscript/figures_tirs/fig1_architecture_v2.{png,pdf}`: architecture diagram redrawn with a colour-key legend in place of the italic footnote.
- `manuscript/figures_tirs/fig2a_forest_ocmq_v2.{png,pdf}`: forest plot for High Dose vs Placebo (12 OCMQs with any lower bound > 0, Hypersensitivity among them, plus Hypoglycemia: 13 OCMQs, 28 rows), MN 95% CI in percentage points, with n/N and RD columns.
- `manuscript/figures_tirs/fig2b_edish_v2.{png,pdf}`: pilot eDISH plot with quadrant counts.
- `manuscript/figures_tirs/fig3_tier2_planner_and_paraphrase_v2.{png,pdf}`: (a) tiers A–D × 3 planners; (b) paraphrase vs original.
- `manuscript/figures_tirs/fig4_tier3_drift_and_sensitivity_v2.{png,pdf}`: (a) drift U1/U2/G; (b) injected-error detection.
- `manuscript/figures_tirs/fig5_tier3c_swap_detection_v2.{png,pdf}`: (a) held-out; (b) development (lighter shading).
- `manuscript/figures_tirs/bar_source_data.csv`: k, n, %, Wilson lower/upper bound for all 43 bars.
- `manuscript/figures_tirs/fig2b_edish_points.csv`: per-subject eDISH peaks and quadrant behind Figure 2b.
- `manuscript/figures_tirs/CAPTIONS.md`: draft captions that match the figures (n, Wilson CIs).

## Stale-file audit (no files moved)
- `manuscript/validation_tables/archive_demo_dictionary_v1/` holds 21 files. 19 of them share a name with a file in `manuscript/validation_tables/`. All 19 outside copies differ by SHA-256 from their archive copies.
- No file anywhere in the project outside the archive is byte-identical to any of the 21 archived files.
- Other same-named files outside the archive (`manuscript/submission/fig_tier2_nl_to_ars.png`, `fig_tier3_narrative_drift.png`, `fig_tier3c_swap_detection_heldout.png`, `README.txt`, and the four files in `validation/llm_cache/invalidated_run1_angle_bracket_transport/`) also differ from the archive copies. The invalidated_run1 folder is a separately documented, deliberately kept invalidated run (it is read by build_draft.py), not a demo-v1 duplicate.
- `manuscript/validation_tables/fig_tier3c_swap_detection_dev.png` is current. It shows 80%/57% (proximity, cross-/same-arm) and 99%/92% (bound check), matching `tier3c_summary_dev.json` (0.801/0.568/0.989/0.915). The archived demo-v1 version shows 73%/0%/99%/0%, matching the archived JSON.
- So no file was a genuine stale demo-v1 duplicate, and nothing was moved.
