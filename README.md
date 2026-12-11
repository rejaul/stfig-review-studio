# `stfig-review-studio`

Database-backed application and validation framework for FDA Standard Safety Tables and Figures Integrated Guide (STF-IG) clinical safety review, combining CDISC ADaM, FDA OND Custom Medical Queries (OCMQ v4.1, MAPP 6025.8), CDISC ARS/ARD, and guardrailed GenAI that is never allowed to compute a number.

## Status
| Gate | Result | Source |
|---|---|---|
| `pytest -q` | 134 passed | `tests/` |
| Tier 1: concordance vs independent R {pharmaverse} (cards, ratesci; OCMQ v4.1 parsed independently with readxl; Hypersensitivity and Hypoglycemia algorithms re-implemented in R) | 7226 statistics, 0 unmatched, max abs delta 8.2e-11 (gate 1e-6) | `manuscript/validation_tables/table1_concordance.csv` |
| eDISH synthetic stress | 10/10 planted Hy's Law cases, 0 false positives | `edish_stress_test.csv` |
| Tier 2: 120-prompt NL-to-ARS (OCMQ v4.1 names) | ARD execution match 93.3% (tiers A-C), adversarial rejection 100.0% (gate 95%) | `table2_nl_to_ars.csv` |
| Tier 2b: prompts reworded by a second LLM, equivalence judged by a third | 98/120 kept; execution match 93.5% reworded vs 93.5% original (same items); adversarial rejection 100.0% | `table2b_paraphrase_robustness.csv` |
| Tier 3: narrative numeric drift | unconstrained LLM 21.8%; ARD-grounded 0.0%; guarded 0.0% | `table3_narrative_drift.csv` |
| Tier 3c: attribution (16 held-out contexts, checker frozen first) | swaps detected by the fact-bound check: cross-arm 99.2%, within-arm 86.8%; proximity audit of free text 82.5% / 45.6%; membership audit 0.0% | `table3c_swap_detection_heldout.csv` |

## Read before using
* **OCMQ content: the official FDA OCMQ v4.1 workbook**, saved as `data/ocmq_dictionary/fda_ocmq_v4_1.xlsx` (104 queries, read from its *Consolidated List* sheet; algorithm text from *OCMQ Comments* and the *Hypersensitivity* sheet). The API, the studio and the R reference load it automatically (parsed once and cached). Algorithmic OCMQs: **Hypersensitivity** (narrow term, or two of categories B/C/D within 7 days) and **Hypoglycemia** (narrow term; glucose < 54 mg/dL; broad-only or one of 22 supplemental terms within 7 days of glucose < 70 mg/dL; or two such AEs and two glucose < 70 mg/dL) are implemented. Hyperglycemia and Muscle Injury need data CDISC Pilot 01 lacks (diabetes medications, fasting status, CK-MB, urine myoglobin) and are reported as *not computed*. Glucose in mmol/L is converted at 18.016 mg/dL per mmol/L; unflagged chemistry glucose is treated as plasma glucose. On CDISC Pilot 01 the workbook covers 83.5% of TEAE records (the pilot uses an older MedDRA version).
* The workbook lists MedDRA terms, which are under MSSO licensing, so it is git-ignored and not included in the project zip; keep your downloaded copy. Without it, everything falls back to the demonstration dictionary `demo_ocmq_pilot.json`. All GenAI benchmarks now use v4.1 names; the earlier demo-dictionary run is archived in `manuscript/validation_tables/archive_demo_dictionary_v1/`.
* **Default LLM narrative mode is `bound`** (`genai/bound_narrative.py`). The LLM cites ARD facts as `[[F12.pct]]` and the engine renders the numbers. A deterministic check requires each number to be attributed to its own arm and, where a display has several, to its own category (AE category, OCMQ name and scope, subgroup level, eDISH quadrant; demographics: arm only). Up to 2 repairs, then template fallback. Swaps between facts that share arm and category (e.g. two demographic levels) can still pass. The older `audited` mode remains available.
* The membership auditor (`audited` mode) checks numeric *membership*, not attribution. It detects only 74.6% of injected last-digit errors and 0.0% of swapped values (`table3b_injection_sensitivity.csv`). The zero drift comes from grounding the LLM in the ARD.
* Benchmark caveats: the strict execution metric counts an inert TEAE window attached to demographics/eDISH as a mismatch (prompt C29); three failures are refusals of numeric AGE thresholds. Benchmark tasks are author-selected; Tier 2b addresses phrasing only.
* Run 1 of the LLM benchmark was invalidated (the host gateway rewrote `<`/`>` in system prompts) and is archived in `validation/llm_cache/invalidated_run1_angle_bracket_transport/`.
* The scaffold's synthetic eDISH generator never planted a Hy's Law case (`i % 30` never selects the high-dose arm). This is fixed in `scripts/fetch_project3_data.py`.

## Quick start
```bash
pip install -e ".[dev]"
python scripts/fetch_project3_data.py --offline-demo     # synthetic eDISH; add no flag to export pharmaverseadam via Rscript
pytest -q
python validation/eval_paraphrase.py      # Tier 2b replay from cache
python validation/eval_attribution.py     # Tier 3c replay (dev + held-out)
uvicorn stfig_studio.api.main:app --reload             # API (optional LLM: see "LLM backends" below)
streamlit run src/stfig_studio/ui/studio_app.py
```

## LLM backends (hosted or air-gapped)

The LLM is optional; without one the rule-based planner and deterministic template narratives are used.

| `STFIG_LLM_BACKEND` | Endpoint | Other variables |
|---|---|---|
| `anthropic` | Anthropic Messages API | `STFIG_LLM_MODEL`, `ANTHROPIC_API_KEY` (`pip install -e .[llm]`) |
| `ollama` | `POST {OLLAMA_BASE_URL}/api/chat` (default `http://localhost:11434`) | `STFIG_LLM_MODEL`, e.g. `qwen2.5:14b-instruct` |
| `openai` | `POST {STFIG_LLM_BASE_URL or OLLAMA_BASE_URL}/v1/chat/completions` (vLLM, llama.cpp, LM Studio, Ollama) | `STFIG_LLM_MODEL`, optional `STFIG_LLM_API_KEY` |

`STFIG_LLM_TIMEOUT` (s, default 120), `STFIG_LLM_TEMPERATURE` (default 0) and `STFIG_LLM_MAX_TOKENS` (default 2000) apply to the
local backends. `GET /health` reports the active backend (never the key). `POST /narrative/bound` takes `{"spec": {...}}` or
`{"ard": {...}}` and returns the narrative, its `source` (`llm-fact-bound` or `template`), the number of attempts and the
attribution-check result; if no LLM is configured, or the LLM fails, the deterministic template narrative is returned.

## Review-session store

Saved templates, executed displays (input and ARD SHA-256 fingerprints, UTC time) and exported reports are kept in
`STFIG_SESSION_DB` (any SQLAlchemy URL; default `sqlite:///data/stfig_sessions.sqlite`). API: `GET/POST /templates`,
`GET /templates/{name}`, `GET /runs?limit=N`, `GET /reports`. The studio exposes the same store in the sidebar section
"Saved Templates & Audit History".

## Reproduce the validation
```bash
Rscript validation/r_reference/stfig_reference.R .   # R reference ARD
python validation/verify_concordance.py              # Tier 1
python validation/eval_nl_prompts.py                 # Tiers 2-3, replayed from validation/llm_cache (no network)
python manuscript/fig1_architecture.py && python manuscript/build_draft.py
```

## Layout
`src/stfig_studio/` contains `spec.py` (ARS spec schema), `db/` (ADaM loader, validator, DuckDB), `engine/` (stats, ARD, OCMQ mapper, tables, figures), `genai/` (nl_to_ars, narrative_guard), `reporting/` (DOCX/HTML), `api/` (FastAPI) and `ui/` (Streamlit). `validation/` holds the R reference, benchmark prompts, LLM cache and evaluators. `manuscript/` holds the outline, the generated draft and `validation_tables/`. `examples/` holds an example pilot report.

## Author
Rejaul Karim, Independent Researcher (karimrej@msu.edu)

## Citation
If you use this software, please cite it using the metadata in [`CITATION.cff`](CITATION.cff).

## License
MIT. See [`LICENSE`](LICENSE). Copyright (c) 2026 Rejaul Karim.
The FDA OCMQ v4.1 workbook contains MedDRA terms under MSSO licensing and is not distributed with this repository.
