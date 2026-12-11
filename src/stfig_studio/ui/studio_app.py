"""Interactive FDA STF-IG Reviewer Studio (Streamlit + Plotly + guarded GenAI co-pilot).

Run:  streamlit run src/stfig_studio/ui/studio_app.py

* Drag-and-drop ADaM upload (.xpt/.csv/.parquet) with strict validation, or bundled demo data.
* Live controls: TEAE window, OCMQ Narrow/Broad/Both + algorithmic, cohort filters, CI level, control arm.
* Six STF-IG displays (tables + interactive forest and eDISH charts).
* Co-pilot: NL request -> validated ARS spec (rejections shown with reason) -> one-click apply.
* Audited narratives and one-click DOCX/HTML report composer with embedded ARD JSON.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stfig_studio.db.adam_loader import AdamStore, read_adam_file, validate_adam  # noqa: E402
from stfig_studio.db.session_store import TemplateExistsError, ard_fingerprints, get_store  # noqa: E402
from stfig_studio.engine.figures_stfig import edish_plotly, forest_plotly  # noqa: E402
from stfig_studio.engine.ocmq_mapper import load_dictionary  # noqa: E402
from stfig_studio.engine.tables_stfig import DisplayError, run_display  # noqa: E402
from stfig_studio.genai import nl_to_ars as nl  # noqa: E402
from stfig_studio.genai.narrative_guard import audit_narrative_against_ard, guarded_narrative, template_narrative  # noqa: E402
from stfig_studio.reporting.report_builder import SafetyReport, build_section, to_docx, to_html  # noqa: E402
from stfig_studio.spec import TEMPLATE_TITLES, ARSModificationSpec, CohortFilter  # noqa: E402

DATA = ROOT / "data"
st.set_page_config(page_title="STF-IG Reviewer Studio", layout="wide")


def _llm():
    from stfig_studio.api.main import STATE
    return STATE.llm


# --------------------------------------------------------------------------- data
@st.cache_resource
def _demo_store(source: str) -> AdamStore:
    s = AdamStore()
    if source == "CDISC Pilot 01 (pharmaverseadam)":
        for dom in ("ADSL", "ADAE", "ADLB"):
            s.load(DATA / "cdisc_pilot" / f"{dom.lower()}.csv", dom)
    elif source == "Bundled 6-subject sample":
        s.load(DATA / "cdisc_pilot" / "sample_adsl.csv", "ADSL")
        s.load(DATA / "cdisc_pilot" / "sample_adae.csv", "ADAE")
    else:
        s.load(DATA / "synthetic" / "synthetic_adsl_edish.csv", "ADSL")
        s.load(DATA / "synthetic" / "synthetic_adlb_edish.csv", "ADLB")
    return s


st.sidebar.title("STF-IG Reviewer Studio")
src = st.sidebar.selectbox("Data source", ["CDISC Pilot 01 (pharmaverseadam)", "Bundled 6-subject sample",
                                           "Synthetic eDISH stress set", "Upload ADaM files"])
if src == "Upload ADaM files":
    store = st.session_state.setdefault("upload_store", AdamStore())
    ups = st.sidebar.file_uploader("Drag & drop ADSL / ADAE / ADLB (.xpt, .csv, .parquet); file name must start with the domain",
                                   type=["xpt", "csv", "parquet"], accept_multiple_files=True)
    for up in ups or []:
        dom = Path(up.name).stem.split("_")[0].upper()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / up.name
            p.write_bytes(up.getvalue())
            df = read_adam_file(p)
        rep = validate_adam(df, dom)
        if rep.ok:
            store.register(dom, df)
            st.sidebar.success(f"{dom}: {len(df)} rows validated")
        else:
            st.sidebar.error(f"{dom} rejected: " + "; ".join(i.message for i in rep.errors))
else:
    store = _demo_store(src)

with st.sidebar.expander("Validation report", expanded=False):
    for dom, rep in store.reports.items():
        st.write(f"**{dom}** - {rep.n_rows} rows - {'OK' if rep.ok else 'ERRORS'}")
        for i in rep.issues:
            st.caption(f"{i.severity}: {i.message}")
    if store.has("ADSL"):
        for i in store.cross_check():
            st.caption(f"cross-domain {i.severity}: {i.message}")

ocmq_file = st.sidebar.file_uploader("OCMQ dictionary (FDA .xlsx or JSON)", type=["xlsx", "xlsm", "json"])
if ocmq_file is not None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / ocmq_file.name
        p.write_bytes(ocmq_file.getvalue())
        st.session_state["ocmq"] = load_dictionary(p)
official = DATA / "ocmq_dictionary" / "fda_ocmq_v4_1.xlsx"
ocmq = st.session_state.get("ocmq") or load_dictionary(official if official.exists() else DATA / "ocmq_dictionary" / "demo_ocmq_pilot.json")
if "DEMO" in ocmq.version:
    st.sidebar.warning("Using the DEMONSTRATION OCMQ dictionary (not FDA content). Upload the FDA OCMQ v4.1 workbook for review use.")

if not store.has("ADSL"):
    st.info("Load or upload ADSL to begin.")
    st.stop()
data = dict(store.tables)
adsl = data["ADSL"]
arms = sorted(adsl.loc[adsl["SAFFL"] == "Y", "TRT01A"].dropna().unique())

# --------------------------------------------------------------------------- controls
st.sidebar.header("Analysis settings")
use_window = st.sidebar.checkbox("Override TEAE definition with post-treatment window", value=False)
window = st.sidebar.slider("TEAE window after last dose (days)", 0, 120, 30) if use_window else None
scope = st.sidebar.radio("OCMQ scope", ["Narrow", "Broad", "Both"], horizontal=True)
algo = st.sidebar.checkbox("Include algorithmic OCMQs", value=False)
ocmq_sel = st.sidebar.multiselect("Restrict to OCMQs", ocmq.ocmq_names)
ctrl = st.sidebar.selectbox("Control arm", arms, index=arms.index("Placebo") if "Placebo" in arms else 0)
conf = st.sidebar.select_slider("CI level", options=[0.90, 0.95, 0.99], value=0.95)
sexes = st.sidebar.multiselect("Sex", sorted(adsl["SEX"].dropna().unique()) if "SEX" in adsl else [])
age_rng = None
if "AGE" in adsl:
    lo, hi = int(adsl["AGE"].min()), int(adsl["AGE"].max())
    age_rng = st.sidebar.slider("Age range", lo, hi, (lo, hi))
edx = st.sidebar.selectbox("eDISH x-axis", ["ALT_OR_AST", "ALT", "AST"])
nmode = st.sidebar.radio("LLM narrative mode", ["bound", "audited"], horizontal=True,
                         help="bound: LLM cites ARD facts by ID and the engine renders numbers (arm attribution checked); "
                              "audited: free text with numeric membership audit")

filters = []
if sexes:
    filters.append(CohortFilter(variable="SEX", op="in", value=list(sexes)))
if age_rng and age_rng != (int(adsl["AGE"].min()), int(adsl["AGE"].max())):
    filters += [CohortFilter(variable="AGE", op=">=", value=age_rng[0]), CohortFilter(variable="AGE", op="<=", value=age_rng[1])]


def make_spec(tid: str) -> ARSModificationSpec:
    return ARSModificationSpec(template_id=tid, teae_window_days=window, ocmq_scope=scope, include_algorithmic=algo,
                               ocmq_names=ocmq_sel or None, cohort_filters=filters, control_arm=ctrl,
                               alpha=round(1 - conf, 2), edish_x_param=edx)


override = st.session_state.get("copilot_spec")

# --------------------------------------------------------------------------- saved templates & audit history
try:
    sessions = get_store()  # STFIG_SESSION_DB, default sqlite:///data/stfig_sessions.sqlite
except Exception as e:  # noqa: BLE001 - the studio must still work without a writable store
    sessions = None
    st.sidebar.warning(f"Session store unavailable ({e}); templates and audit history disabled.")
history = st.sidebar.expander("Saved Templates & Audit History", expanded=False)
if sessions is not None:
    with history:
        cur_specs = ([ARSModificationSpec.model_validate(s) for s in override] if override
                     else [make_spec(t) for t in TEMPLATE_TITLES])
        labels = [f"{i + 1}. {sp.template_id.replace('STFIG_', '')}" for i, sp in enumerate(cur_specs)]
        # key depends on the number of specs so a stale selection never indexes past a shorter list
        pick = labels.index(st.selectbox("Spec to save", labels, key=f"tpl_pick_{len(labels)}"))
        tpl_name = st.text_input("Template name", key="tpl_name", placeholder="e.g. broad-ocmq-women-65plus")
        tpl_over = st.checkbox("Overwrite if it exists", value=False, key="tpl_over")
        if st.button("Save current spec as template", key="tpl_save") and tpl_name.strip():
            try:
                sessions.save_template(tpl_name, cur_specs[pick], overwrite=tpl_over)
                st.success(f"Saved template '{tpl_name.strip()}'")
            except TemplateExistsError as e:
                st.error(str(e))
        saved = [t["name"] for t in sessions.list_templates()]
        if saved:
            load_name = st.selectbox("Saved templates", saved, key="tpl_load_name")
            if st.button("Load template", key="tpl_load"):
                st.session_state["copilot_spec"] = [sessions.load_spec(load_name).model_dump(mode="json")]
                st.rerun()
        else:
            st.caption("No saved templates yet.")


def _audit_run(res, spec: ARSModificationSpec) -> int | None:
    """Record an executed display once per (spec, ARD) in this browser session; returns the run id."""
    if sessions is None:
        return None
    seen = st.session_state.setdefault("recorded_runs", {})
    key = ard_fingerprints(res.ard)["ard_sha256"]
    if key not in seen:
        seen[key] = sessions.record_run(res.ard, spec, source="studio")["id"]
    return seen[key]

# --------------------------------------------------------------------------- co-pilot
with st.expander("GenAI co-pilot (natural language -> validated ARS spec)", expanded=bool(override)):
    q = st.text_input("Request", placeholder="e.g. Broad OCMQ forest plot for women aged 65+ with a 30-day window")
    if st.button("Plan") and q:
        ctx = nl.build_context(data, ocmq.ocmq_names, control_arm=ctrl)
        llm = _llm()
        if llm is None:
            nl.set_rule_context(ctx)
            llm = nl.rule_based_llm
            st.caption("No LLM configured - using the offline rule-based planner.")
        out = nl.plan_request(q, llm, ctx)
        if out.status == "rejected":
            st.error(f"Rejected ({out.rejection_code}): {out.rejection_reason}")
        else:
            st.success(f"Accepted: {out.kind} with {len(out.specs())} display(s)")
            st.json([s.model_dump(mode='json') for s in out.specs()])
            st.session_state["copilot_specs"] = [s.model_dump(mode="json") for s in out.specs()]
    if st.session_state.get("copilot_specs") and st.button("Apply co-pilot spec(s)"):
        st.session_state["copilot_spec"] = st.session_state["copilot_specs"]
        st.rerun()
    if override and st.button("Clear co-pilot override"):
        st.session_state.pop("copilot_spec", None)
        st.rerun()

# --------------------------------------------------------------------------- displays
results = {}
run_ids: dict[str, int | None] = {}
specs = [ARSModificationSpec.model_validate(s) for s in override] if override else [make_spec(t) for t in TEMPLATE_TITLES]
tabs = st.tabs([f"{i + 1}. {s.template_id.replace('STFIG_', '')}" for i, s in enumerate(specs)])
for tab, spec in zip(tabs, specs, strict=True):
    with tab:
        try:
            res = run_display(spec, data, ocmq)
        except DisplayError as e:
            st.warning(str(e))
            continue
        results[f"{spec.template_id}#{len(results)}"] = res
        run_ids[f"{spec.template_id}#{len(results) - 1}"] = _audit_run(res, spec)
        st.subheader(res.title)
        if spec.template_id == "STFIG_FOREST":
            scopes = st.multiselect("Show scopes", ["Narrow", "Broad", "Algorithmic"],
                                    default=sorted(res.plot_data["scope"].unique()), key=f"sc{len(results)}")
            cmp = st.selectbox("Comparison", sorted(res.plot_data["comparison"].unique()), key=f"cm{len(results)}")
            st.plotly_chart(forest_plotly(res.plot_data, comparison=cmp, scopes=scopes), width="stretch")
        if spec.template_id == "STFIG_EDISH" and res.plot_data is not None and len(res.plot_data):
            st.plotly_chart(edish_plotly(res.plot_data), width="stretch")
        st.dataframe(res.table, width="stretch", hide_index=True)
        for fn in res.footnotes:
            st.caption(fn)
        c1, c2 = st.columns(2)
        if c1.button("Draft audited narrative", key=f"n{len(results)}"):
            llm = _llm()
            if llm is None:
                text, srcn = template_narrative(res.ard, res.title, max_facts=8), "template"
            elif nmode == "bound":
                from stfig_studio.genai.bound_narrative import bound_narrative
                b = bound_narrative(res.ard, llm, title=res.title)
                text, srcn = b.text, "template fallback" if b.used_fallback else f"LLM fact-bound, {b.attempts} attempt(s)"
            else:
                g = guarded_narrative(res.ard, llm, title=res.title)
                text, srcn = g.text, "template fallback" if g.used_fallback else f"LLM, {g.attempts} attempt(s)"
            a = audit_narrative_against_ard(text, res.ard)
            st.info(text)
            st.caption(f"Source: {srcn}. Audit: {a.n_numbers} numbers, {len(a.unmatched_numbers)} unmatched, "
                       f"drift {100 * a.drift_rate:.1f}%")
        c2.download_button("ARD JSON", res.ard.to_json(), file_name=f"{res.display_id}_ard.json", key=f"j{len(results)}")

# --------------------------------------------------------------------------- report composer
st.header("Report composer")
chosen = st.multiselect("Displays to include", list(results), default=list(results))
title = st.text_input("Report title", "Custom Safety Review Report")
narr = st.checkbox("Include audited narratives", value=True)
if st.button("Compose report") and chosen:
    rep = SafetyReport(title=title)
    for k in chosen:
        rep.sections.append(build_section(results[k], llm=_llm() if narr else None, auto_narrative=narr,
                                          narrative_mode=nmode))
    st.session_state["report_docx"] = to_docx(rep)
    st.session_state["report_html"] = to_html(rep)
    st.session_state["report_json"] = rep.audit_json()
    if sessions is not None:
        ids = [run_ids[k] for k in chosen if run_ids.get(k) is not None]
        sessions.record_report(ids, "docx", "safety_review_report.docx", st.session_state["report_docx"])
        sessions.record_report(ids, "html", "safety_review_report.html", st.session_state["report_html"].encode("utf-8"))
if "report_docx" in st.session_state:
    c1, c2, c3 = st.columns(3)
    c1.download_button("Download DOCX", st.session_state["report_docx"], "safety_review_report.docx")
    c2.download_button("Download HTML", st.session_state["report_html"], "safety_review_report.html")
    c3.download_button("ARD audit bundle (JSON)", st.session_state["report_json"], "safety_review_ard_bundle.json")

# --------------------------------------------------------------------------- audit history (rendered last so it
# includes the runs recorded during this script run)
if sessions is not None:
    with history:
        st.markdown("**Recent runs** (newest first)")
        recent = sessions.list_runs(limit=10)
        if recent:
            lines = ["| run | UTC time | display | input SHA-256 | ARD SHA-256 | n |", "|---|---|---|---|---|---|"]
            lines += [f"| {r['id']} | {r['created_at'][:19].replace('T', ' ')} | {r['display_id']} | "
                      f"`{r['input_sha256'][:12]}` | `{r['ard_sha256'][:12]}` | {r['n_records']} |" for r in recent]
            st.markdown("\n".join(lines))
        else:
            st.caption("No runs recorded yet.")
        reps = sessions.list_reports(limit=5)
        if reps:
            st.markdown("**Recent report exports**")
            st.markdown("\n".join(f"- {x['created_at'][:19].replace('T', ' ')} {x['filename']} (runs {x['run_ids']}) "
                                   f"`{x['sha256'][:12]}`" for x in reps))
