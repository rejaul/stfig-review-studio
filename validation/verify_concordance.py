"""Tier 1 concordance: Python STF-IG engine vs independent R {pharmaverse} reference.

Steps
1. (optional, ``--run-r``) execute ``validation/r_reference/stfig_reference.R`` via Rscript;
2. run the Python engine for the same 10 configurations on CDISC Pilot 01 (pharmaverseadam);
3. join both ARDs on (config, display, analysis, group1_level, variable_level, group2_level, stat_name);
4. require 100 % key coverage, exact equality of counts, and max |delta| <= 1e-6 for all floats;
5. synthetic eDISH stress test: planted Hy's Law / Temple's corollary cases must be recovered exactly.

Outputs -> manuscript/validation_tables/: table1_concordance.csv, tier1_concordance_detail.csv,
tier1_summary.json, edish_stress_test.csv
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stfig_studio.db.adam_loader import read_adam_file  # noqa: E402
from stfig_studio.engine.ocmq_mapper import load_dictionary  # noqa: E402
from stfig_studio.engine.tables_stfig import edish_subject_peaks, population, run_display  # noqa: E402
from stfig_studio.spec import ARSModificationSpec, CohortFilter  # noqa: E402

TOL = 1e-6
OUT = ROOT / "manuscript" / "validation_tables"
REF = ROOT / "validation" / "reference_outputs" / "r_pharmaverse_reference_ard.csv"
KEY = ["config_id", "display_id", "analysis_id", "group1_level", "variable_level", "group2_level", "stat_name"]
COUNT_STATS = {"n", "N", "n_events"}

CONFIGS: list[tuple[str, dict]] = [
    ("C1_DEMO", dict(template_id="STFIG_DEMO")),
    ("C2_AEOV_TRTEMFL", dict(template_id="STFIG_AE_OVERVIEW")),
    ("C3_AEOV_W28", dict(template_id="STFIG_AE_OVERVIEW", teae_window_days=28)),
    ("C4_AEOV_W30", dict(template_id="STFIG_AE_OVERVIEW", teae_window_days=30)),
    ("C5_AEOV_W42", dict(template_id="STFIG_AE_OVERVIEW", teae_window_days=42)),
    ("C6_AEOV_F65_W30", dict(template_id="STFIG_AE_OVERVIEW", teae_window_days=30,
                              cohort_filters=[CohortFilter(variable="SEX", op="==", value="F"),
                                              CohortFilter(variable="AGE", op=">=", value=65)])),
    ("C7_OCMQ_BOTH_ALG", dict(template_id="STFIG_OCMQ", ocmq_scope="Both", include_algorithmic=True)),
    ("C8_FOREST_BOTH_ALG", dict(template_id="STFIG_FOREST", ocmq_scope="Both", include_algorithmic=True)),
    ("C9_EDISH", dict(template_id="STFIG_EDISH")),
    ("C10_SUBGROUP", dict(template_id="STFIG_SUBGROUP")),
]
DISPLAY_LABEL = {
    "STFIG_DEMO": "(1) Demographics & Disposition",
    "STFIG_AE_OVERVIEW": "(2) Overview of TEAEs (TRTEMFL; 28/30/42-day windows; filtered cohort)",
    "STFIG_OCMQ": "(3) OCMQ Narrow/Broad/Algorithmic Table",
    "STFIG_FOREST": "(4) Risk-Difference Forest Plot (MN 95% CI)",
    "STFIG_EDISH": "(5) eDISH / Hy's Law Quadrants",
    "STFIG_SUBGROUP": "(6) Subgroup Safety Summary",
}


def load_pilot() -> dict[str, pd.DataFrame]:
    d = ROOT / "data" / "cdisc_pilot"
    return {dom: read_adam_file(d / f"{dom.lower()}.csv") for dom in ("ADSL", "ADAE", "ADLB")}


def python_ard() -> pd.DataFrame:
    data = load_pilot()
    official = ROOT / "data" / "ocmq_dictionary" / "fda_ocmq_v4_1.xlsx"
    ocmq = load_dictionary(official if official.exists() else ROOT / "data" / "ocmq_dictionary" / "demo_ocmq_pilot.json")
    frames = []
    for cid, kw in CONFIGS:
        res = run_display(ARSModificationSpec(**kw), data, ocmq)
        f = res.ard.to_frame()
        f = f[~f["analysis_id"].isin(["ALPHA", "TEAE_WINDOW", "BIGN"])].copy()
        f.insert(0, "config_id", cid)
        frames.append(f)
    out = pd.concat(frames, ignore_index=True)
    return out[KEY + ["stat"]]


def _norm_keys(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in KEY:
        df[c] = df[c].astype(object).where(df[c].notna(), "").astype(str)
        df[c] = df[c].replace({"nan": "", "None": "", "NA": "", "<NA>": ""})
    return df


def compare(py: pd.DataFrame, r: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    py, r = _norm_keys(py), _norm_keys(r)
    # R {cards} reports SAFFL-only Total as group "Total" for demographics; demo p/N/n keys align directly.
    m = py.merge(r, on=KEY, how="outer", suffixes=("_py", "_r"), indicator=True)
    r_bad = m["stat_r"].notna() & ~m["stat_r"].astype(str).isin(["NA", ""]) & pd.to_numeric(m["stat_r"], errors="coerce").isna()
    if r_bad.any():
        raise ValueError(f"Non-numeric R reference values: {m.loc[r_bad, 'stat_r'].unique()[:5]}")
    m["stat_py"] = pd.to_numeric(m["stat_py"], errors="coerce")
    m["stat_r"] = pd.to_numeric(m["stat_r"], errors="coerce")
    both_nan = m["stat_py"].isna() & m["stat_r"].isna()
    m["abs_delta"] = (m["stat_py"] - m["stat_r"]).abs()
    m.loc[both_nan, "abs_delta"] = 0.0
    m["is_count"] = m["stat_name"].isin(COUNT_STATS)
    m["pass"] = (m["_merge"] == "both") & np.where(m["is_count"], m["abs_delta"] == 0, m["abs_delta"] <= TOL)
    rows = []
    for disp, g in m.groupby("display_id", sort=False):
        matched = g[g["_merge"] == "both"]
        rows.append({
            "Display": DISPLAY_LABEL.get(disp, disp),
            "Configurations": g["config_id"].nunique(),
            "ARD statistics compared": int(len(matched)),
            "Python-only keys": int((g["_merge"] == "left_only").sum()),
            "R-only keys": int((g["_merge"] == "right_only").sum()),
            "Count statistics exact": f"{int((matched['is_count'] & (matched['abs_delta'] == 0)).sum())}/{int(matched['is_count'].sum())}",
            "Max |delta| (non-count)": float(matched.loc[~matched["is_count"], "abs_delta"].max()) if (~matched["is_count"]).any() else 0.0,
            "Pass": bool(g["pass"].all()),
        })
    table = pd.DataFrame(rows)
    summary = {
        "n_statistics_compared": int((m["_merge"] == "both").sum()),
        "n_unmatched_keys": int((m["_merge"] != "both").sum()),
        "n_count_statistics": int(m.loc[m["_merge"] == "both", "is_count"].sum()),
        "max_abs_delta_overall": float(m.loc[m["_merge"] == "both", "abs_delta"].max()),
        "tolerance": TOL,
        "all_pass": bool(m["pass"].all()),
        "n_configurations": len(CONFIGS),
        "n_displays": int(m["display_id"].nunique()),
    }
    return table, m, summary


def edish_stress() -> tuple[pd.DataFrame, dict]:
    syn = ROOT / "data" / "synthetic"
    if not (syn / "synthetic_adlb_edish.csv").exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "fetch_project3_data.py"), "--offline-demo"], check=True)
    adsl = read_adam_file(syn / "synthetic_adsl_edish.csv")
    adlb = read_adam_file(syn / "synthetic_adlb_edish.csv")
    truth = pd.read_csv(syn / "synthetic_edish_truth.csv")
    spec = ARSModificationSpec(template_id="STFIG_EDISH", control_arm="Placebo")
    peaks = edish_subject_peaks(adlb, population(adsl, spec), "ALT_OR_AST")
    m = truth.merge(peaks[["USUBJID", "QUADRANT"]], on="USUBJID", how="left")
    ct = pd.crosstab(m["TRUE_QUADRANT"], m["QUADRANT"].fillna("MISSING"))
    acc = float((m["TRUE_QUADRANT"] == m["QUADRANT"]).mean())
    hy_true = set(m.loc[m["TRUE_QUADRANT"] == "Potential Hy's Law", "USUBJID"])
    hy_pred = set(m.loc[m["QUADRANT"] == "Potential Hy's Law", "USUBJID"])
    summ = {"n_subjects": int(len(m)), "quadrant_agreement": acc, "hys_law_planted": len(hy_true),
            "hys_law_detected": len(hy_pred & hy_true), "hys_law_false_positive": len(hy_pred - hy_true),
            "temples_planted": int((m["TRUE_QUADRANT"] == "Temple's Corollary").sum()),
            "temples_detected": int(((m["TRUE_QUADRANT"] == "Temple's Corollary") & (m["QUADRANT"] == "Temple's Corollary")).sum())}
    return ct.reset_index(), summ


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-r", action="store_true", help="re-run the R reference via Rscript")
    args = ap.parse_args()
    if args.run_r:
        rscript = shutil.which("Rscript")
        if not rscript:
            print("Rscript not on PATH", file=sys.stderr)
            return 2
        subprocess.run([rscript, str(ROOT / "validation" / "r_reference" / "stfig_reference.R"), str(ROOT)], check=True)
    if not REF.exists():
        print(f"Reference ARD missing: {REF}. Run with --run-r.", file=sys.stderr)
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    table, detail, summary = compare(python_ard(), pd.read_csv(REF, dtype=str, keep_default_na=False))
    ct, stress = edish_stress()
    summary["edish_stress"] = stress
    table.to_csv(OUT / "table1_concordance.csv", index=False)
    detail.drop(columns=["_merge"]).assign(merge=detail["_merge"].astype(str)).to_csv(OUT / "tier1_concordance_detail.csv", index=False)
    ct.to_csv(OUT / "edish_stress_test.csv", index=False)
    (OUT / "tier1_summary.json").write_text(json.dumps(summary, indent=2))
    print(table.to_string(index=False))
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_pass"] and stress["quadrant_agreement"] == 1.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
