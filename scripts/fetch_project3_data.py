"""Fetch CDISC Pilot 01 ADaM datasets, the FDA OCMQ v4.1 workbook, and build a
deterministic synthetic Hy's Law eDISH stress dataset (ADSL + ADLB).

Usage
-----
python scripts/fetch_project3_data.py --offline-demo   # no network: sample ADaM/OCMQ + synthetic eDISH
python scripts/fetch_project3_data.py                  # + pharmaverseadam export via Rscript + FDA workbook

If the FDA workbook cannot be downloaded (network policy, site layout change),
download it manually from the FDA OCMQ page and save it as
``data/ocmq_dictionary/fda_ocmq_v4_1.xlsx``; ``ocmq_mapper.load_dictionary``
reads it directly.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ADAM_DIR = ROOT / "data" / "cdisc_pilot"
OCMQ_DIR = ROOT / "data" / "ocmq_dictionary"
SYN_DIR = ROOT / "data" / "synthetic"

FDA_OCMQ_PAGE = "https://www.fda.gov/drugs/development-resources/office-new-drugs-custom-medical-queries-ocmqs"
ARMS = ["Placebo", "StudyDrug_Low", "StudyDrug_High"]


def export_pharmaverse_adam_via_r() -> bool:
    rscript = shutil.which("Rscript")
    if rscript is None:
        print("Rscript not found on PATH; skipping pharmaverseadam export.")
        return False
    r_code = f'''
    if (!requireNamespace("pharmaverseadam", quietly = TRUE)) {{
        install.packages("pharmaverseadam", repos = "https://cloud.r-project.org")
    }}
    library(pharmaverseadam)
    out <- "{ADAM_DIR.as_posix()}"
    datasets <- list(adsl=adsl, adae=adae, adlb=adlb, advs=advs)
    for (nm in names(datasets)) {{
        write.csv(datasets[[nm]], file.path(out, paste0(nm, ".csv")), row.names = FALSE, na = "")
    }}
    '''
    subprocess.run([rscript, "-e", r_code], check=True)
    return True


def fetch_fda_ocmq_workbook() -> Path | None:
    import requests
    try:
        resp = requests.get(FDA_OCMQ_PAGE, timeout=30)
        resp.raise_for_status()
    except Exception as exc:  # network policy or site change
        print(f"Could not reach FDA OCMQ page ({type(exc).__name__}). Download manually from: {FDA_OCMQ_PAGE}")
        return None
    links = re.findall(r'href="(/media/\d+/download[^"]*)"', resp.text)
    for rel in links:
        url = f"https://www.fda.gov{rel}"
        r = requests.get(url, timeout=60)
        ctype = r.headers.get("Content-Type", "").lower()
        if "spreadsheet" in ctype or "excel" in ctype or r.content[:2] == b"PK":
            out = OCMQ_DIR / "fda_ocmq_v4_1.xlsx"
            out.write_bytes(r.content)
            print(f"Downloaded FDA OCMQ workbook to {out}")
            return out
    print("No workbook link found; download OCMQ v4.1 manually from:", FDA_OCMQ_PAGE)
    return None


def generate_hys_law_stress_data(seed: int = 2026, n_subjects: int = 300) -> tuple[Path, Path]:
    """Synthetic ADSL + ADLB with planted Hy's Law / Temple's corollary cases (known ground truth).

    Planted cases (StudyDrug_High only, position j within arm): j % 10 == 0 -> ALT 3.5-12 xULN &
    BILI 2.2-5 xULN (potential Hy's Law, 10 subjects); j % 5 == 0 otherwise -> ALT 3.2-8 xULN &
    BILI 0.5-1.5 xULN (Temple's corollary, 10 subjects).  (The original scaffold used i % 30 on the
    global index, which never selects a StudyDrug_High subject, so no case was ever planted.)
    Background values are log-normal around 1 xULN, so a few background subjects can also cross a threshold
    (with seed 2026: 1 additional Temple's corollary, giving 11 in total). TRUE_QUADRANT in the truth key is
    derived from the final simulated values, so it includes such cases.
    """
    rng = np.random.default_rng(seed)
    adsl_rows, lb_rows, truth = [], [], []
    for i in range(1, n_subjects + 1):
        arm = ARMS[i % 3]
        usubjid = f"SYN-DILI-{i:04d}"
        alt_uln = float(rng.lognormal(mean=0.0, sigma=0.45))
        ast_uln = float(alt_uln * rng.lognormal(mean=-0.1, sigma=0.15))
        bili_uln = float(rng.lognormal(mean=-0.3, sigma=0.35))
        j = i // 3  # position within arm (StudyDrug_High subjects are i = 2, 5, 8, ...)
        if arm == "StudyDrug_High" and j % 10 == 0:
            alt_uln, bili_uln = float(rng.uniform(3.5, 12.0)), float(rng.uniform(2.2, 5.0))
            ast_uln = alt_uln * 0.8
        elif arm == "StudyDrug_High" and j % 5 == 0:
            alt_uln, bili_uln = float(rng.uniform(3.2, 8.0)), float(rng.uniform(0.5, 1.5))
            ast_uln = alt_uln * 0.8
        adsl_rows.append({"STUDYID": "SYN-STFIG-01", "USUBJID": usubjid, "TRT01A": arm, "SAFFL": "Y",
                          "AGE": int(rng.integers(30, 85)), "SEX": "F" if rng.random() < 0.5 else "M", "RACE": "WHITE"})
        for paramcd, val_uln, uln in [("ALT", alt_uln, 40.0), ("AST", ast_uln, 40.0), ("BILI", bili_uln, 1.2)]:
            for visit, ady, scale in (("Baseline", -1, 1.0), ("Week 4", 28, 0.85), ("Week 8", 56, 1.0)):
                v = val_uln if visit == "Week 8" else min(val_uln, 1.0) * scale
                lb_rows.append({"STUDYID": "SYN-STFIG-01", "USUBJID": usubjid, "TRT01A": arm, "SAFFL": "Y",
                                "PARAMCD": paramcd, "AVISIT": visit, "ADY": ady, "ABLFL": "Y" if ady < 0 else None,
                                "AVAL": round(v * uln, 4), "ANRHI": uln})
        x = max(alt_uln, ast_uln)
        q = ("Potential Hy's Law" if x >= 3 and bili_uln >= 2 else "Temple's Corollary" if x >= 3
             else "Hyperbilirubinemia" if bili_uln >= 2 else "Normal/Near-normal")
        truth.append({"USUBJID": usubjid, "TRT01A": arm, "TRUE_QUADRANT": q})
    SYN_DIR.mkdir(parents=True, exist_ok=True)
    p_sl, p_lb = SYN_DIR / "synthetic_adsl_edish.csv", SYN_DIR / "synthetic_adlb_edish.csv"
    pd.DataFrame(adsl_rows).to_csv(p_sl, index=False)
    pd.DataFrame(lb_rows).to_csv(p_lb, index=False)
    pd.DataFrame(truth).to_csv(SYN_DIR / "synthetic_edish_truth.csv", index=False)
    print(f"Generated synthetic eDISH stress data: {p_sl.name}, {p_lb.name} (+ truth key)")
    return p_sl, p_lb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline-demo", action="store_true")
    args = parser.parse_args()
    for d in (ADAM_DIR, OCMQ_DIR, SYN_DIR):
        d.mkdir(parents=True, exist_ok=True)
    generate_hys_law_stress_data()
    if args.offline_demo:
        print("Offline demo ready (sample ADSL/ADAE/OCMQ + synthetic eDISH ADSL/ADLB).")
        return
    export_pharmaverse_adam_via_r()
    fetch_fda_ocmq_workbook()


if __name__ == "__main__":
    main()
