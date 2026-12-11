"""Summarise CDISC Pilot 01 results under the official FDA OCMQ v4.1 workbook -> manuscript/validation_tables/."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stfig_studio.db.adam_loader import read_adam_file  # noqa: E402
from stfig_studio.engine.ocmq_mapper import load_dictionary  # noqa: E402
from stfig_studio.engine.tables_stfig import run_display  # noqa: E402
from stfig_studio.spec import ARSModificationSpec as S  # noqa: E402

OUT = ROOT / "manuscript" / "validation_tables"
WB = ROOT / "data" / "ocmq_dictionary" / "fda_ocmq_v4_1.xlsx"


def main() -> None:
    d = load_dictionary(WB)
    data = {k: read_adam_file(ROOT / "data" / "cdisc_pilot" / f"{k.lower()}.csv") for k in ("ADSL", "ADAE", "ADLB")}
    fr = run_display(S(template_id="STFIG_FOREST", ocmq_scope="Both", include_algorithmic=True), data, d)
    p = fr.plot_data
    arms = [c[2:] for c in p.columns if c.startswith("n_")]
    nz = p[p[[f"n_{a}" for a in arms]].sum(axis=1) > 0]
    te = data["ADAE"][data["ADAE"]["TRTEMFL"] == "Y"]
    pts = set(te["AEDECOD"].str.upper())
    searchable = set(d.terms.loc[d.terms["category"].isin(["Narrow", "Broad"]), "pt"])
    sig = p[p["rd_ci_low"] > 0].sort_values("risk_diff", ascending=False)
    hyp = p[(p["ocmq"] == "Hypersensitivity")].set_index(["comparison", "scope"])
    top = sig.iloc[0]
    summ = {
        "n_ocmq": len(d.ocmq_names), "n_terms_narrow": int((d.terms.category == "Narrow").sum()),
        "n_terms_broad": int((d.terms.category == "Broad").sum()), "n_terms_alg_only": int((d.terms.category == "AlgorithmicOnly").sum()),
        "algorithms_implemented": [k for k, v in d.algorithms.items() if v.kind != "not_computable"],
        "algorithms_not_computable": [k for k, v in d.algorithms.items() if v.kind == "not_computable"],
        "pilot_teae_pts": len(pts), "pilot_teae_pts_matched": len(pts & searchable),
        "pilot_teae_records_covered": float(te["AEDECOD"].str.upper().isin(searchable).mean()),
        "ocmq_with_any_teae": int(nz["ocmq"].nunique()),
        "n_comparisons": int(len(p)), "n_lower_ci_above_zero": int(len(sig)),
        "ocmq_with_lower_ci_above_zero": sorted(sig["ocmq"].unique()),
        "top": {"ocmq": top["ocmq"], "scope": top["scope"], "comparison": top["comparison"], "rd": float(top["risk_diff"]),
                "lo": float(top["rd_ci_low"]), "hi": float(top["rd_ci_high"])},
        "hypersensitivity_hd": {s: {k: float(hyp.loc[("Xanomeline High Dose vs Placebo", s), k]) for k in ("risk_diff", "rd_ci_low", "rd_ci_high")}
                                for s in ("Narrow", "Broad", "Algorithmic")},
        "hypersensitivity_alg_n": {a: int(hyp.loc[("Xanomeline High Dose vs Placebo", "Algorithmic"), f"n_{a}"]) for a in arms},
    }
    from stfig_studio.engine.tables_stfig import population, teae_records
    ae = teae_records(data["ADAE"], population(data["ADSL"], S(template_id="STFIG_OCMQ")), None)
    summ["hypersensitivity_pairs_added_subjects"] = len(d.algorithmic_subjects("Hypersensitivity", ae)
                                                        - d.subjects_with(ae, "Hypersensitivity", "Narrow"))
    (OUT / "ocmq_official_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
