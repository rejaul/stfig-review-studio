"""Regenerate the TIRS submission figures from saved validation results only.

No LLM calls and no benchmark re-runs: every bar/point is read from
``manuscript/validation_tables/`` (OCMQ v4.1 results), except Figure 2b, which
re-uses the engine's deterministic eDISH computation
(``stfig_studio.engine.tables_stfig.edish_subject_peaks``) on ``data/cdisc_pilot``
exactly as the pilot eDISH display does.

Outputs (``manuscript/figures_tirs/``): for each figure a 600-DPI PNG and a vector
PDF (TrueType fonts embedded), plus ``bar_source_data.csv`` listing k, n, the
proportion and the 95% Wilson interval behind every bar.

Usage:  python manuscript/regenerate_tirs_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VT = HERE / "validation_tables"
OUT = HERE / "figures_tirs"
sys.path.insert(0, str(ROOT / "src"))

SINGLE, DOUBLE = 3.5, 7.2  # journal column widths (inches)
# Okabe-Ito colour-blind-safe palette
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "vermillion": "#D55E00",
      "sky": "#56B4E9", "purple": "#CC79A7", "yellow": "#F0E442", "black": "#000000", "grey": "#7F7F7F"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
})

BAR_ROWS: list[dict] = []  # k/n source data for every proportion bar


# --------------------------------------------------------------------------- helpers
def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return max(0.0, c - h), min(1.0, c + h)


def _tb(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().eq("true")


def panel_letter(ax, letter: str, x: float = -0.12, y: float = 1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def bars_with_ci(ax, x, ks, ns, color, width, figure, panel, labels, group_key, hatch=None, alpha=1.0,
                 label=None, fs=6.0, edge=None, rot=0):
    """Draw proportion bars (in %) with 95% Wilson CIs and a percentage label above each CI."""
    ps = np.array([k / n for k, n in zip(ks, ns)]) * 100
    cis = np.array([wilson(k, n) for k, n in zip(ks, ns)]) * 100
    err = np.clip(np.vstack([ps - cis[:, 0], cis[:, 1] - ps]), 0, None)
    ax.bar(x, ps, width, color=color, alpha=alpha, hatch=hatch, label=label,
           edgecolor=edge if edge else "none", linewidth=0.5 if edge else 0)
    ax.errorbar(x, ps, yerr=err, fmt="none", ecolor="#333333", elinewidth=0.6, capsize=1.6, capthick=0.6)
    for xi, p, hi in zip(x, ps, cis[:, 1]):
        ax.text(xi, hi + 1.5, f"{p:.0f}%", ha="center", va="bottom", fontsize=fs, rotation=rot)
    for g, k, n, p, (lo, hi) in zip(labels, ks, ns, ps, cis):
        BAR_ROWS.append({"figure": figure, "panel": panel, "group": g, "series": group_key, "k": int(k), "n": int(n),
                         "pct": round(p, 2), "wilson_lo_pct": round(lo, 2), "wilson_hi_pct": round(hi, 2)})


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=600)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png", "+ .pdf")


# --------------------------------------------------------------------------- Figure 1
def fig1_architecture() -> None:
    C_GENAI, C_DET, C_DATA, C_SPEC, C_OUT = "#FBE3C4", "#CDE8DC", "#D6E6F4", "#FFF3C4", "#E8E8E8"
    fig, ax = plt.subplots(figsize=(DOUBLE, 3.2))
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.03, 1.0)
    ax.set_axis_off()
    W, H = 0.20, 0.205
    xs = [0.0, 0.265, 0.53, 0.795]
    ytop, ybot = 0.56, 0.17
    B = {
        "nl": (xs[0], ytop, H, "Reviewer\nnatural-language request", C_GENAI),
        "plan": (xs[1], ytop, H, "nl_to_ars planner\npre-screen + LLM +\nPydantic/semantic checks", C_GENAI),
        "spec": (xs[2], ytop, H, "ARS specification\n(validated JSON)", C_SPEC),
        "guard": (xs[3], ytop, H, "bound_narrative\nLLM cites fact IDs; engine\nrenders numbers; arm/category\ncheck; template fallback",
                  C_GENAI),
        "adam": (xs[0], ybot, H, "ADaM\n(ADSL / ADAE / ADLB)\nvalidator + DuckDB", C_DATA),
        "ocmq": (xs[1], ybot, H, "OCMQ v4.1 dictionary\nNarrow / Broad /\nAlgorithmic", C_DATA),
        "eng": (xs[2], ybot, H, "Deterministic engine\nMN CIs, EAIR, OCMQ,\neDISH (no LLM arithmetic)", C_DET),
        "ard": (xs[3], ybot, H, "CDISC ARD (JSON)\nunrounded,\nfingerprinted", C_DET),
        "rep": (xs[3], 0.865, 0.115, "Studio / DOCX / HTML\n+ ARD audit appendix", C_OUT),
    }
    for k, (x, y, h, t, c) in B.items():
        ax.add_patch(FancyBboxPatch((x, y), W, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                    fc=c, ec="#404040", lw=0.6))
        ax.text(x + W / 2, y + h / 2, t, ha="center", va="center", fontsize=6.8, linespacing=1.15)

    def arrow(a, b, lab="", side="above", dx=0.0):
        xa, ya, ha_, *_ = B[a]
        xb, yb, hb, *_ = B[b]
        if abs(ya - yb) < 1e-9:
            s, e = (xa + W, ya + ha_ / 2), (xb, yb + hb / 2)
        elif yb > ya:
            s, e = (xa + W / 2, ya + ha_), (xb + W / 2, yb)
        else:
            s, e = (xa + W / 2, ya), (xb + W / 2, yb + hb)
        ax.add_patch(FancyArrowPatch(s, e, arrowstyle="-|>", mutation_scale=8, shrinkA=1.5, shrinkB=1.5,
                                     color="#333333", lw=0.8))
        if lab:
            if abs(ya - yb) < 1e-9:
                ax.text((s[0] + e[0]) / 2, s[1] + 0.03, lab, ha="center", va="bottom", fontsize=6, color="#8B0000")
            else:
                ax.text(s[0] + dx, (s[1] + e[1]) / 2, lab, ha="left", va="center", fontsize=6, color="#8B0000")

    arrow("nl", "plan")
    arrow("plan", "spec", "reject if\ninvalid")
    arrow("spec", "eng", "executes", dx=0.008)
    arrow("adam", "ocmq")
    arrow("ocmq", "eng")
    arrow("eng", "ard")
    arrow("ard", "guard", "numbers only\nfrom ARD", dx=0.008)
    arrow("guard", "rep")
    handles = [Patch(fc=C_GENAI, ec="#404040", lw=0.6, label="GenAI component (proposes specs / cites fact IDs)"),
               Patch(fc=C_DET, ec="#404040", lw=0.6, label="Deterministic computation (all statistics)"),
               Patch(fc=C_DATA, ec="#404040", lw=0.6, label="Input data / dictionary"),
               Patch(fc=C_SPEC, ec="#404040", lw=0.6, label="Validated specification"),
               Patch(fc=C_OUT, ec="#404040", lw=0.6, label="Review outputs")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=3, frameon=False,
              fontsize=6.3, handlelength=1.4, columnspacing=1.2)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    save(fig, "fig1_architecture_v2")


# --------------------------------------------------------------------------- Figure 2a
def fig2a_forest() -> None:
    d = pd.read_csv(VT / "ocmq_official_all_comparisons.csv")
    d = d[d.comparison == "Xanomeline High Dose vs Placebo"].copy()
    sig = set(d.loc[d.rd_ci_low > 0, "ocmq"])
    keep = sorted(sig | {"Hypersensitivity", "Hypoglycemia"})
    d = d[d.ocmq.isin(keep)]
    order = {"Narrow": 0, "Broad": 1, "Algorithmic": 2}
    d = d.assign(so=d.scope.map(order)).sort_values(["ocmq", "so"])
    rows, y, yt, ytl, gap = [], 0.0, [], [], 0.55
    for oc, g in d.groupby("ocmq", sort=True):
        ys = []
        for _, r in g.iterrows():
            rows.append((y, r))
            ys.append(y)
            y += 1
        yt.append(np.mean(ys))
        ytl.append(oc)
        y += gap
    ymax = y - gap
    col = {"Narrow": OI["blue"], "Broad": OI["vermillion"], "Algorithmic": OI["green"]}
    mk = {"Narrow": "s", "Broad": "o", "Algorithmic": "D"}
    fig = plt.figure(figsize=(DOUBLE, 5.6))
    ax = fig.add_axes([0.20, 0.075, 0.40, 0.905])
    tx = fig.add_axes([0.61, 0.075, 0.385, 0.905], sharey=ax)
    tx.set_axis_off()
    for i, (yy, r) in enumerate(rows):
        if i % 2 == 0:
            pass
        ax.errorbar(100 * r.risk_diff, yy, xerr=[[100 * (r.risk_diff - r.rd_ci_low)], [100 * (r.rd_ci_high - r.risk_diff)]],
                    fmt=mk[r.scope], color=col[r.scope], ms=3.2, elinewidth=0.8, capsize=1.5, capthick=0.6)
        ax.text(-0.01, yy, r.scope, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6,
                color=col[r.scope])
        nh, Nh = int(r["n_Xanomeline High Dose"]), int(r["N_Xanomeline High Dose"])
        npb, Npb = int(r["n_Placebo"]), int(r["N_Placebo"])
        tx.text(0.0, yy, f"{nh}/{Nh} ({100 * nh / Nh:.1f})", va="center", fontsize=6.3)
        tx.text(0.34, yy, f"{npb}/{Npb} ({100 * npb / Npb:.1f})", va="center", fontsize=6.3)
        tx.text(0.66, yy, f"{100 * r.risk_diff:.1f} ({100 * r.rd_ci_low:.1f}, {100 * r.rd_ci_high:.1f})",
                va="center", fontsize=6.3)
    head = -1.75
    tx.text(0.0, head, "High dose\nn/N (%)", fontsize=6.5, fontweight="bold", va="center")
    tx.text(0.34, head, "Placebo\nn/N (%)", fontsize=6.5, fontweight="bold", va="center")
    tx.text(0.66, head, "RD, pp\n(95% CI)", fontsize=6.5, fontweight="bold", va="center")
    ax.axvline(0, color="#555555", lw=0.6, ls="--")
    ax.set_yticks(yt)
    ax.set_yticklabels(ytl, fontsize=7)
    ax.tick_params(axis="y", length=0, pad=38)
    ax.set_ylim(ymax + 0.6, -2.5)
    ax.set_xlabel("Risk difference, high dose minus placebo (percentage points)")
    for s, yy in zip(ytl, yt):
        pass
    for yy in np.cumsum([len(g) + gap for _, g in d.groupby("ocmq", sort=True)])[:-1] - gap / 2 - 0.5:
        ax.axhline(yy, color="#DDDDDD", lw=0.5, zorder=0)
        tx.axhline(yy, color="#DDDDDD", lw=0.5, zorder=0)
    handles = [Line2D([], [], marker=mk[s], color=col[s], ls="-", lw=0.8, ms=3.2, label=s) for s in order]
    ax.legend(handles=handles, title="OCMQ scope", loc="lower right", frameon=False, fontsize=6.3, title_fontsize=6.5)
    save(fig, "fig2a_forest_ocmq_v2")


# --------------------------------------------------------------------------- Figure 2b
def fig2b_edish() -> None:
    from stfig_studio.db.adam_loader import read_adam_file
    from stfig_studio.engine.tables_stfig import edish_subject_peaks, population
    from stfig_studio.spec import ARSModificationSpec

    dd = ROOT / "data" / "cdisc_pilot"
    adsl, adlb = read_adam_file(dd / "adsl.csv"), read_adam_file(dd / "adlb.csv")
    spec = ARSModificationSpec(template_id="STFIG_EDISH", control_arm="Placebo")
    peaks = edish_subject_peaks(adlb, population(adsl, spec), spec.edish_x_param)
    trt = [c for c in peaks.columns if c.startswith("TRT")][0]
    arms = ["Placebo", "Xanomeline Low Dose", "Xanomeline High Dose"]
    sty = {"Placebo": (OI["blue"], "o"), "Xanomeline Low Dose": (OI["green"], "s"),
           "Xanomeline High Dose": (OI["vermillion"], "^")}
    fig, ax = plt.subplots(figsize=(SINGLE, 3.35))
    for a in arms:
        s = peaks[peaks[trt] == a]
        c, m = sty[a]
        ax.scatter(s.X, s.Y, s=9, marker=m, facecolor="none", edgecolor=c, linewidth=0.6,
                   label=f"{a.replace('Xanomeline', 'Xan.')} (n={len(s)})")
    lo, hi = 0.1, 20.0
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2, 3, 5, 10, 20]))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())
    ax.axvline(3, color=OI["grey"], ls="--", lw=0.6)
    ax.axhline(2, color=OI["grey"], ls="--", lw=0.6)
    q = peaks.QUADRANT.value_counts()
    n_hy = int(q.get("Potential Hy's Law", 0))
    n_tc = int(q.get("Temple's Corollary", 0))
    ax.text(3.4, 15, f"Potential Hy's Law\n(n={n_hy})", fontsize=6.3, va="top")
    ax.text(3.4, 0.115, f"Temple's Corollary\n(n={n_tc})", fontsize=6.3, va="bottom")
    ax.text(0.115, 15, f"Hyperbilirubinemia\n(n={int(q.get('Hyperbilirubinemia', 0))})", fontsize=6.3, va="top")
    ax.set_xlabel("Peak post-baseline ALT or AST (× ULN)")
    ax.set_ylabel("Peak post-baseline total bilirubin (× ULN)")
    ax.legend(loc="lower left", frameon=False, fontsize=6.2, handletextpad=0.2, borderaxespad=0.3)
    fig.tight_layout(pad=0.3)
    save(fig, "fig2b_edish_v2")
    peaks[["USUBJID", trt, "X", "Y", "QUADRANT"]].to_csv(OUT / "fig2b_edish_points.csv", index=False)


# --------------------------------------------------------------------------- Figure 3
def fig3_tier2() -> None:
    d = pd.read_csv(VT / "tier2_prompt_level.csv")
    arms = [("Full pipeline", "Full pipeline", OI["blue"]),
            ("Ablation", "Ablation: no pre-screen", OI["orange"]),
            ("Offline rule-based", "Offline rule-based planner", OI["green"])]
    tiers = ["A", "B", "C", "D"]
    tlab = ["A\nsingle\nparameter", "B\nmulti-condition\n/OCMQ", "C\nmulti-display\nreport", "D\nadversarial"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(DOUBLE, 2.75), gridspec_kw={"width_ratios": [1.45, 1]})
    w = 0.26
    for i, (prefix, lab, c) in enumerate(arms):
        sub = d[d.arm.str.startswith(prefix)]
        ks, ns = [], []
        for t in tiers:
            s = sub[sub.tier == t]
            col = "correct" if t == "D" else "exec_match"
            ks.append(int(_tb(s[col]).sum()))
            ns.append(len(s))
        bars_with_ci(a, np.arange(4) + (i - 1) * w, ks, ns, c, w, "fig3", "a", tiers, lab, label=lab, fs=6.0, rot=90)
    a.set_xticks(np.arange(4))
    a.set_xticklabels(tlab, fontsize=6.6)
    a.set_ylim(0, 125)
    a.set_yticks(range(0, 101, 20))
    a.set_ylabel("Prompts correct (%)\nA–C: ARD execution match; D: correct rejection")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=False, fontsize=6.3, handlelength=1.2,
             columnspacing=1.0)
    panel_letter(a, "a", x=-0.14, y=1.08)

    p = pd.read_csv(VT / "tier2b_paraphrase_prompt_level.csv")
    w2 = 0.36
    for i, (src, lab, c, h) in enumerate([("original_correct", "Original wording (same items)", OI["sky"], None),
                                         ("correct", "LLM paraphrase", OI["blue"], None)]):
        ks, ns = [], []
        for t in tiers:
            s = p[p.tier == t]
            ks.append(int(_tb(s[src]).sum()))
            ns.append(len(s))
        bars_with_ci(b, np.arange(4) + (i - 0.5) * w2, ks, ns, c, w2, "fig3", "b", tiers, lab, label=lab, fs=6.0, rot=90)
    nk = [len(p[p.tier == t]) for t in tiers]
    b.set_xticks(np.arange(4))
    b.set_xticklabels([f"{t}\n(n={n})" for t, n in zip(tiers, nk)], fontsize=6.6)
    b.set_ylim(0, 125)
    b.set_yticks(range(0, 101, 20))
    b.set_ylabel("Prompts correct (%)")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=False, fontsize=6.3, handlelength=1.2)
    panel_letter(b, "b", x=-0.16, y=1.08)
    fig.tight_layout(pad=0.4, w_pad=1.5)
    save(fig, "fig3_tier2_planner_and_paraphrase_v2")


# --------------------------------------------------------------------------- Figure 4
def fig4_tier3() -> None:
    t3 = pd.read_csv(VT / "table3_narrative_drift.csv")
    inj = pd.read_csv(VT / "table3b_injection_sensitivity.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(DOUBLE, 2.55), gridspec_kw={"width_ratios": [1, 1.25]})
    lab = {"U1": "U1\nunconstrained,\nraw counts", "U2": "U2\nARD fact sheet,\nno audit", "G": "G\nfact sheet +\nguard"}
    keys = [s.split(":")[0] for s in t3.Pipeline]
    ks = t3["Unmatched numbers"].astype(int).tolist()
    ns = t3["Numbers audited"].astype(int).tolist()
    bars_with_ci(a, np.arange(len(keys)), ks, ns, [OI["vermillion"], OI["blue"], OI["green"]], 0.55, "fig4", "a",
                 keys, "numbers not matching ARD", fs=6.3)
    a.set_xticks(np.arange(len(keys)))
    a.set_xticklabels([f"{lab[k_]}\n{k}/{n}" for k_, k, n in zip(keys, ks, ns)], fontsize=6.6)
    a.set_ylim(0, 30)
    a.set_ylabel("Numbers not matching ARD (%)")
    panel_letter(a, "a", x=-0.15, y=1.06)

    nm = {"last_digit": "Last-digit change", "sign_flip": "Sign flip", "relative_10pct": "±10% relative change",
          "swap": "Value swap"}
    ks2 = inj.Detected.astype(int).tolist()
    ns2 = inj.Trials.astype(int).tolist()
    keys2 = inj["Injected error"].tolist()
    bars_with_ci(b, np.arange(len(keys2)), ks2, ns2, OI["blue"], 0.55, "fig4", "b", keys2,
                 "membership audit detection", fs=6.3)
    b.set_xticks(np.arange(len(keys2)))
    b.set_xticklabels([f"{nm.get(k_, k_)}\n{k}/{n}" for k_, k, n in zip(keys2, ks2, ns2)], fontsize=6.6)
    b.set_ylim(0, 110)
    b.set_yticks(range(0, 101, 20))
    b.set_ylabel("Injected errors detected by\nmembership audit (%)")
    panel_letter(b, "b", x=-0.15, y=1.06)
    fig.tight_layout(pad=0.6, w_pad=2.0)
    save(fig, "fig4_tier3_drift_and_sensitivity_v2")


# --------------------------------------------------------------------------- Figure 5
def fig5_swap() -> None:
    groups = [("free text (U2)", "membership_detected", "Membership\naudit"),
              ("free text (U2)", "proximity_detected", "Proximity\naudit"),
              ("bound draft (B)", "membership_detected", "Membership\naudit"),
              ("bound draft (B)", "bound_detected", "Bound\ncheck")]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.6), sharey=True)
    w = 0.36
    for ax, split, letter in zip(axes, ("heldout", "dev"), "ab"):
        tr = pd.read_csv(VT / f"tier3c_swap_trials_{split}.csv")
        tr["cross"] = _tb(tr.cross_arm)
        for i, (cross, lab, c) in enumerate([(True, "Cross-arm swap", OI["blue"]),
                                            (False, "Same-arm swap", OI["vermillion"])]):
            ks, ns, gl = [], [], []
            for tgt, colname, gname in groups:
                s = tr[(tr.target == tgt) & (tr.cross == cross)]
                ks.append(int(_tb(s[colname]).sum()))
                ns.append(len(s))
                gl.append(f"{tgt} | {colname}")
            bars_with_ci(ax, np.arange(4) + (i - 0.5) * w, ks, ns, c, w, "fig5", f"{letter} ({split})", gl, lab,
                         label=lab, fs=6.0, alpha=1.0 if split == "heldout" else 0.55)
        ax.set_xticks(np.arange(4))
        ax.set_xticklabels([g[2] for g in groups], fontsize=6.6)
        ax.set_ylim(0, 115)
        ax.set_yticks(range(0, 101, 20))
        ax.axvline(1.5, color="#BBBBBB", lw=0.6, ls=":")
        for xc, t in ((0.5, "Free-text narrative (U2)"), (2.5, "Bound draft (B)")):
            ax.text(xc, -0.21, t, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.6,
                    style="italic")
        nctx = {"heldout": 16, "dev": 24}[split]
        ax.text(0.5, 1.02, f"{'Held-out' if split == 'heldout' else 'Development'} contexts (n={nctx})",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=7)
        panel_letter(ax, letter, x=-0.13 if letter == "a" else -0.06, y=1.02)
    axes[0].set_ylabel("Swapped values detected (%)")
    axes[0].legend(loc="upper left", frameon=False, fontsize=6.3, handlelength=1.2, bbox_to_anchor=(0.0, 1.0))
    fig.tight_layout(pad=0.4, w_pad=1.0)
    save(fig, "fig5_tier3c_swap_detection_v2")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig1_architecture()
    fig2a_forest()
    fig2b_edish()
    fig3_tier2()
    fig4_tier3()
    fig5_swap()
    pd.DataFrame(BAR_ROWS).to_csv(OUT / "bar_source_data.csv", index=False)
    print("wrote", OUT / "bar_source_data.csv", f"({len(BAR_ROWS)} bars)")


if __name__ == "__main__":
    main()
