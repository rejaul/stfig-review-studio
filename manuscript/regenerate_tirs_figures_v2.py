"""Regenerate the TIRS v2 figures (600-DPI PNG + vector PDF) from saved validation results.

No LLM calls and no benchmark re-runs. Every plotted value is read from
``manuscript/validation_tables/`` or recomputed with the engine's own deterministic
functions (eDISH: ``stfig_studio.engine.tables_stfig.edish_subject_peaks``), so the
figures cannot drift from the Results tables.

Outputs in ``manuscript/figures_tirs_v2/``:
  * fig1..fig5 as PNG (600 dpi) and PDF (TrueType fonts embedded)
  * ``bar_source_data.csv`` - k, n, proportion and 95% Wilson CI behind every bar
  * ``fig2a_forest_rows.csv`` / ``fig2b_edish_points.csv`` - point-level source data
  * ``CAPTIONS.md`` - captions whose numbers are filled from the same data

Usage:  python manuscript/regenerate_tirs_figures_v2.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VT = ROOT / "manuscript" / "validation_tables"
OUT = ROOT / "manuscript" / "figures_tirs_v2"
sys.path.insert(0, str(ROOT / "src"))

# ---------------------------------------------------------------------------
# Style: Arial/Helvetica first (journal standard), DejaVu only as fallback
# ---------------------------------------------------------------------------
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.titleweight": "normal",
    "axes.labelsize": 8.5,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "legend.frameon": False,
    "legend.fontsize": 7.5,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

# Okabe & Ito (2008) colour-blind-safe palette (the real hex values)
OI = {
    "black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
}
INK = "#222222"      # text / error bars
GREY = "#6B6B6B"     # reference lines, secondary text
BAND = "#F2F2F2"     # alternating row bands
DOUBLE = 7.2         # Springer double-column width (in)
SINGLE = 3.5         # single-column width (in)
Z95 = 1.959963984540054  # norm.ppf(0.975); avoids a scipy dependency

BAR_ROWS: list[dict] = []   # every bar's k/n/CI, written to bar_source_data.csv
NUM: dict = {}              # numbers used in CAPTIONS.md


def wilson_ci(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """95% Wilson score interval; (nan, nan) when n == 0 (undefined, not zero)."""
    if n <= 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def k_from_rate(p: float, n: int, what: str) -> int:
    """Recover an integer count from a stored proportion and fail loudly if it is not one."""
    k = p * n
    if abs(k - round(k)) > 1e-6:
        raise ValueError(f"{what}: rate {p} x n {n} = {k} is not an integer count")
    return int(round(k))


def bar_stats(k: int, n: int, figure: str, panel: str, group: str, series: str):
    """Percent, lower/upper error lengths (never negative) and a logged source row."""
    lo, hi = wilson_ci(k, n)
    p = k / n
    BAR_ROWS.append(dict(figure=figure, panel=panel, group=group, series=series, k=k, n=n,
                         proportion=round(p, 6), wilson_low=round(lo, 6), wilson_high=round(hi, 6)))
    return 100 * p, max(0.0, 100 * (p - lo)), max(0.0, 100 * (hi - p))


def panel_label(ax, letter: str, x: float = -0.12, y: float = 1.04) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="bottom", ha="left")


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def pct(x: float, d: int = 0) -> str:
    return f"{100 * x:.{d}f}%"


# ---------------------------------------------------------------------------
# Figure 1: two-plane architecture
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    fig, ax = plt.subplots(figsize=(DOUBLE, 3.9))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.5)
    ax.axis("off")

    genai_fc, genai_ec = "#FCEBD3", OI["orange"]
    spec_fc, spec_ec = "#FBF6C9", "#B8A800"
    det_fc, det_ec = "#D5EFE7", OI["green"]
    data_fc, data_ec = "#DCEBF7", OI["blue"]
    top_lane, bot_lane = (3.55, 2.80), (0.15, 2.80)   # (y0, height); gap 3.0-3.5 holds arrow labels

    def lane(y0, h, ec, ls, fc, title, sub, colour):
        ax.add_patch(patches.FancyBboxPatch((0.15, y0), 11.7, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                            facecolor=fc, edgecolor=ec, lw=0.9, ls=ls))
        ty = y0 + h - 0.25
        t1 = ax.text(0.35, ty, title, fontsize=8.5, fontweight="bold", color=colour, va="center")
        # place the subtitle right after the measured end of the bold title (no hard-coded offset)
        fig.canvas.draw()
        x_end = ax.transData.inverted().transform(t1.get_window_extent().get_points())[1, 0]
        ax.text(x_end + 0.15, ty, sub, fontsize=7.2, color=colour, va="center", style="italic")

    lane(*top_lane, genai_ec, (0, (4, 2)), "#FFFAF2", "GenAI plane",
         "proposes analysis specifications and cites fact IDs; performs no arithmetic", "#8A5A00")
    lane(*bot_lane, det_ec, "-", "#F4FBF8", "Deterministic plane",
         "computes every statistic from ADaM data", "#00654A")

    def box(x, y, w, h, title, body, fc, ec):
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.10",
                                            facecolor=fc, edgecolor=ec, lw=1.1))
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center", fontsize=7.6,
                fontweight="bold", color=INK)
        ax.text(x + w / 2, y + (h - 0.5) / 2, body, ha="center", va="center", fontsize=6.4,
                color="#333333", linespacing=1.35)

    H, W = 1.75, 2.55
    yt, yb = top_lane[0] + 0.3, bot_lane[0] + 0.3
    X = [0.40, 3.32, 6.24, 9.16]   # shared by both lanes so vertical arrows are truly vertical
    box(X[0], yt, W, H, "1  Reviewer request", "natural-language filter,\nwindow, OCMQ or\nreport query", genai_fc, genai_ec)
    box(X[1], yt, W, H, "2  Guarded planner", "frozen pre-screen + LLM\nPydantic & semantic gates\nout-of-scope \u2192 rejected", genai_fc, genai_ec)
    box(X[2], yt, W, H, "3  Validated ARS spec", "typed JSON contract\n(extra = 'forbid')\nCDISC ARS v1.0-aligned", spec_fc, spec_ec)
    box(X[3], yt, W, H, "6  Fact-bound narrative", "LLM cites [[F#.stat]] IDs\narm & category check\nengine renders all digits", genai_fc, genai_ec)
    box(X[0], yb, W, H, "A  ADaM store", "ADSL, ADAE, ADLB, ADVS\nschema & cross-domain\nvalidation (DuckDB)", data_fc, data_ec)
    box(X[1], yb, W, H, "B  FDA OCMQ v4.1", "104 queries: Narrow,\nBroad, Algorithmic\n(MAPP 6025.8)", data_fc, data_ec)
    box(X[2], yb, W, H, "4  Deterministic engine", "six STF-IG displays\nMN 95% CIs, Poisson EAIR,\nOCMQ, eDISH quadrants", det_fc, det_ec)
    box(X[3], yb, W, H, "5  Fingerprinted ARD", "unrounded long-format\nJSON, SHA-256 provenance\nDOCX / HTML + ARD bundle", det_fc, det_ec)

    def arrow(x0, y0, x1, y1, color=INK, lw=1.1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color=color, lw=lw,
                                    shrinkA=0, shrinkB=0))

    ym_t, ym_b = yt + H / 2, yb + H / 2
    for i in range(3):
        if i != 2:   # narrative (6) is fed from the ARD, not from the spec
            arrow(X[i] + W + 0.03, ym_t, X[i + 1] - 0.03, ym_t)
        arrow(X[i] + W + 0.03, ym_b, X[i + 1] - 0.03, ym_b)
    gap_y = (top_lane[0] + bot_lane[0] + bot_lane[1]) / 2
    xc = X[2] + W / 2
    arrow(xc, yt - 0.03, xc, yb + H + 0.03)
    ax.text(xc - 0.1, gap_y, "valid spec\nexecuted", fontsize=6.3, color=GREY, va="center", ha="right", linespacing=1.1)
    xn = X[3] + W / 2
    arrow(xn, yb + H + 0.03, xn, yt - 0.03, color=OI["vermillion"], lw=1.4)
    ax.text(xn + 0.1, gap_y, "numbers only\nfrom ARD", fontsize=6.3, color=OI["vermillion"],
            fontweight="bold", va="center", ha="left", linespacing=1.1)

    save_both(fig, "fig1_architecture_v2")


# ---------------------------------------------------------------------------
# Figure 2a: OCMQ forest plot with aligned n/N table
# ---------------------------------------------------------------------------
def make_fig2a() -> None:
    d = pd.read_csv(VT / "ocmq_official_all_comparisons.csv")
    d = d[d["comparison"] == "Xanomeline High Dose vs Placebo"].copy()
    # Selection rule (stated in caption): any scope with 95% CI excluding 0, plus the two
    # queries that have Algorithmic definitions (shown as case studies).
    algo = sorted(d.loc[d["scope"] == "Algorithmic", "ocmq"].unique())
    signal = set(d.loc[d["rd_ci_low"] > 0, "ocmq"])
    d = d[d["ocmq"].isin(signal | set(algo))].copy()
    for c in ("risk_diff", "rd_ci_low", "rd_ci_high"):
        d[c + "_pp"] = 100 * d[c]
    d["is_algo"] = d["ocmq"].isin(algo)
    fam_max = d.groupby("ocmq")["risk_diff_pp"].max()
    d["fam_max"] = d["ocmq"].map(fam_max)
    d["s_rank"] = d["scope"].map({"Narrow": 0, "Broad": 1, "Algorithmic": 2})
    d = d.sort_values(["is_algo", "fam_max", "ocmq", "s_rank"], ascending=[True, False, True, True])

    # y layout: rows within a family are 1 apart, families separated by a gap
    ys, fam_centres, y, gap, prev, prev_algo = [], [], 0.0, 0.45, None, False
    seg_break = None
    for _, r in d.iterrows():
        if prev is not None and r["ocmq"] != prev:
            y += gap
            if r["is_algo"] and not prev_algo:
                y += 0.7
                seg_break = y - 0.85
        ys.append(y)
        prev, prev_algo = r["ocmq"], r["is_algo"]
        y += 1
    d["y"] = ys
    ymax = y - 1

    N_hd = int(d["N_Xanomeline High Dose"].iloc[0])
    N_pb = int(d["N_Placebo"].iloc[0])
    col = {"Narrow": OI["blue"], "Broad": OI["vermillion"], "Algorithmic": OI["green"]}
    mk = {"Narrow": "s", "Broad": "o", "Algorithmic": "D"}

    h = 0.205 * len(d) + 1.6
    fig = plt.figure(figsize=(DOUBLE, h))
    ax = fig.add_axes([0.20, 0.09, 0.42, 0.84])
    tx = fig.add_axes([0.63, 0.09, 0.37, 0.84], sharey=ax)
    tx.axis("off")

    band = False
    for fam, g in d.groupby("ocmq", sort=False):
        lo_, hi_ = g["y"].min() - 0.5 - gap / 2, g["y"].max() + 0.5 + gap / 2
        if band:
            for a in (ax, tx):
                a.axhspan(lo_, hi_, color=BAND, zorder=0, lw=0)
        band = not band
        fam_centres.append((g["y"].mean(), fam))

    ax.axvline(0, color=GREY, ls="--", lw=0.8, zorder=1)
    for _, r in d.iterrows():
        c = col[r["scope"]]
        excl = r["rd_ci_low"] > 0
        ax.errorbar(r["risk_diff_pp"], r["y"],
                    xerr=[[r["risk_diff_pp"] - r["rd_ci_low_pp"]], [r["rd_ci_high_pp"] - r["risk_diff_pp"]]],
                    fmt=mk[r["scope"]], color=c, mfc=c if excl else "white", mec=c, ms=4.2, mew=1.0,
                    elinewidth=1.0, capsize=1.8, zorder=3)
        k1, k0 = int(r["n_Xanomeline High Dose"]), int(r["n_Placebo"])
        cells = [f"{k1}/{N_hd} ({100 * k1 / N_hd:.1f})", f"{k0}/{N_pb} ({100 * k0 / N_pb:.1f})",
                 f"{r['risk_diff_pp']:.1f} ({r['rd_ci_low_pp']:.1f}, {r['rd_ci_high_pp']:.1f})".replace("-", "\u2212")]
        for xc, t in zip((0.0, 0.33, 0.64), cells):
            tx.text(xc, r["y"], t, va="center", ha="left", fontsize=6.9, color=INK,
                    fontweight="bold" if (xc == 0.64 and excl) else "normal")
        ax.text(-0.012, r["y"], r["scope"], transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=6.6, color=c)

    for yc, fam in fam_centres:
        ax.text(-0.17, yc, fam, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.6)
    if seg_break is not None:
        for a in (ax, tx):
            a.axhline(seg_break, color=GREY, lw=0.6, ls=":")
        ax.text(-0.17, seg_break + 0.15, "Queries with Algorithmic definitions", transform=ax.get_yaxis_transform(),
                ha="right", va="top", fontsize=6.8, style="italic", color=GREY)

    for xc, t in zip((0.0, 0.33, 0.64), (f"High dose\nn/N (%)", f"Placebo\nn/N (%)", "RD, pp\n(95% CI)")):
        tx.text(xc, -1.05, t, va="bottom", ha="left", fontsize=7.2, fontweight="bold")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(ymax + 0.8, -1.2)
    lo_lim = min(-10.0, 5 * math.floor(d["rd_ci_low_pp"].min() / 5))
    hi_lim = 5 * math.ceil(d["rd_ci_high_pp"].max() / 5)
    ax.set_xlim(lo_lim, hi_lim)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace("-", "\u2212")))
    ax.grid(axis="x", ls=":", lw=0.5, color="#BBBBBB", zorder=0)
    ax.set_xlabel("Risk difference, high dose \u2212 placebo (percentage points)")
    handles = [Line2D([0], [0], marker=mk[s], color=col[s], mfc=col[s], ms=4.2, lw=1.0, label=s)
               for s in ("Narrow", "Broad", "Algorithmic")]
    handles.append(Line2D([0], [0], marker="o", color=GREY, mfc="white", ms=4.2, lw=0, label="95% CI includes 0"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.035 * 28 / len(d) - 0.02), ncol=4,
              fontsize=6.8, handlelength=1.6, columnspacing=1.2)

    d[["ocmq", "scope", "n_Xanomeline High Dose", "N_Xanomeline High Dose", "n_Placebo", "N_Placebo",
       "risk_diff", "rd_ci_low", "rd_ci_high"]].to_csv(OUT / "fig2a_forest_rows.csv", index=False)
    NUM["fig2a"] = dict(n_rows=len(d), n_families=d["ocmq"].nunique(), N_hd=N_hd, N_pb=N_pb,
                        n_excl=int((d["rd_ci_low"] > 0).sum()), algo=", ".join(algo))
    save_both(fig, "fig2a_forest_ocmq_v2")


# ---------------------------------------------------------------------------
# Figure 2b: eDISH, pilot + synthetic stress test, via the engine's own function
# ---------------------------------------------------------------------------
QUADS = ["Potential Hy's Law", "Temple's Corollary", "Hyperbilirubinemia", "Normal/Near-normal"]


def _engine_peaks(adsl_path: Path, adlb_path: Path) -> pd.DataFrame:
    from stfig_studio.db.adam_loader import read_adam_file
    from stfig_studio.engine.tables_stfig import edish_subject_peaks, population
    from stfig_studio.spec import ARSModificationSpec

    adsl, adlb = read_adam_file(adsl_path), read_adam_file(adlb_path)
    spec = ARSModificationSpec(template_id="STFIG_EDISH", control_arm="Placebo")
    peaks = edish_subject_peaks(adlb, population(adsl, spec), spec.edish_x_param)
    trt = [c for c in peaks.columns if c.startswith("TRT")][0]
    return peaks.rename(columns={trt: "ARM"})


def _edish_panel(ax, peaks: pd.DataFrame, arms: list[tuple[str, str]]) -> None:
    lo, hi = 0.1, 20.0
    ax.add_patch(patches.Rectangle((3, 2), hi - 3, hi - 2, color="#FBE3D6", lw=0, zorder=0))
    ax.axvline(3, color=GREY, ls="--", lw=0.8, zorder=1)
    ax.axhline(2, color=GREY, ls="--", lw=0.8, zorder=1)
    sty = [(OI["blue"], "o"), (OI["green"], "s"), (OI["vermillion"], "^")]
    for (arm, short), (c, m) in zip(arms, sty):
        s = peaks[peaks["ARM"] == arm]
        ax.scatter(s["X"], s["Y"], s=11, marker=m, facecolor="none", edgecolor=c, linewidth=0.7,
                   zorder=3, label=f"{short} (n={len(s)})")
    q = peaks["QUADRANT"].value_counts().reindex(QUADS, fill_value=0)
    kw = dict(fontsize=6.9, va="top")
    ax.text(3.3, 17.5, f"Potential Hy's Law\nn = {q[QUADS[0]]}", color="#A33A00", fontweight="bold", **kw)
    ax.text(0.115, 17.5, f"Hyperbilirubinemia\nn = {q[QUADS[2]]}", color=INK, **kw)
    ax.text(3.3, 0.125, f"Temple's Corollary\nn = {q[QUADS[1]]}", color=INK, fontsize=6.9, va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2, 3, 5, 10, 20]))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Peak post-baseline ALT or AST (\u00d7 ULN)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.85), fontsize=6.6, handletextpad=0.2,
              borderaxespad=0.3, frameon=False)


def make_fig2b() -> None:
    pilot = _engine_peaks(ROOT / "data/cdisc_pilot/adsl.csv", ROOT / "data/cdisc_pilot/adlb.csv")
    synth = _engine_peaks(ROOT / "data/synthetic/synthetic_adsl_edish.csv",
                          ROOT / "data/synthetic/synthetic_adlb_edish.csv")
    truth = pd.read_csv(ROOT / "data/synthetic/synthetic_edish_truth.csv")
    m = synth.merge(truth[["USUBJID", "TRUE_QUADRANT"]], on="USUBJID", how="outer", indicator=True)
    n_truth = len(truth)
    agree = int(((m["_merge"] == "both") & (m["QUADRANT"] == m["TRUE_QUADRANT"])).sum())

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(DOUBLE, 3.45), sharey=True)
    _edish_panel(a1, pilot, [("Placebo", "Placebo"), ("Xanomeline Low Dose", "Xan. low dose"),
                             ("Xanomeline High Dose", "Xan. high dose")])
    syn_arms = sorted(synth["ARM"].unique(), key=lambda a: (a != "Placebo", "High" in a))
    _edish_panel(a2, synth, [(a, a.replace("StudyDrug_", "Drug, ").replace("High", "high").replace("Low", "low"))
                             for a in syn_arms])
    a1.set_ylabel("Peak post-baseline total bilirubin (\u00d7 ULN)")
    a1.set_title(f"CDISC Pilot 01 safety population (n = {len(pilot)})", loc="left", fontsize=8)
    a2.set_title(f"Synthetic stress test: {agree}/{n_truth} quadrants match ground truth", loc="left", fontsize=8)
    panel_label(a1, "a", x=-0.16, y=1.02)
    panel_label(a2, "b", x=-0.06, y=1.02)
    fig.tight_layout(w_pad=1.2)

    pts = pd.concat([pilot.assign(dataset="CDISC Pilot 01"), synth.assign(dataset="synthetic")])
    pts[["dataset", "USUBJID", "ARM", "X", "Y", "QUADRANT"]].to_csv(OUT / "fig2b_edish_points.csv", index=False)
    NUM["fig2b"] = dict(n_pilot=len(pilot), n_syn=len(synth), agree=agree, n_truth=n_truth,
                        pilot_q=pilot["QUADRANT"].value_counts().reindex(QUADS, fill_value=0).to_dict(),
                        syn_q=synth["QUADRANT"].value_counts().reindex(QUADS, fill_value=0).to_dict())
    save_both(fig, "fig2b_edish_v2")


# ---------------------------------------------------------------------------
# Figure 3: Tier 2 planner accuracy (a) and Tier 2b paraphrase robustness (b)
# ---------------------------------------------------------------------------
def _grouped_bars(ax, x, series, width, figure, panel, groups, label_fs=6.4):
    """series: list of (label, colour, [(k, n), ...]) drawn side by side at each x."""
    m = len(series)
    for j, (lab, colr, kn) in enumerate(series):
        off = (j - (m - 1) / 2) * width
        vals, le, he = zip(*[bar_stats(k, n, figure, panel, g, lab) for (k, n), g in zip(kn, groups)])
        ax.bar(x + off, vals, width=width * 0.94, color=colr, label=lab, zorder=3, lw=0)
        ax.errorbar(x + off, vals, yerr=[le, he], fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.6, zorder=4)
        for xi, v, h in zip(x + off, vals, he):
            ax.text(xi, v + h + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=label_fs, color=INK)


def make_fig3() -> None:
    t2 = pd.read_csv(VT / "table2_nl_to_ars.csv")
    t2b = pd.read_csv(VT / "table2b_paraphrase_robustness.csv")
    s2b = json.loads((VT / "tier2b_summary.json").read_text())

    tiers = ["A: single-parameter", "B: multi-condition/OCMQ", "C: multi-display report", "D: adversarial"]
    xt = ["A\nsingle\nparameter", "B\nmulti-condition\n/ OCMQ", "C\nmulti-display\nreport", "D\nadversarial\n(rejection)"]
    planners = [("Full pipeline (pre-screen + LLM + validators)", "Full pipeline", OI["blue"]),
                ("Ablation: LLM + validators (no pre-screen)", "Ablation: no pre-screen", OI["skyblue"]),
                ("Offline rule-based planner (pre-screen + keywords)", "Offline keyword planner", OI["orange"])]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(DOUBLE, 3.0), gridspec_kw={"width_ratios": [1.25, 1.0]})
    series = []
    for pname, short, c in planners:
        kn = []
        for tr in tiers:
            r = t2[(t2["Planner"] == pname) & (t2["Tier"] == tr)].iloc[0]
            col = "Correct rejection" if tr.startswith("D") else "ARD execution match"
            n = int(r["n"])
            kn.append((k_from_rate(float(r[col]), n, f"T2 {short} {tr}"), n))
        series.append((short, c, kn))
    x = np.arange(len(tiers))
    _grouped_bars(a1, x, series, 0.26, "fig3", "a", tiers)
    # The 95% gate is pre-specified for adversarial rejection only, so draw it over tier D only
    a1.hlines(95, x[-1] - 0.45, x[-1] + 0.45, colors=OI["vermillion"], linestyles=":", lw=1.1, zorder=5)
    a1.text(x[-1] + 0.47, 95, "95%\ngate", fontsize=6.2, color=OI["vermillion"], va="center", ha="left")
    a1.set_xticks(x, xt)
    a1.set_ylim(0, 112)
    a1.set_yticks(range(0, 101, 20))
    a1.set_ylabel("Prompts correct, % (95% Wilson CI)")
    a1.set_title(f"Planner accuracy, n = {int(t2['n'].iloc[0])} prompts per tier", loc="left", fontsize=8)
    a1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=3, fontsize=6.6, columnspacing=0.9,
              handlelength=1.0)
    panel_label(a1, "a", x=-0.13, y=1.15)

    rows = ["A: single-parameter", "B: multi-condition/OCMQ", "C: multi-display report", "D: adversarial"]
    kept = [int(t2b.loc[t2b["Tier"] == r, "Kept (equivalent)"].iloc[0]) for r in rows]
    series_b = []
    for colname, lab, c in [("Correct (original, same items)", "Original wording", "#B3B3B3"),
                            ("Correct (paraphrase)", "LLM paraphrase", OI["blue"])]:
        kn = [(k_from_rate(float(t2b.loc[t2b["Tier"] == r, colname].iloc[0]), n, f"T2b {r} {colname}"), n)
              for r, n in zip(rows, kept)]
        series_b.append((lab, c, kn))
    x2 = np.arange(len(rows))
    _grouped_bars(a2, x2, series_b, 0.36, "fig3", "b", rows)
    a2.set_xticks(x2, [f"{r[0]}\n(n = {n})" for r, n in zip(rows, kept)])
    a2.set_ylim(0, 112)
    a2.set_yticks(range(0, 101, 20))
    a2.set_yticklabels([])
    # exact McNemar from the discordant pairs (A-C pooled), computed here, not typed in
    b, c_ = int(s2b["discordant_paraphrase_worse"]), int(s2b["discordant_paraphrase_better"])
    nd = b + c_
    p_mc = min(1.0, 2 * sum(math.comb(nd, i) for i in range(min(b, c_) + 1)) / 2 ** nd) if nd else 1.0
    a2.set_title(f"Paraphrase robustness; A\u2013C pooled: discordant {b} vs {c_}, exact McNemar p = {p_mc:.2f}",
                 loc="left", fontsize=7.4)
    a2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=2, fontsize=6.6, handlelength=1.0)
    panel_label(a2, "b", x=-0.05, y=1.15)
    fig.tight_layout(w_pad=1.0)
    NUM["fig3"] = dict(n_tier=int(t2["n"].iloc[0]), kept=kept, b=b, c=c_, p=p_mc,
                       pooled_para=s2b["exec_match_AC_paraphrase"], pooled_orig=s2b["exec_match_AC_original_same_items"],
                       n_kept=s2b["n_kept"], n_prompts=s2b["n_prompts"])
    save_both(fig, "fig3_tier2_planner_and_paraphrase_v2")


# ---------------------------------------------------------------------------
# Figure 4: narrative numeric drift (a) and membership-audit sensitivity (b)
# ---------------------------------------------------------------------------
def make_fig4() -> None:
    t3 = pd.read_csv(VT / "table3_narrative_drift.csv")
    t3b = pd.read_csv(VT / "table3b_injection_sensitivity.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(DOUBLE, 2.75), gridspec_kw={"width_ratios": [1.0, 1.35]})

    lab = {"U1": "U1\nunconstrained\n(raw counts)", "U2": "U2\nARD fact sheet,\nno audit", "G": "G\nfact sheet\n+ guard"}
    cols = {"U1": OI["vermillion"], "U2": OI["skyblue"], "G": OI["blue"]}
    keys, vals, le, he, kn = [], [], [], [], []
    for _, r in t3.iterrows():
        key = r["Pipeline"].split(":")[0].strip()
        k, n = int(r["Unmatched numbers"]), int(r["Numbers audited"])
        v, l_, h_ = bar_stats(k, n, "fig4", "a", key, "unmatched numbers")
        keys.append(key); vals.append(v); le.append(l_); he.append(h_); kn.append((k, n))
    x = np.arange(len(keys))
    a1.bar(x, vals, width=0.58, color=[cols[k] for k in keys], zorder=3, lw=0)
    a1.errorbar(x, vals, yerr=[le, he], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2.2, zorder=4)
    for xi, v, h, (k, n) in zip(x, vals, he, kn):
        a1.text(xi, v + h + 0.6, f"{v:.1f}%\n{k:,}/{n:,}", ha="center", va="bottom", fontsize=6.6, color=INK)
    a1.set_xticks(x, [lab[k] for k in keys])
    a1.set_ylim(0, 30)
    a1.set_ylabel("Numbers not matching ARD, % (95% CI)")
    a1.set_title(f"Narrative numeric drift ({int(t3['Narratives'].iloc[0])} contexts)", loc="left", fontsize=8)
    panel_label(a1, "a", x=-0.32, y=1.05)

    pretty = {"last_digit": "Last-digit change", "sign_flip": "Sign flip",
              "relative_10pct": "\u00b110% relative change", "swap": "Value swap"}
    order = ["sign_flip", "last_digit", "relative_10pct", "swap"]
    t3b = t3b.set_index("Injected error").loc[order].reset_index()
    y = np.arange(len(order))[::-1]
    dv, dl, dh, ylab = [], [], [], []
    for _, r in t3b.iterrows():
        k, n = int(r["Detected"]), int(r["Trials"])
        v, l_, h_ = bar_stats(k, n, "fig4", "b", r["Injected error"], "detected")
        dv.append(v); dl.append(l_); dh.append(h_)
        ylab.append(f"{pretty[r['Injected error']]}\n{k}/{n}")
    a2.barh(y, dv, height=0.56, color=[OI["blue"]] * 3 + [OI["vermillion"]], zorder=3, lw=0)
    a2.errorbar(dv, y, xerr=[dl, dh], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2.0, zorder=4)
    for yi, v, h in zip(y, dv, dh):
        txt = f"{v:.0f}%" if v > 0 else "0%: swapped values are valid ARD values,\nso membership cannot flag them (see Fig. 5)"
        a2.text(v + h + 1.5, yi, txt, va="center", ha="left", fontsize=6.6,
                color=INK if v > 0 else OI["vermillion"])
    a2.set_yticks(y, ylab)
    a2.set_xlim(0, 100)
    a2.set_xlabel("Injected errors detected by membership audit, % (95% CI)")
    a2.set_title("Membership-audit sensitivity", loc="left", fontsize=8)
    panel_label(a2, "b", x=-0.3, y=1.05)
    fig.tight_layout(w_pad=1.5)
    NUM["fig4"] = dict(rows=[(k, *kn_) for k, kn_ in zip(keys, kn)],
                       inj={r["Injected error"]: (int(r["Detected"]), int(r["Trials"])) for _, r in t3b.iterrows()})
    save_both(fig, "fig4_tier3_drift_and_sensitivity_v2")


# ---------------------------------------------------------------------------
# Figure 5: Tier 3c swap detection, held-out (a) and development (b)
# ---------------------------------------------------------------------------
def make_fig5() -> None:
    sets = [("heldout", "Held-out contexts", 16, "a"), ("dev", "Development contexts", 24, "b")]
    summ = {}
    for tag, *_ in sets:
        p = VT / f"tier3c_summary_{tag}.json"
        summ[tag] = json.loads(p.read_text()) if p.exists() else {}
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.95), sharey=True)
    methods = [("free text (U2)", "Membership audit", "Membership\naudit"),
               ("free text (U2)", "Proximity audit", "Proximity\naudit"),
               ("bound draft (B)", "Membership audit", "Membership\naudit"),
               ("bound draft (B)", "Bound check", "Bound\ncheck")]
    swaps = [("cross-arm", "Cross-arm swap", OI["blue"]), ("same-arm", "Same-arm swap", OI["vermillion"])]
    NUM["fig5"] = {}
    for ax, (tag, title, n_ctx_default, letter) in zip(axes, sets):
        df = pd.read_csv(VT / f"table3c_swap_detection_{tag}.csv")
        n_ctx = summ[tag].get("n_contexts", n_ctx_default)
        x = np.array([0, 1, 2.35, 3.35])
        series = []
        for st, lab, c in swaps:
            kn = []
            for target, colname, _ in methods:
                r = df[(df["Swap target"] == target) & (df["Swap type"] == st)].iloc[0]
                n = int(r["Trials"])
                kn.append((k_from_rate(float(r[colname]), n, f"3c {tag} {target} {colname} {st}"), n))
            series.append((lab, c, kn))
            NUM["fig5"][(tag, st)] = kn
        _grouped_bars(ax, x, series, 0.38, "fig5", letter, [f"{t} | {m}" for t, m, _ in methods])
        ax.axvline(1.675, color="#BBBBBB", lw=0.6, ls=":")
        ax.set_xticks(x, [m[2] for m in methods])
        for xc, lab in ((0.5, "Free-text narrative (U2)"), (2.85, "Bound draft (B)")):
            ax.text(xc, -0.30, lab, transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=7, style="italic")
        ax.set_ylim(0, 112)
        ax.set_yticks(range(0, 101, 20))
        ax.set_title(f"{title} (n = {n_ctx})", loc="left", fontsize=8)
        panel_label(ax, letter, x=-0.2 if letter == "a" else -0.05, y=1.1)
    axes[0].set_ylabel("Swapped values detected, % (95% CI)")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.1), ncol=2, fontsize=6.8, handlelength=1.0)
    fig.tight_layout(w_pad=1.0)
    save_both(fig, "fig5_tier3c_swap_detection_v2")


# ---------------------------------------------------------------------------
# Captions with numbers filled from the plotted data
# ---------------------------------------------------------------------------
def write_captions() -> None:
    f2a, f2b, f3, f4 = NUM["fig2a"], NUM["fig2b"], NUM["fig3"], NUM["fig4"]
    pq, sq = f2b["pilot_q"], f2b["syn_q"]
    u1 = next(r for r in f4["rows"] if r[0] == "U1")
    inj = f4["inj"]
    txt = f"""# TIRS v2 figure captions (generated by regenerate_tirs_figures_v2.py)

**Figure 1.** Two-plane architecture. The GenAI plane (orange) turns a reviewer request into a candidate
CDISC ARS specification and, after execution, writes narrative text that cites fact IDs; it performs no
arithmetic. A specification reaches the deterministic engine only after Pydantic and semantic validation.
The engine (green) computes every statistic from ADaM data and the FDA OCMQ v4.1 dictionary and stores
results in an unrounded, SHA-256-fingerprinted ARD. Numbers enter the narrative only from the ARD (red arrow).

**Figure 2.** (a) Risk differences (Miettinen-Nurminen 95% CI), Xanomeline high dose (N = {f2a['N_hd']}) minus
placebo (N = {f2a['N_pb']}), CDISC Pilot 01. Shown: OCMQs with any scope whose CI excludes 0, plus the
queries that have Algorithmic definitions ({f2a['algo']}); {f2a['n_rows']} rows from {f2a['n_families']} queries.
Filled markers and bold RDs: CI excludes 0 ({f2a['n_excl']} rows). (b) eDISH from the engine's
`edish_subject_peaks` (post-baseline peaks, safety population; thresholds ALT/AST >= 3x ULN, bilirubin >= 2x ULN).
Pilot (n = {f2b['n_pilot']}): Potential Hy's Law {pq["Potential Hy's Law"]}, Temple's Corollary {pq["Temple's Corollary"]},
hyperbilirubinemia {pq['Hyperbilirubinemia']}. Synthetic stress test (n = {f2b['n_syn']}): {f2b['agree']}/{f2b['n_truth']}
subjects assigned to their ground-truth quadrant (Potential Hy's Law {sq["Potential Hy's Law"]}, Temple's Corollary
{sq["Temple's Corollary"]}, hyperbilirubinemia {sq['Hyperbilirubinemia']}).

**Figure 3.** (a) Natural-language-to-ARS planner, n = {f3['n_tier']} prompts per tier: ARD execution match
(tiers A-C) and correct rejection (tier D). Dotted line: pre-specified 95% gate for adversarial rejection.
(b) Same planner on LLM paraphrases judged meaning-equivalent ({f3['n_kept']}/{f3['n_prompts']} prompts kept)
versus the original wording of the same items. Pooled A-C: {pct(f3['pooled_para'], 1)} vs {pct(f3['pooled_orig'], 1)};
discordant pairs {f3['b']} vs {f3['c']}, exact McNemar p = {f3['p']:.2f}. Error bars: 95% Wilson intervals.

**Figure 4.** (a) Share of numbers in generated narratives that do not match any ARD value: unconstrained LLM
computing from raw counts (U1, {u1[1]:,}/{u1[2]:,}) versus ARD fact sheet without (U2) and with (G) the
narrative guard. (b) Detection of injected numeric errors by the membership audit. Swaps ({inj['swap'][0]}/{inj['swap'][1]})
replace a number with another valid ARD value and are not detectable by membership by construction; Figure 5
evaluates detectors designed for them. Error bars: 95% Wilson intervals.

**Figure 5.** Detection of swapped values by detector and draft type, held-out (a) and development (b)
contexts. Free-text narratives (U2) are checked by the membership and proximity audits; bound drafts (B), in
which the LLM cites fact IDs, by the membership audit and the arm/category bound check. Cross-arm: value moved
to another treatment arm; same-arm: value moved to another category within the arm. Error bars: 95% Wilson
intervals; trial counts per bar are in `bar_source_data.csv`.
"""
    (OUT / "CAPTIONS.md").write_text(txt, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (make_fig1, make_fig2a, make_fig2b, make_fig3, make_fig4, make_fig5):
        f()
    pd.DataFrame(BAR_ROWS).to_csv(OUT / "bar_source_data.csv", index=False)
    write_captions()
    print(f"Wrote 6 figures (PNG 600 dpi + PDF), {len(BAR_ROWS)} bar rows and CAPTIONS.md to {OUT}")


if __name__ == "__main__":
    main()
