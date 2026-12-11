"""Forest plots and eDISH Hy's Law quadrant displays.

Interactive versions use Plotly (studio / HTML report); static 300-DPI
versions use matplotlib (DOCX report / manuscript).  Figures only *plot*
numbers already present in a ``DisplayResult`` (no computation here beyond
axis transforms).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SCOPE_COLORS = {"Narrow": "#1f4e79", "Broad": "#c55a11", "Algorithmic": "#548235"}
QUAD_COLORS = {"Potential Hy's Law": "#c00000", "Temple's Corollary": "#ed7d31",
               "Hyperbilirubinemia": "#7030a0", "Normal/Near-normal": "#7f7f7f"}


def _forest_rows(plot: pd.DataFrame, comparison: str | None) -> pd.DataFrame:
    df = plot.copy()
    if comparison is None:
        comparison = df["comparison"].iloc[0]
    df = df[df["comparison"] == comparison].copy()
    order = {"Narrow": 0, "Broad": 1, "Algorithmic": 2}
    df["_o"] = df["scope"].map(order)
    df = df.sort_values(["ocmq", "_o"], ascending=[False, False]).reset_index(drop=True)
    df["label"] = df["ocmq"] + " [" + df["scope"] + "]"
    return df


def forest_plotly(plot: pd.DataFrame, comparison: str | None = None, scopes: list[str] | None = None):
    import plotly.graph_objects as go
    df = _forest_rows(plot, comparison)
    if scopes:
        df = df[df["scope"].isin(scopes)]
    fig = go.Figure()
    for scope, sub in df.groupby("scope", sort=False):
        fig.add_trace(go.Scatter(
            x=100 * sub["risk_diff"], y=sub["label"], mode="markers", name=scope,
            marker=dict(color=SCOPE_COLORS.get(scope, "black"), size=9, symbol="square"),
            error_x=dict(type="data", symmetric=False, array=100 * (sub["rd_ci_high"] - sub["risk_diff"]),
                         arrayminus=100 * (sub["risk_diff"] - sub["rd_ci_low"]), thickness=1.5),
            hovertemplate="%{y}<br>RD %{x:.1f} pp<extra></extra>"))
    fig.add_vline(x=0, line_dash="dash", line_color="black")
    cmp = df["comparison"].iloc[0] if len(df) else ""
    fig.update_layout(title=f"Risk difference (percentage points), {cmp}; Miettinen-Nurminen 95% CI",
                      xaxis_title="Risk difference (%)", yaxis_title=None, height=max(350, 28 * len(df) + 120),
                      template="simple_white", legend_title="OCMQ scope")
    return fig


def forest_png(plot: pd.DataFrame, path: str | Path, comparison: str | None = None, dpi: int = 300) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = _forest_rows(plot, comparison)
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(df) + 1.4))
    y = np.arange(len(df))
    for scope in df["scope"].unique():
        m = df["scope"] == scope
        ax.errorbar(100 * df.loc[m, "risk_diff"], y[m.values],
                    xerr=[100 * (df.loc[m, "risk_diff"] - df.loc[m, "rd_ci_low"]),
                          100 * (df.loc[m, "rd_ci_high"] - df.loc[m, "risk_diff"])],
                    fmt="s", color=SCOPE_COLORS.get(scope, "k"), ms=4, lw=1.1, capsize=2, label=scope)
    ax.axvline(0, color="k", ls="--", lw=0.8)
    ax.set_yticks(y, df["label"], fontsize=7)
    ax.set_xlabel("Risk difference (percentage points), MN 95% CI")
    ax.set_title(df["comparison"].iloc[0], fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def edish_plotly(peaks: pd.DataFrame):
    import plotly.graph_objects as go
    fig = go.Figure()
    for arm, sub in peaks.groupby("TRT01A"):
        fig.add_trace(go.Scatter(x=sub["X"], y=sub["Y"], mode="markers", name=arm, text=sub["USUBJID"],
                                 hovertemplate="%{text}<br>x=%{x:.2f} xULN<br>bili=%{y:.2f} xULN<extra>" + arm + "</extra>",
                                 marker=dict(size=7, opacity=0.75)))
    fig.add_vline(x=3, line_dash="dash", line_color="grey")
    fig.add_hline(y=2, line_dash="dash", line_color="grey")
    fig.update_xaxes(type="log", title="Peak ALT/AST (x ULN)")
    fig.update_yaxes(type="log", title="Peak total bilirubin (x ULN)")
    for txt, x, y in (("Potential Hy's Law", 3.3, 2.2), ("Temple's Corollary", 3.3, 0.12),
                      ("Hyperbilirubinemia", 0.12, 2.2)):
        fig.add_annotation(x=np.log10(x), y=np.log10(y), text=txt, showarrow=False, xanchor="left", font=dict(size=10))
    fig.update_layout(title="eDISH: peak post-baseline values", template="simple_white", height=520)
    return fig


def edish_png(peaks: pd.DataFrame, path: str | Path, dpi: int = 300) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    markers = ["o", "^", "s", "D"]
    for i, (arm, sub) in enumerate(peaks.groupby("TRT01A")):
        ax.scatter(sub["X"], sub["Y"], s=14, alpha=0.7, marker=markers[i % 4], label=f"{arm} (n={len(sub)})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axvline(3, color="grey", ls="--", lw=0.8)
    ax.axhline(2, color="grey", ls="--", lw=0.8)
    lo = min(0.1, float(np.nanmin(peaks[["X", "Y"]].values)) * 0.8) if len(peaks) else 0.1
    hi = max(20.0, float(np.nanmax(peaks[["X", "Y"]].values)) * 1.2) if len(peaks) else 20
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.text(3.3, hi * 0.6, "Potential\nHy's Law", fontsize=7, color=QUAD_COLORS["Potential Hy's Law"])
    ax.text(3.3, lo * 1.3, "Temple's Corollary", fontsize=7, color=QUAD_COLORS["Temple's Corollary"])
    ax.text(lo * 1.3, hi * 0.6, "Hyperbilirubinemia", fontsize=7, color=QUAD_COLORS["Hyperbilirubinemia"])
    ax.set_xlabel("Peak ALT or AST (x ULN)")
    ax.set_ylabel("Peak total bilirubin (x ULN)")
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path
