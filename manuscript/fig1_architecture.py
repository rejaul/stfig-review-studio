"""Figure 1: system architecture (300 DPI) -> manuscript/validation_tables/fig1_architecture.png"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent / "validation_tables" / "fig1_architecture.png"
BOX = {
    "nl": (0.02, 0.62, "Reviewer NL request", "#fde9d9"),
    "plan": (0.27, 0.62, "nl_to_ars\npre-screen + LLM planner\n+ Pydantic + semantic checks", "#fbe5d6"),
    "spec": (0.55, 0.62, "ARS specification\n(validated JSON)", "#fff2cc"),
    "adam": (0.02, 0.22, "ADaM (ADSL/ADAE/ADLB)\nvalidator + DuckDB", "#deebf7"),
    "ocmq": (0.27, 0.22, "OCMQ v4.1 dictionary\nNarrow/Broad/Algorithmic", "#deebf7"),
    "eng": (0.55, 0.22, "Deterministic engine\nMN CIs, EAIR, OCMQ,\neDISH (Zero-LLM-Math)", "#e2f0d9"),
    "ard": (0.80, 0.22, "CDISC ARD JSON\n(unrounded, fingerprinted)", "#e2f0d9"),
    "guard": (0.80, 0.62, "bound_narrative\nLLM cites fact IDs\nengine renders numbers\narm/category check -> template", "#fbe5d6"),
    "rep": (0.80, 0.90, "Studio / DOCX / HTML\n+ ARD audit appendix", "#ededed"),
}
fig, ax = plt.subplots(figsize=(10, 4.8))
ax.set_axis_off()
W, H = 0.18, 0.16
for k, (x, y, t, c) in BOX.items():
    ax.add_patch(FancyBboxPatch((x, y), W, H if k != "rep" else 0.09, boxstyle="round,pad=0.01", fc=c, ec="#444", lw=0.8))
    ax.text(x + W / 2, y + (H if k != "rep" else 0.09) / 2, t, ha="center", va="center", fontsize=7.5)


def arrow(a, b, lab=""):
    (x1, y1, *_), (x2, y2, *_) = BOX[a], BOX[b]
    h1 = H if a != "rep" else 0.09
    h2 = H if b != "rep" else 0.09
    if abs(y1 - y2) < 1e-6:  # horizontal: right edge -> left edge
        start, end = (x1 + W, y1 + h1 / 2), (x2, y2 + h2 / 2)
    elif y2 > y1:  # upward: top edge -> bottom edge
        start, end = (x1 + W / 2, y1 + h1), (x2 + W / 2, y2)
    else:  # downward
        start, end = (x1 + W / 2, y1), (x2 + W / 2, y2 + h2)
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10, shrinkA=2, shrinkB=2, color="#333", lw=0.9))
    if lab:
        ax.text((start[0] + end[0]) / 2 + (0.07 if abs(y1 - y2) > 1e-6 else 0), (start[1] + end[1]) / 2 + 0.02,
                lab, fontsize=6.5, ha="center", color="#7f0000")


arrow("nl", "plan")
arrow("plan", "spec", "reject if invalid")
arrow("spec", "eng")
arrow("adam", "ocmq")
arrow("ocmq", "eng")
arrow("eng", "ard")
arrow("ard", "guard", "numbers only from ARD")
arrow("guard", "rep")
ax.text(0.5, 0.02, "GenAI (orange) can only propose specifications or cite ARD values; all statistics come from the deterministic engine (green).",
        ha="center", fontsize=7.5, style="italic")
fig.tight_layout()
fig.savefig(OUT, dpi=300)
print(OUT)
