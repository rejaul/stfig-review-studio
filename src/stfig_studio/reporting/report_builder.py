"""Compose reviewer-ready DOCX / HTML safety reports with an embedded ARS/ARD JSON audit bundle.

Each report contains, per display: title, formatted table (rendered from the ARD-derived
``DisplayResult.table``), optional 300-DPI figure (forest / eDISH), footnotes, and an audited
narrative (only narratives that passed ``audit_narrative_against_ard`` are accepted).  The appendix
holds the exact ARS specification and the full ARD JSON for every display, plus SHA-256
fingerprints of the input datasets, so every number can be regenerated.
"""
from __future__ import annotations

import base64
import datetime as _dt
import hashlib
import html
import io
import json
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from stfig_studio import __version__
from stfig_studio.engine.figures_stfig import edish_png, forest_png
from stfig_studio.engine.tables_stfig import DisplayResult
from stfig_studio.genai.narrative_guard import audit_narrative_against_ard, guarded_narrative, template_narrative


class UnverifiedNarrativeError(ValueError):
    pass


@dataclass
class ReportSection:
    result: DisplayResult
    narrative: str | None = None
    narrative_source: str = "none"  # "llm-guarded" | "template" | "user" | "none"
    figure_png: bytes | None = None


@dataclass
class SafetyReport:
    title: str
    sections: list[ReportSection] = field(default_factory=list)
    study: str = ""
    author: str = "stfig-review-studio"
    generated_at: str = field(default_factory=lambda: _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%d %H:%M UTC"))

    def audit_bundle(self) -> dict:
        return {
            "report_title": self.title,
            "engine": f"stfig_studio {__version__}",
            "generated_at": self.generated_at,
            "displays": [{
                "display_id": s.result.display_id,
                "title": s.result.title,
                "narrative_source": s.narrative_source,
                "narrative_sha256": hashlib.sha256((s.narrative or "").encode()).hexdigest(),
                "ard": s.result.ard.to_dict(),
            } for s in self.sections],
        }

    def audit_json(self) -> str:
        return json.dumps(self.audit_bundle(), indent=2, sort_keys=True, ensure_ascii=False)


def _figure_for(result: DisplayResult) -> bytes | None:
    if result.plot_data is None or len(result.plot_data) == 0:
        return None
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "fig.png"
        if result.display_id == "STFIG_FOREST":
            forest_png(result.plot_data, p)
        elif result.display_id == "STFIG_EDISH":
            edish_png(result.plot_data, p)
        else:
            return None
        return p.read_bytes()


def build_section(result: DisplayResult, narrative: str | None = None,
                  llm: Callable[[str, str], str] | None = None, with_figure: bool = True,
                  auto_narrative: bool = True, narrative_mode: str = "bound") -> ReportSection:
    """Create a section; any supplied narrative must pass the zero-drift audit.

    ``narrative_mode`` (LLM narratives only): "bound" (default; LLM cites ARD facts by ID, engine renders numbers,
    arm attribution checked) or "audited" (free text + membership audit/repair)."""
    src = "none"
    if narrative is not None:
        audit = audit_narrative_against_ard(narrative, result.ard)
        if not audit.passed:
            raise UnverifiedNarrativeError(f"Narrative numbers not in ARD: {audit.unmatched_numbers}")
        src = "user"
    elif llm is not None and narrative_mode == "bound":
        from stfig_studio.genai.bound_narrative import bound_narrative
        b = bound_narrative(result.ard, llm, title=result.title)
        narrative, src = b.text, ("template" if b.used_fallback else "llm-fact-bound")
    elif llm is not None:
        g = guarded_narrative(result.ard, llm, title=result.title)
        narrative, src = g.text, ("template" if g.used_fallback else "llm-guarded")
    elif auto_narrative:
        narrative, src = template_narrative(result.ard, result.title, max_facts=8), "template"
    fig = _figure_for(result) if with_figure else None
    return ReportSection(result, narrative, src, fig)


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------
def to_docx(report: SafetyReport, path: str | Path | None = None) -> bytes:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(10)
    doc.add_heading(report.title, level=0)
    meta = doc.add_paragraph()
    meta.add_run(f"{report.study + ' | ' if report.study else ''}Generated {report.generated_at} by stfig_studio {__version__}. ").italic = True
    meta.add_run("All statistics computed by the deterministic engine; narratives audited against the ARD (0% numeric drift gate).").italic = True
    for i, s in enumerate(report.sections, 1):
        doc.add_heading(f"{i}. {s.result.title}", level=1)
        tab = s.result.table.fillna("")
        t = doc.add_table(rows=1, cols=len(tab.columns))
        t.style = "Light Grid Accent 1"
        for j, c in enumerate(tab.columns):
            cell = t.rows[0].cells[j]
            cell.text = str(c)
            for r in cell.paragraphs[0].runs:
                r.bold = True
                r.font.size = Pt(8)
        for _, row in tab.iterrows():
            cells = t.add_row().cells
            for j, v in enumerate(row):
                cells[j].text = str(v)
                for r in cells[j].paragraphs[0].runs:
                    r.font.size = Pt(8)
        for fn in s.result.footnotes:
            p = doc.add_paragraph(fn)
            p.runs[0].font.size = Pt(7.5)
        if s.figure_png:
            doc.add_picture(io.BytesIO(s.figure_png), width=Inches(6.0))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        if s.narrative:
            p = doc.add_paragraph()
            p.add_run(f"Reviewer narrative ({s.narrative_source}, audited): ").bold = True
            p.add_run(s.narrative)
    doc.add_page_break()
    doc.add_heading("Appendix A. Reproducibility bundle (ARS specifications and ARD JSON)", level=1)
    doc.add_paragraph("The JSON below is the complete Analysis Results Dataset for every display; it is also "
                      "embedded verbatim in the HTML export. SHA-256 of this bundle: "
                      + hashlib.sha256(report.audit_json().encode()).hexdigest())
    for s in report.sections:
        doc.add_heading(f"{s.result.display_id}: analysis specification", level=2)
        p = doc.add_paragraph(json.dumps(s.result.ard.spec, indent=1, sort_keys=True))
        p.runs[0].font.name = "Consolas"
        p.runs[0].font.size = Pt(7)
        doc.add_paragraph(f"Input fingerprints: {json.dumps(s.result.ard.inputs, sort_keys=True)}").runs[0].font.size = Pt(7)
        p = doc.add_paragraph(json.dumps(s.result.ard.records, sort_keys=True))
        p.runs[0].font.name = "Consolas"
        p.runs[0].font.size = Pt(6)
    buf = io.BytesIO()
    doc.save(buf)
    data = buf.getvalue()
    if path:
        Path(path).write_bytes(data)
    return data


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
_CSS = """body{font-family:Segoe UI,Arial,sans-serif;max-width:1100px;margin:2em auto;color:#222;font-size:14px}
h1{color:#1f4e79}h2{color:#1f4e79;border-bottom:1px solid #ccc;padding-bottom:4px}
table{border-collapse:collapse;font-size:12px;margin:8px 0}th,td{border:1px solid #bbb;padding:3px 6px;text-align:left}
th{background:#dde7f2}.foot{font-size:11px;color:#555}.narr{background:#f4f8f2;border-left:4px solid #548235;padding:8px}
pre{background:#f6f6f6;font-size:10px;overflow-x:auto;padding:8px}.meta{font-style:italic;color:#555}"""


def to_html(report: SafetyReport, path: str | Path | None = None, interactive: bool = True) -> str:
    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(report.title)}</title><style>{_CSS}</style>"]
    if interactive:
        parts.append("<script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script>")
    parts.append(f"</head><body><h1>{html.escape(report.title)}</h1><p class='meta'>"
                 f"{html.escape(report.study + ' | ' if report.study else '')}Generated {report.generated_at} by stfig_studio {__version__}. "
                 "All statistics computed deterministically; narratives audited against the ARD.</p>")
    for i, s in enumerate(report.sections, 1):
        parts.append(f"<h2>{i}. {html.escape(s.result.title)}</h2>")
        parts.append(s.result.table.fillna("").to_html(index=False, escape=True, border=0))
        parts.append("".join(f"<div class='foot'>{html.escape(f)}</div>" for f in s.result.footnotes))
        if s.figure_png:
            b64 = base64.b64encode(s.figure_png).decode()
            parts.append(f"<p><img alt='{html.escape(s.result.display_id)}' style='max-width:100%' src='data:image/png;base64,{b64}'/></p>")
        if interactive and s.result.plot_data is not None and s.result.display_id in ("STFIG_FOREST", "STFIG_EDISH"):
            from stfig_studio.engine.figures_stfig import edish_plotly, forest_plotly
            fig = forest_plotly(s.result.plot_data) if s.result.display_id == "STFIG_FOREST" else edish_plotly(s.result.plot_data)
            parts.append(fig.to_html(full_html=False, include_plotlyjs=False))
        if s.narrative:
            parts.append(f"<div class='narr'><b>Reviewer narrative ({html.escape(s.narrative_source)}, audited):</b> "
                         f"{html.escape(s.narrative)}</div>")
    bundle = report.audit_json()
    safe_bundle = bundle.replace("</", "<\\/")
    parts.append("<h2>Appendix A. Reproducibility bundle (ARS/ARD JSON)</h2>"
                 f"<p>SHA-256: {hashlib.sha256(bundle.encode()).hexdigest()}</p>"
                 f"<script type='application/json' id='ard-bundle'>{safe_bundle}</script>"
                 f"<details><summary>Show JSON</summary><pre>{html.escape(bundle)}</pre></details></body></html>")
    out = "".join(parts)
    if path:
        Path(path).write_text(out, encoding="utf-8")
    return out


def extract_bundle_from_html(html_text: str) -> dict:
    import re
    m = re.search(r"<script type='application/json' id='ard-bundle'>(.*?)</script>", html_text, flags=re.S)
    if not m:
        raise ValueError("No ARD bundle in HTML")
    return json.loads(m.group(1).replace("<\\/", "</"))
