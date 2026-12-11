Paper 3 - TIRS submission package
==================================
Executable Regulatory Safety Reporting: Combining CDISC ADaM, FDA OCMQ v4.1, and
Guardrailed Generative AI for Standard Safety Tables and Figures

Files
-----
Paper3_TIRS.tex          Springer Nature submission source (\documentclass[sn-vancouver]{sn-jnl}).
Paper3_standalone.tex    Same content on the standard `article` class; compiles anywhere.
Paper3_standalone.pdf    PDF compiled from Paper3_standalone.tex (12 pages).
Paper3_standalone.log    Full TeX log of that compile.
fig1_architecture.png, fig2a_forest_ocmq_narrow_broad.png, fig2b_edish_pilot.png,
fig_tier2_nl_to_ars.png, fig_tier3_narrative_drift.png, fig_tier3c_swap_detection_heldout.png
                         Figures 1-5 (Figure 2 has panels a and b), referenced by filename.
build_latex.py           Regenerates both .tex files from manuscript/paper3_draft.md (pandoc 3.x).

Both .tex files carry a self-contained thebibliography (11 references, all cited; DOIs checked
against CrossRef; FDA document versions/dates checked against the FDA pages). No .bib needed.

Compiling on Overleaf
---------------------
Option A - journal layout
  1. New Project -> Templates -> search "Springer Nature"; create a project from that template
     (it supplies sn-jnl.cls and the Springer support files).
  2. Upload Paper3_TIRS.tex and the six .png files into that project.
  3. Menu -> Main document -> Paper3_TIRS.tex. Compile with pdfLaTeX.
Option B - generic layout
  1. New Project -> Upload Project -> this zip.
  2. Menu -> Main document -> Paper3_standalone.tex. Compile with pdfLaTeX.

Verified by compiling
---------------------
Paper3_standalone.tex: Tectonic 0.17.0 (XeTeX engine) on the WSL host, exit code 0,
12 pages, 0 overfull boxes, 0 undefined references/citations; 26 underfull-box warnings,
all from ragged-right table cells (cosmetic). Log included.
Paper3_TIRS.tex: NOT compiled - sn-jnl.cls is not in the Tectonic bundle (exit 1,
"File `sn-jnl.cls' not found"). It shares the body, preamble guards and bibliography with
the standalone file; the class-specific front matter (\author*, \affil*, \abstract, \keywords,
\backmatter, \bmhead) follows the Springer template. Compile it on Overleaf (Option A).

Before submission - placeholders to replace
-------------------------------------------
- Co-authors and affiliations (comment marks where to add them in Paper3_TIRS.tex).
- Funding and Competing-interests statements (marked PLACEHOLDER).
- The "DO NOT SHARE" watermark (draftwatermark block in the preamble) - remove for submission.
- TIRS word/abstract limits: abstract is 227 words; main text about 3,600 words plus tables.
