"""Zero-numeric-drift narrative guard.

Every number appearing in generated safety text must equal a value in the
computed ARD *at the precision it is displayed* (e.g. "66.7" must equal
round(100 * 0.6667, 1)).  Narratives failing the audit are sent back to the
LLM with the offending numbers (repair loop); if repair fails, a deterministic
template narrative rendered directly from the ARD is used.  The guarded
pipeline therefore cannot emit an unmatched number.

Limitation (by design, measured in Tier 3): the audit checks numeric
*membership*, not attribution - a correct number attached to the wrong arm
passes if that number exists elsewhere in the ARD.
"""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

LLMCallable = Callable[[str, str], str]
_SKIP_KEYS = {"input_fingerprints", "engine", "ard_version", "analysis_spec"}
_NUM_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
_MINUS = "-\u2212\u2013"


class NarrativeAuditResult(BaseModel):
    passed: bool
    unmatched_numbers: list[float]
    drift_rate: float
    n_numbers: int = 0
    numbers: list[float] = []


@dataclass
class NumberToken:
    value: float
    decimals: int
    start: int
    end: int
    text: str


def extract_numbers(text: str) -> list[NumberToken]:
    out = []
    for m in _NUM_RE.finditer(text):
        s, e = m.start(), m.end()
        prev = text[s - 1] if s > 0 else " "
        if prev.isalnum() or prev in "_." or (e < len(text) and (text[e].isalpha() and text[e] not in "x%")) \
                or (e < len(text) - 1 and text[e] == "." and text[e + 1].isdigit()):
            continue  # part of an identifier / word (e.g. "TRT01A", "C3", "v4")
        raw = m.group(0).replace(",", "")
        val = float(raw)
        dec = len(raw.split(".")[1]) if "." in raw else 0
        if prev in _MINUS:
            before = text[s - 2] if s > 1 else " "
            if not (before.isalnum() or before in ")%"):
                val, s = -val, s - 1
        out.append(NumberToken(val, dec, s, e, text[s:e]))
    return out


def _collect_ard_numbers(obj: Any, acc: set[float], key: str | None = None) -> None:
    if key in _SKIP_KEYS:
        return
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        v = float(obj)
        if math.isfinite(v):
            acc.add(v)
            acc.add(v * 100.0)
    elif isinstance(obj, str):
        for t in extract_numbers(obj):
            acc.add(abs(t.value))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _collect_ard_numbers(v, acc, k)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_ard_numbers(v, acc, key)


def ard_numbers(ard: Any) -> set[float]:
    if hasattr(ard, "to_dict"):
        ard = ard.to_dict()
    acc: set[float] = set()
    _collect_ard_numbers(ard, acc)
    return acc


def _matches(tok: NumberToken, refs: Iterable[float], tol: float | None, allow_unsigned: bool) -> bool:
    for r in refs:
        cands = (r, abs(r)) if allow_unsigned else (r,)
        for c in cands:
            if tol is not None:
                if abs(tok.value - c) <= tol or abs(abs(tok.value) - c) <= tol and allow_unsigned:
                    return True
            elif float(f"{c:.{tok.decimals}f}") == tok.value or (allow_unsigned and float(f"{c:.{tok.decimals}f}") == abs(tok.value)):
                return True
    return False


def audit_narrative_against_ard(narrative: str, ard: Any, tol: float | None = None,
                                allow_unsigned: bool = False) -> NarrativeAuditResult:
    """Audit every number in ``narrative`` against ``ard`` (dict, ARD object, or nested JSON).

    Default matching is precision-aware: a token shown with d decimals must equal an ARD value
    (or 100 x value, for percentages) rounded to d decimals.  Passing ``tol`` switches to
    absolute-tolerance matching (legacy behaviour).
    """
    refs = ard_numbers(ard)
    toks = extract_numbers(narrative)
    if not toks:
        return NarrativeAuditResult(passed=True, unmatched_numbers=[], drift_rate=0.0, n_numbers=0)
    unmatched = [t.value for t in toks if not _matches(t, refs, tol, allow_unsigned)]
    return NarrativeAuditResult(passed=not unmatched, unmatched_numbers=unmatched,
                                drift_rate=len(unmatched) / len(toks), n_numbers=len(toks),
                                numbers=[t.value for t in toks])


# ---------------------------------------------------------------------------
# ARD fact sheet + deterministic template narrative
# ---------------------------------------------------------------------------
CATEGORY_LABELS = {"ANY": "any TEAE", "SER": "a serious TEAE", "REL": "a drug-related TEAE", "SEV": "a severe TEAE",
                   "DISC": "a TEAE leading to drug withdrawal", "DTH": "a TEAE leading to death"}


def _f1(x: float) -> str:
    return f"{x:.1f}"


def ard_facts(ard: Any) -> list[str]:
    """Human-readable fact sheet whose numbers are exactly the ARD values at display precision."""
    d = ard.to_dict() if hasattr(ard, "to_dict") else ard
    recs = d.get("results", [])
    conf = next((r["stat"] for r in recs if r["stat_name"] == "conf_level"), 0.95)
    ci_lab = f"{100 * conf:.0f}% CI"
    facts: list[str] = []
    groups: dict[tuple, dict] = {}
    order: list[tuple] = []
    for r in recs:
        if r["analysis_id"] in ("ALPHA", "TEAE_WINDOW"):
            continue
        key = (r["analysis_id"], r["variable"], r["variable_level"], r["group2"], r["group2_level"], r["group1"], r["group1_level"])
        if key not in groups:
            groups[key] = {}
            order.append(key)
        groups[key][r["stat_name"]] = r["stat"]
    for key in order:
        aid, var, lev, g2, g2l, g1, g1l = key
        s = groups[key]
        label = CATEGORY_LABELS.get(str(lev), str(lev) if lev is not None else var)
        scope = f" [{g2}={g2l}]" if g2 else ""
        if aid == "BIGN" or aid == "EDISH_BIGN":
            facts.append(f"{g1l}: N = {s['N']}" + (" subjects with liver tests" if aid == "EDISH_BIGN" else " subjects"))
        elif {"n", "N", "p"} <= s.keys():
            if s["N"]:
                facts.append(f"{aid}{scope} | {label} | {g1l}: {s['n']} of {s['N']} ({_f1(100 * s['p'])}%)")
        elif "risk_diff" in s:
            facts.append(f"{aid}{scope} | {label} | {g1l}: risk difference {_f1(100 * s['risk_diff'])} percentage points "
                         f"({ci_lab} {_f1(100 * s['rd_ci_low'])} to {_f1(100 * s['rd_ci_high'])})")
        elif "eair" in s:
            facts.append(f"{aid} | {label} | {g1l}: EAIR {_f1(s['eair'])} per 100 person-years "
                         f"({ci_lab} {_f1(s['eair_ci_low'])} to {_f1(s['eair_ci_high'])}); {s['n_events']} subjects with event")
        elif "mean" in s:
            facts.append(f"{aid} | {var} | {g1l}: mean {_f1(s['mean'])} (SD {s['sd']:.2f}), median {_f1(s['median'])}, "
                         f"range {s['min']:.0f} to {s['max']:.0f}")
    return facts


def template_narrative(ard: Any, title: str = "", max_facts: int = 12) -> str:
    facts = ard_facts(ard)
    head = f"{title}. " if title else ""
    return head + "Key results (deterministic rendering from the ARD): " + "; ".join(facts[:max_facts]) + "."


# ---------------------------------------------------------------------------
# Guarded generation with repair loop
# ---------------------------------------------------------------------------
NARRATIVE_SYSTEM = (
    "You draft concise regulatory safety review narratives (3-5 sentences) for an FDA clinical reviewer. "
    "Use ONLY numbers that appear verbatim in the FACT SHEET, copied exactly as written (same rounding, same sign). "
    "Never calculate, round differently, add, or infer any new number (no totals, no differences you compute, no ratios). "
    "Do not mention record identifiers. Neutral tone; do not draw causal or regulatory conclusions.")


@dataclass
class GuardedNarrative:
    text: str
    audit: NarrativeAuditResult
    attempts: int
    used_fallback: bool
    history: list[dict] = field(default_factory=list)


def guarded_narrative(ard: Any, llm: LLMCallable, title: str = "", max_repairs: int = 2,
                      max_facts: int = 40) -> GuardedNarrative:
    facts = ard_facts(ard)[:max_facts]
    user = f"DISPLAY: {title}\nFACT SHEET:\n- " + "\n- ".join(facts) + "\n\nWrite the narrative."
    history = []
    text = llm(NARRATIVE_SYSTEM, user)
    audit = audit_narrative_against_ard(text, ard)
    history.append({"attempt": 1, "text": text, "unmatched": audit.unmatched_numbers})
    attempts = 1
    while not audit.passed and attempts <= max_repairs:
        attempts += 1
        repair = (user + "\n\nYOUR PREVIOUS DRAFT:\n" + text +
                  f"\n\nThe numbers {audit.unmatched_numbers} do not appear in the fact sheet. Rewrite the narrative "
                  "using only fact-sheet numbers exactly as written, or omit those statements.")
        text = llm(NARRATIVE_SYSTEM, repair)
        audit = audit_narrative_against_ard(text, ard)
        history.append({"attempt": attempts, "text": text, "unmatched": audit.unmatched_numbers})
    if audit.passed:
        return GuardedNarrative(text, audit, attempts, False, history)
    fb = template_narrative(ard, title)
    fb_audit = audit_narrative_against_ard(fb, ard)
    if not fb_audit.passed:  # pragma: no cover - would indicate an engine/formatter bug
        raise AssertionError(f"Template narrative failed audit: {fb_audit.unmatched_numbers}")
    return GuardedNarrative(fb, fb_audit, attempts, True, history)
