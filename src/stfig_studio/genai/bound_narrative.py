"""Fact-bound narratives: the LLM cites ARD facts by ID, the engine renders the numbers.

Motivation (Tier 3, ``table3b_injection_sensitivity.csv``): the membership audit in
``narrative_guard`` cannot detect a correct number attached to the wrong arm (swap detection 0%).
Here the LLM never writes digits.  It writes placeholders ``[[F12.pct]]`` that reference a numbered
fact table built from the ARD; the engine substitutes the formatted values.  Two deterministic checks
run on the draft before rendering:

1. **Structural** - every placeholder references an existing fact field and no free digits remain
   (digits inside ARD level labels such as ``18-64`` are allowed).
2. **Attribution** - the arm mention nearest to each placeholder (same sentence, either side) must
   be the fact's arm (for comparisons, either arm of the comparison).  Narratives must therefore
   name the arm next to its numbers ("respectively"-style lists fail by design).

The same proximity check can be applied to free text (``proximity_audit``) by mapping each number to
the facts whose value it equals at the displayed precision.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from stfig_studio.genai.narrative_guard import CATEGORY_LABELS, extract_numbers, template_narrative

LLMCallable = Callable[[str, str], str]
PH_RE = re.compile(r"\[\[\s*(F\d+|CI)(?:\.([A-Za-z_]+))?\s*\]\]")


@dataclass
class Fact:
    fid: str
    label: str
    arm: str
    arms: tuple[str, ...]
    fields: dict[str, tuple[float, int]]  # name -> (value as displayed unit, decimals)
    scope: str = ""
    dims: dict[str, tuple[str, ...]] = field(default_factory=dict)  # dimension -> accepted values (category binding)

    def render(self, name: str) -> str:
        v, d = self.fields[name]
        return f"{v:.{d}f}"

    def line(self) -> str:
        vals = ", ".join(f"{k}={self.render(k)}" for k in self.fields)
        return f"{self.fid} | {self.label}{(' [' + self.scope + ']') if self.scope else ''} | arm: {self.arm} | {vals}"


def fact_table(ard: Any) -> tuple[list[Fact], float]:
    d = ard.to_dict() if hasattr(ard, "to_dict") else ard
    recs = d.get("results", [])
    conf = next((r["stat"] for r in recs if r["stat_name"] == "conf_level"), 0.95)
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
    facts: list[Fact] = []
    for key in order:
        aid, var, lev, g2, g2l, g1, g1l = key
        s = groups[key]
        label = CATEGORY_LABELS.get(str(lev), str(lev) if lev is not None else var).removeprefix("a ")
        scope = f"{g2}={g2l}" if g2 else ""
        arms = tuple(str(g1l).split(" vs ")) if g1 == "COMPARISON" else (str(g1l),)
        f: dict[str, tuple[float, int]] = {}
        if aid in ("BIGN", "EDISH_BIGN"):
            f["N"] = (float(s["N"]), 0)
            label = "subjects with liver tests" if aid == "EDISH_BIGN" else "subjects in arm"
        elif {"n", "N", "p"} <= s.keys():
            if not s["N"]:
                continue
            f = {"n": (float(s["n"]), 0), "N": (float(s["N"]), 0), "pct": (100 * s["p"], 1)}
        elif "risk_diff" in s:
            f = {"rd": (100 * s["risk_diff"], 1), "lo": (100 * s["rd_ci_low"], 1), "hi": (100 * s["rd_ci_high"], 1)}
            label += " risk difference (percentage points)"
        elif "eair" in s:
            f = {"eair": (s["eair"], 1), "lo": (s["eair_ci_low"], 1), "hi": (s["eair_ci_high"], 1), "n": (float(s["n_events"]), 0)}
            label += " EAIR per 100 person-years"
        elif "mean" in s:
            f = {"mean": (s["mean"], 1), "sd": (s["sd"], 2), "median": (s["median"], 1), "min": (s["min"], 0), "max": (s["max"], 0)}
        else:
            continue
        facts.append(Fact(f"F{len(facts) + 1}", label, str(g1l), arms, f, scope, _dims(aid, lev, g2, g2l)))
    return facts, float(conf)


# --------------------------------------------------------------------------- category dimensions
CAT_ALIASES = {
    "ANY": [r"any teaes?", r"any treatment-emergent", r"any adverse events?", r"at least one teae", r"overall teae"],
    "SER": [r"serious"], "REL": [r"drug-related", r"treatment-related", r"related to (?:study )?drug", r"related"],
    "SEV": [r"severe"], "DISC": [r"withdraw\w*", r"discontinu\w*"], "DTH": [r"deaths?", r"fatal", r"died", r"leading to death"],
    "EAIR": [r"exposure-adjusted", r"eairs?", r"person-years?"],
}
SCOPE_ALIASES = {"Narrow": [r"narrow"], "Broad": [r"broad"], "Algorithmic": [r"algorithm\w*"]}
QUAD_ALIASES = {"Potential Hy's Law": [r"hy['\u2019]?s law"], "Temple's Corollary": [r"temple['\u2019]?s corollary", r"temple"],
                "Hyperbilirubinemia": [r"hyperbilirubin\w*"], "Normal/Near-normal": [r"near-normal", r"normal"]}
LEVEL_ALIASES = {"F": [r"female", r"women", r"woman"], "M": [r"male", r"men", r"man"],
                 ">=65": [r"(?:aged )?65 (?:years )?(?:or|and) (?:older|over|above)", r"\u2265 ?65", r">= ?65", r"65\+", r"older"],
                 "<65": [r"under 65", r"younger than 65", r"< ?65", r"below 65", r"younger"],
                 "BLACK OR AFRICAN AMERICAN": [r"black(?: or african american)?", r"african american"],
                 "AMERICAN INDIAN OR ALASKA NATIVE": [r"american indian(?: or alaska native)?"]}


def _dims(aid: str, lev, g2, g2l) -> dict[str, tuple[str, ...]]:
    if aid.startswith("AEOV_"):
        code = aid.split("_", 1)[1]
        return {"category": ("EAIR", "ANY")} if code == "EAIR" else {"category": (code,)}
    if aid.startswith("OCMQ_"):
        return {"category": (str(lev),), "scope": (str(g2l),)}
    if aid.startswith("SUBG_"):
        return {"category": (str(lev),), "subgroup": (str(g2l),)}
    if aid == "EDISH_QUAD":
        return {"category": (str(lev),)}
    return {}


def _alias_map(dim: str, values: set[str]) -> dict[str, list[str]]:
    out = {}
    for v in values:
        if dim == "scope":
            out[v] = SCOPE_ALIASES.get(v, [re.escape(v.lower())])
        elif dim == "subgroup":
            out[v] = LEVEL_ALIASES.get(v, [re.escape(v.lower())])
        elif v in CAT_ALIASES:
            out[v] = CAT_ALIASES[v]
        elif v in QUAD_ALIASES:
            out[v] = QUAD_ALIASES[v]
        else:  # OCMQ name
            out[v] = [re.escape(v.lower()) + r"(?:es|s)?"]
    return out


def _mentions(sentence: str, alias_map: dict[str, list[str]]) -> list[tuple[int, int, str]]:
    low = sentence.lower()
    cands = sorted(((len(a), a, v) for v, al in alias_map.items() for a in al), reverse=True)
    taken = [False] * len(low)
    hits = []
    for _, a, v in cands:
        for m in re.finditer(r"(?<![\w])" + a + r"(?![\w])", low):
            if not any(taken[m.start():m.end()]):
                hits.append((m.start(), m.end(), v))
                for i in range(m.start(), m.end()):
                    taken[i] = True
    return hits


# --------------------------------------------------------------------------- arm aliases
def arm_aliases(arm: str) -> list[str]:
    a = arm.lower()
    out = {a}
    words = a.split()
    if len(words) >= 3:
        out.add(" ".join(words[-2:]))
        out.add("-".join(words[-2:]))
    if a == "placebo":
        out.add("placebo")
    if a == "total":
        out |= {"overall", "all subjects", "total"}
    return sorted(out, key=len, reverse=True)


def _arm_mentions(sentence: str, arms) -> list[tuple[int, int, str]]:
    if isinstance(arms, dict):
        return _mentions(sentence, arms)
    return _arm_mentions_plain(sentence, arms)


def _arm_mentions_plain(sentence: str, arms: list[str]) -> list[tuple[int, int, str]]:
    low = sentence.lower()
    hits: list[tuple[int, int, str]] = []
    taken = [False] * len(low)
    for arm in sorted(arms, key=len, reverse=True):
        for al in arm_aliases(arm):
            for m in re.finditer(re.escape(al), low):
                if not any(taken[m.start():m.end()]):
                    hits.append((m.start(), m.end(), arm))
                    for i in range(m.start(), m.end()):
                        taken[i] = True
    return hits


def _sentences(text: str) -> list[tuple[int, int]]:
    """Sentence spans; '.'/';' inside parentheses or brackets do not end a sentence."""
    depth, spans, start = 0, [], 0
    for m in re.finditer(r"[()\[\]]|(?<=[.;])\s+(?=[A-Z(\[])", text):
        tok = m.group(0)
        if tok in "([":
            depth += 1
        elif tok in ")]":
            depth = max(0, depth - 1)
        elif depth == 0:
            spans.append((start, m.start()))
            start = m.end()
    spans.append((start, len(text)))
    return spans


_CLAUSE_RE = re.compile(r",\s+|;\s+|\s+(?:and|while|whereas|but|compared with|compared to|versus|vs\.?|relative to)\s+", re.I)


def _nearest_in(segment: str, p: int, arms: list[str]) -> str | None:
    hits = _arm_mentions(segment, arms)
    if not hits:
        return None
    return min(hits, key=lambda h: min(abs(p - h[0]), abs(p - h[1])))[2]


def _depths(sent: str) -> list[int]:
    d, out = 0, []
    for ch in sent:
        if ch in "([":
            d += 1
        out.append(d)
        if ch in ")]":
            d -= 1
    return out


def _clause_bounds(sent: str, dep: list[int], p: int, level: int, lo: int, hi: int) -> tuple[int, int]:
    c0, c1 = lo, hi
    for m in _CLAUSE_RE.finditer(sent, lo, hi):
        if dep[m.start()] != level:
            continue
        if m.start() >= p:
            c1 = m.start()
            break
        c0 = m.end()
    return c0, c1


def _attribute(sent: str, p: int, arms: list[str]) -> str | None:
    """Hierarchical attribution of a token at offset p within a sentence:
    1) nearest arm in the token's clause at its own parenthesis depth;
    2) if inside parentheses: the last arm mentioned before the opening parenthesis in the enclosing clause;
    3) repeat outward to depth 0; 4) nearest arm in the sentence."""
    dep = _depths(sent)
    level = dep[p] if p < len(dep) else 0
    lo, hi = 0, len(sent)
    if level > 0:  # bounds of the innermost enclosing parenthesis
        lo = max(i for i in range(p + 1) if sent[i] in "([" and dep[i] == level) + 1
        nxt = [i for i in range(p, len(sent)) if sent[i] in ")]" and dep[i] == level]
        hi = nxt[0] if nxt else len(sent)
    while True:
        c0, c1 = _clause_bounds(sent, dep, p, level, lo, hi)
        got = _nearest_in(sent[c0:c1], p - c0, arms)
        if got is not None:
            return got
        if level == 0:
            prev = [h for h in _arm_mentions(sent[:c0], arms)]
            if prev:  # arm introduced earlier in the sentence (lead-in clause)
                return max(prev, key=lambda h: h[1])[2]
            break
        open_pos = lo - 1
        level -= 1
        if level > 0:
            lo = max(i for i in range(open_pos + 1) if sent[i] in "([" and dep[i] == level) + 1
            nxt = [i for i in range(open_pos, len(sent)) if sent[i] in ")]" and dep[i] == level]
            hi = nxt[0] if nxt else len(sent)
        else:
            lo, hi = 0, len(sent)
        c0, _ = _clause_bounds(sent, dep, open_pos, level, lo, hi)
        before = [h for h in _arm_mentions(sent[c0:open_pos], arms)]
        if before:
            return max(before, key=lambda h: h[1])[2]
        p = open_pos
    return _nearest_in(sent, p, arms)


def _nearest_arm(text: str, pos: int, arms: list[str]) -> str | None:
    for s, e in _sentences(text):
        if s <= pos <= e:
            return _attribute(text[s:e], pos - s, arms)
    return None


def _active_arm_in_sentence(text: str, pos: int, active: str, arms: list[str]) -> bool:
    for s, e in _sentences(text):
        if s <= pos <= e:
            return any(h[2] == active for h in _arm_mentions(text[s:e], arms))
    return False


# --------------------------------------------------------------------------- checks
@dataclass
class BoundCheck:
    ok: bool
    errors: list[str] = field(default_factory=list)
    n_placeholders: int = 0
    n_attribution_fail: int = 0


def _label_digit_strings(facts: list[Fact]) -> list[str]:
    out = set()
    for f in facts:
        for t in (f.label, f.scope, f.arm):
            for tok in re.findall(r"[<>=]*\d[\w\-<>=.]*", t or ""):
                out.add(tok)
                out.update(re.findall(r"\d+", tok))  # bare numbers inside labels (e.g. 65 in '>=65')
    return sorted(out, key=len, reverse=True)


def check_bound(draft: str, facts: list[Fact]) -> BoundCheck:
    by_id = {f.fid: f for f in facts}
    arms = sorted({a for f in facts for a in f.arms if a != "Total"} | ({"Total"} if any(f.arm == "Total" for f in facts) else set()))
    errs: list[str] = []
    n_ph = n_att = 0
    for m in PH_RE.finditer(draft):
        n_ph += 1
        fid, fld = m.group(1), m.group(2)
        if fid == "CI":
            continue
        f = by_id.get(fid)
        if f is None or fld not in f.fields:
            errs.append(f"invalid placeholder {m.group(0)}")
            continue
        near = _nearest_arm(draft, m.start(), arms)
        if near not in f.arms or (len(f.arms) > 1 and not _active_arm_in_sentence(draft, m.start(), f.arms[0], arms)):
            n_att += 1
            why = (f"the nearest arm mention is '{near}'" if near not in f.arms
                   else f"the sentence does not name the active arm '{f.arms[0]}'")
            errs.append(f"{m.group(0)} belongs to '{f.arm}' but {why}")
    # category binding: each dimension with >1 value in this display must be named next to its numbers
    dim_vals: dict[str, set[str]] = {}
    for f in facts:
        for d, vals in f.dims.items():
            dim_vals.setdefault(d, set()).update(vals)
    maps = {d: _alias_map(d, v) for d, v in dim_vals.items() if len(v) > 1}
    n_cat = 0
    for m in PH_RE.finditer(draft):
        f = by_id.get(m.group(1))
        if f is None or m.group(2) not in (f.fields if f else {}):
            continue
        for d, amap in maps.items():
            if d not in f.dims:
                continue
            near = _nearest_arm(draft, m.start(), amap)
            if near not in f.dims[d]:
                n_cat += 1
                errs.append(f"{m.group(0)} is {d} '{f.dims[d][0]}' but the nearest {d} mention is '{near}'")
    n_att += n_cat
    rest = PH_RE.sub(" ", draft)
    for s in _label_digit_strings(facts):
        rest = rest.replace(s, " ")
    stray = re.findall(r"\d+(?:\.\d+)?", rest)
    if stray:
        errs.append(f"free digits not allowed: {stray[:5]}")
    if n_ph == 0:
        errs.append("no placeholders used")
    return BoundCheck(not errs, errs, n_ph, n_att)


def render(draft: str, facts: list[Fact], conf: float) -> str:
    by_id = {f.fid: f for f in facts}

    def sub(m: re.Match) -> str:
        if m.group(1) == "CI":
            return f"{100 * conf:.0f}"
        return by_id[m.group(1)].render(m.group(2))
    return PH_RE.sub(sub, draft)


def proximity_audit(text: str, ard: Any) -> dict:
    """Free-text attribution audit: each number must equal (at displayed precision) a field of some fact
    whose arm is the nearest arm mention.  Returns counts; numbers matching no fact count as unmatched."""
    facts, conf = fact_table(ard)
    arms = sorted({a for f in facts for a in f.arms})
    dim_vals: dict[str, set[str]] = {}
    for f in facts:
        for d, vals in f.dims.items():
            dim_vals.setdefault(d, set()).update(vals)
    maps = {d: _alias_map(d, v) for d, v in dim_vals.items() if len(v) > 1}
    n = att = unmatched = 0
    for t in extract_numbers(text):
        if t.decimals == 0 and t.value == round(100 * conf):
            continue
        n += 1
        cands = [f for f in facts for k, (v, d) in f.fields.items() if float(f"{v:.{t.decimals}f}") == t.value]
        if not cands:
            unmatched += 1
            continue
        near = _nearest_arm(text, t.start, arms)

        def dims_ok(f: Fact) -> bool:
            return all(_nearest_arm(text, t.start, maps[d]) in f.dims[d] for d in maps if d in f.dims)
        att += any(near in f.arms and (len(f.arms) == 1 or _active_arm_in_sentence(text, t.start, f.arms[0], arms))
                   and dims_ok(f) for f in cands)
    return {"n_numbers": n, "attributed": att, "unmatched": unmatched, "passed": n == att}


BOUND_SYSTEM = (
    "You draft concise regulatory safety review narratives (3-5 sentences) for an FDA clinical reviewer. "
    "You must NOT write any digit. Every number is written as a placeholder [[Fk.field]] referring to the FACT TABLE "
    "(e.g. [[F4.n]] of [[F4.N]] ([[F4.pct]]%)); write [[CI]] for the confidence level (e.g. [[CI]]% CI). "
    "Name the treatment arm AND the category (AE category such as any/serious/severe TEAE, OCMQ name and its "
    "narrow/broad/algorithmic scope, subgroup level, or eDISH quadrant) immediately next to each of its numbers in every "
    "sentence; never use 'respectively' or lists that separate numbers from their arm or category. Neutral tone; no causal or regulatory conclusions.")


@dataclass
class BoundNarrative:
    text: str
    draft: str
    check: BoundCheck
    attempts: int
    used_fallback: bool
    history: list[dict] = field(default_factory=list)


def bound_narrative(ard: Any, llm: LLMCallable, title: str = "", max_repairs: int = 2, max_facts: int = 40) -> BoundNarrative:
    facts, conf = fact_table(ard)
    facts = facts[:max_facts]
    user = f"DISPLAY: {title}\nFACT TABLE:\n" + "\n".join(f.line() for f in facts) + "\n\nWrite the narrative."
    draft = llm(BOUND_SYSTEM, user)
    chk = check_bound(draft, facts)
    hist = [{"attempt": 1, "draft": draft, "errors": chk.errors}]
    attempts = 1
    while not chk.ok and attempts <= max_repairs:
        attempts += 1
        draft = llm(BOUND_SYSTEM, user + "\n\nYOUR PREVIOUS DRAFT:\n" + draft + "\n\nProblems:\n- " + "\n- ".join(chk.errors[:15]) +
                    "\n\nRewrite the narrative fixing every problem.")
        chk = check_bound(draft, facts)
        hist.append({"attempt": attempts, "draft": draft, "errors": chk.errors})
    if chk.ok:
        return BoundNarrative(render(draft, facts, conf), draft, chk, attempts, False, hist)
    return BoundNarrative(template_narrative(ard, title), draft, chk, attempts, True, hist)
