"""Map ADAE Preferred Terms (AEDECOD) to FDA OND Custom Medical Queries (OCMQ v4.1).

Conventions (MAPP 6025.8 / STF-IG):

* Each OCMQ has a *Narrow* PT list and a *Broad* PT list.  A **Broad** search
  is the union of the Narrow and Broad-only terms (narrow terms are always
  part of the broad query), mirroring SMQ narrow/broad semantics.
* Some OCMQs have an **Algorithmic** component that combines AE terms with
  other data (labs, timing, ...).  Here an algorithm is a JSON-declared rule:
  a subject meets the algorithm if ANY of the configured criteria holds:
  ``>= 1 narrow PT`` | ``>= k distinct broad-only PTs`` | a lab criterion
  ``peak(PARAMCD / ANRHI) >= threshold``.

The official FDA OCMQ workbook (.xlsx/.xlsm) can be loaded with
``OCMQDictionary.from_excel``; column names are matched flexibly.  The
bundled JSON dictionaries are *samples/demonstrations*, not FDA content.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pandas as pd

Scope = Literal["Narrow", "Broad"]
VALID_CATEGORIES = {"NARROW": "Narrow", "BROAD": "Broad", "N": "Narrow", "B": "Broad",
                    "ALGORITHMIC ONLY": "AlgorithmicOnly", "ALGORITHMIC": "AlgorithmicOnly"}
SEARCH_CATEGORIES = ("Narrow", "Broad")  # 'Algorithmic only' terms never enter Narrow/Broad searches


class AlgorithmNotComputable(NotImplementedError):
    """The algorithm is not implemented (needs data or event-timed lab logic the engine does not model)."""


@dataclass
class AlgorithmicRule:
    """kind='simple': narrow PT | >= k distinct broad-only PTs | lab xULN criterion (JSON dictionaries).
    kind='category_pairs': narrow PT (category A) | AEs from two categories in ``pairs`` with start dates
    within ``window_days`` (FDA Hypersensitivity OCMQ).  kind='not_computable': definition kept as text only."""
    ocmq_name: str
    narrow_any: bool = True
    min_broad_terms: int | None = 2
    lab_criteria: list[dict] = field(default_factory=list)  # [{"paramcd": "ALT", "xuln_ge": 3.0}]
    description: str = ""
    kind: str = "simple"
    pt_category: dict[str, str] = field(default_factory=dict)
    pairs: list[tuple[str, str]] = field(default_factory=list)
    window_days: int = 7
    reason: str = ""
    supplemental: set[str] = field(default_factory=set)
    lab_paramcd: str = "GLUC"

    @classmethod
    def from_dict(cls, d: dict) -> AlgorithmicRule:
        return cls(ocmq_name=d["ocmq_name"], narrow_any=d.get("narrow_any", True),
                   min_broad_terms=d.get("min_broad_terms", 2), lab_criteria=d.get("lab_criteria", []),
                   description=d.get("description", ""))


class OCMQDictionary:
    def __init__(self, terms: pd.DataFrame, algorithms: list[AlgorithmicRule] | None = None,
                 version: str = "4.1", source: str = "unspecified"):
        t = terms.copy()
        t["pt"] = t["pt"].astype(str).str.strip().str.upper()
        t["category"] = t["category"].astype(str).str.strip().str.upper().map(VALID_CATEGORIES)
        if t["category"].isna().any():
            raise ValueError("OCMQ category must be Narrow or Broad")
        self.terms = t.drop_duplicates(["ocmq_name", "category", "pt"]).reset_index(drop=True)
        self.algorithms = {a.ocmq_name: a for a in (algorithms or [])}
        self.version = version
        self.source = source
        self.comments: dict[str, str] = {}

    # ------------------------------------------------------------------ loaders
    @classmethod
    def from_json(cls, path: str | Path) -> OCMQDictionary:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(raw, list):  # flat list of {ocmq_name, category, pt, version}
            terms, algos, meta = raw, [], {}
        else:
            terms, algos, meta = raw["terms"], raw.get("algorithms", []), raw.get("metadata", {})
        df = pd.DataFrame(terms)
        version = str(meta.get("version") or (df["version"].iloc[0] if "version" in df and len(df) else "4.1"))
        return cls(df[["ocmq_name", "category", "pt"]], [AlgorithmicRule.from_dict(a) for a in algos],
                   version=version, source=meta.get("source", str(path)))

    @classmethod
    def from_fda_workbook(cls, path: str | Path, version: str = "4.1") -> OCMQDictionary:
        """Official FDA OCMQ workbook layout (v4.x): 'Consolidated List' (OCMQ, Term, Final Classification),
        'OCMQ Comments' (ALGORITHM CRITERIA), 'Hypersensitivity' (Algorithmic Category A-D)."""
        xl = pd.ExcelFile(path)
        cons = pd.read_excel(xl, sheet_name="Consolidated List")
        terms = pd.DataFrame({"ocmq_name": cons["OCMQ"].astype(str).str.strip(), "category": cons["Final Classification"],
                              "pt": cons["Term"]}).dropna()
        algos: list[AlgorithmicRule] = []
        comments: dict[str, str] = {}
        if "OCMQ Comments" in xl.sheet_names:
            cm = pd.read_excel(xl, sheet_name="OCMQ Comments")
            for _, r in cm.iterrows():
                crit = str(r.get("ALGORITHM CRITERIA", "No")).strip()
                comments[str(r["OCMQ NAME"]).strip()] = str(r.get("OCMQ COMMENT", ""))
                if crit and crit.upper() != "NO" and crit.lower() != "nan":
                    name = str(r["OCMQ NAME"]).strip()
                    algos.append(AlgorithmicRule(ocmq_name=name, kind="not_computable", description=crit,
                                                 reason="algorithm not implemented (needs concomitant-medication, fasting-status, "
                                                        "CK-MB/urine myoglobin or event-timed lab logic; see OCMQ Comments)"))
        hypo = next((a for a in algos if a.ocmq_name == "Hypoglycemia"), None)
        if hypo is not None:
            supp = _parse_supplemental(hypo.description)
            if len(supp) >= 10:  # parsed successfully
                algos = [a for a in algos if a.ocmq_name != "Hypoglycemia"] + [
                    AlgorithmicRule(ocmq_name="Hypoglycemia", kind="hypoglycemia", supplemental=supp, window_days=7,
                                    description=hypo.description)]
        if "Hypersensitivity" in xl.sheet_names:
            hs = pd.read_excel(xl, sheet_name="Hypersensitivity")
            if "Algorithmic Category" in hs.columns:
                cat = {str(t).strip().upper(): str(c).strip()[0]
                       for t, c in zip(hs.iloc[:, 0], hs["Algorithmic Category"], strict=True) if pd.notna(t)}
                rule = AlgorithmicRule(ocmq_name="Hypersensitivity", kind="category_pairs", pt_category=cat,
                                       pairs=[("B", "C"), ("B", "D"), ("C", "D")], window_days=7,
                                       description=next((a.description for a in algos if a.ocmq_name == "Hypersensitivity"), ""))
                algos = [a for a in algos if a.ocmq_name != "Hypersensitivity"] + [rule]
        d = cls(terms, algos, version=version, source=f"FDA OCMQ workbook: {Path(path).name}")
        d.comments = comments
        return d

    @classmethod
    def from_excel(cls, path: str | Path, sheet_name: str | int | None = None, version: str = "4.1") -> OCMQDictionary:
        """Load an OCMQ workbook: official FDA layout if recognised, else flexible column matching."""
        if sheet_name is None and "Consolidated List" in pd.ExcelFile(path).sheet_names:
            return cls.from_fda_workbook(path, version=version)
        sheets = pd.read_excel(path, sheet_name=sheet_name if sheet_name is not None else None)
        frames = sheets.values() if isinstance(sheets, dict) else [sheets]
        for df in frames:
            cols = {c: str(c).strip().lower() for c in df.columns}
            name_c = next((c for c, lc in cols.items() if (("ocmq" in lc or "fmq" in lc) and "name" in lc) or lc in ("ocmq", "fmq")), None)
            pt_c = next((c for c, lc in cols.items() if ("pt" in lc and "name" in lc) or lc in ("pt", "preferred term")), None)
            cat_c = next((c for c, lc in cols.items() if lc in ("category", "scope", "narrow/broad", "classification")
                          or "narrow" in lc), None)
            if name_c and pt_c and cat_c:
                out = df[[name_c, cat_c, pt_c]].dropna()
                out.columns = ["ocmq_name", "category", "pt"]
                out = out[out["category"].astype(str).str.strip().str.upper().isin(VALID_CATEGORIES)]
                return cls(out, version=version, source=f"FDA OCMQ workbook: {Path(path).name}")
        raise ValueError("Could not identify OCMQ name / PT / category columns in workbook")

    # ------------------------------------------------------------------ queries
    @property
    def ocmq_names(self) -> list[str]:
        return sorted(self.terms["ocmq_name"].unique())

    def pts(self, ocmq_name: str, scope: Scope) -> set[str]:
        t = self.terms[self.terms["ocmq_name"] == ocmq_name]
        if scope == "Narrow":
            return set(t.loc[t["category"] == "Narrow", "pt"])
        if scope == "Broad":
            return set(t.loc[t["category"].isin(SEARCH_CATEGORIES), "pt"])  # broad = narrow + broad (not algorithmic-only)
        raise ValueError(f"Unknown scope {scope}")

    def map_adae(self, adae: pd.DataFrame, scope: Scope) -> pd.DataFrame:
        """Return one row per (AE record x matched OCMQ) for the requested scope."""
        ae = adae.assign(_PT=adae["AEDECOD"].astype(str).str.strip().str.upper())
        t = self.terms[self.terms["category"].isin(SEARCH_CATEGORIES)] if scope == "Broad" else self.terms[self.terms["category"] == "Narrow"]
        m = ae.merge(t[["ocmq_name", "category", "pt"]], left_on="_PT", right_on="pt", how="inner")
        m = m.rename(columns={"ocmq_name": "OCMQ", "category": "OCMQ_TERM_CAT"}).drop(columns=["pt", "_PT"])
        m["OCMQ_SCOPE"] = scope
        return m

    def subjects_with(self, adae: pd.DataFrame, ocmq_name: str, scope: Scope) -> set[str]:
        pts = self.pts(ocmq_name, scope)
        pt = adae["AEDECOD"].astype(str).str.strip().str.upper()
        return set(adae.loc[pt.isin(pts), "USUBJID"])

    def algorithmic_subjects(self, ocmq_name: str, adae: pd.DataFrame, adlb: pd.DataFrame | None = None) -> set[str]:
        rule = self.algorithms.get(ocmq_name)
        if rule is None:
            raise KeyError(f"No algorithmic definition for OCMQ '{ocmq_name}'")
        if rule.kind == "not_computable":
            raise AlgorithmNotComputable(f"{ocmq_name}: {rule.reason}")
        pt = adae["AEDECOD"].astype(str).str.strip().str.upper()
        hits: set[str] = set()
        if rule.kind == "hypoglycemia":
            # FDA OCMQ v4.1 Hypoglycemia algorithm: (1) narrow PT; (2) glucose < 54 mg/dL; (3) [broad-only or supplemental
            # PT] with a glucose < 70 mg/dL within 7 days; (4) >= 2 such AE records and >= 2 glucose values < 70 mg/dL.
            hits |= set(adae.loc[pt.isin(self.pts(ocmq_name, "Narrow")), "USUBJID"])
            trig = (self.pts(ocmq_name, "Broad") - self.pts(ocmq_name, "Narrow")) | rule.supplemental
            ae = adae.loc[pt.isin(trig)].assign(_DT=pd.to_datetime(adae.get("ASTDT"), errors="coerce"))
            if adlb is None or not len(adlb):
                return hits
            lb = adlb[adlb["PARAMCD"] == rule.lab_paramcd].copy()
            lb["_MGDL"] = _glucose_mgdl(lb)
            lb["_DT"] = pd.to_datetime(lb.get("ADT"), errors="coerce")
            hits |= set(lb.loc[lb["_MGDL"] < 54, "USUBJID"])
            low = lb[lb["_MGDL"] < 70]
            for subj, g in ae.groupby("USUBJID"):
                lg = low[low["USUBJID"] == subj]
                if lg.empty:
                    continue
                d1, d2 = g["_DT"].dropna().to_numpy(), lg["_DT"].dropna().to_numpy()
                if len(d1) and len(d2) and abs(d1[:, None] - d2[None, :]).min() / pd.Timedelta(days=1) <= rule.window_days:
                    hits.add(subj)
                elif len(g) >= 2 and len(lg) >= 2:
                    hits.add(subj)
            return hits
        if rule.kind == "category_pairs":
            hits |= set(adae.loc[pt.isin(self.pts(ocmq_name, "Narrow")), "USUBJID"])
            ae = adae.assign(_CAT=pt.map(rule.pt_category), _DT=pd.to_datetime(adae.get("ASTDT"), errors="coerce"))
            ae = ae[ae["_CAT"].isin({c for p in rule.pairs for c in p}) & ae["_DT"].notna()]
            for subj, g in ae.groupby("USUBJID"):
                if subj in hits:
                    continue
                for c1, c2 in rule.pairs:
                    d1, d2 = g.loc[g["_CAT"] == c1, "_DT"].to_numpy(), g.loc[g["_CAT"] == c2, "_DT"].to_numpy()
                    if len(d1) and len(d2):
                        diff = abs(d1[:, None] - d2[None, :]).min() / pd.Timedelta(days=1)
                        if diff <= rule.window_days:
                            hits.add(subj)
                            break
            return hits
        if rule.narrow_any:
            hits |= set(adae.loc[pt.isin(self.pts(ocmq_name, "Narrow")), "USUBJID"])
        if rule.min_broad_terms:
            broad_only = self.pts(ocmq_name, "Broad") - self.pts(ocmq_name, "Narrow")
            sub = adae.loc[pt.isin(broad_only)].assign(_PT=pt)
            cnt = sub.groupby("USUBJID")["_PT"].nunique()
            hits |= set(cnt[cnt >= rule.min_broad_terms].index)
        if rule.lab_criteria and adlb is not None and len(adlb):
            for crit in rule.lab_criteria:
                lb = adlb[adlb["PARAMCD"] == crit["paramcd"]]
                ratio = pd.to_numeric(lb["AVAL"], errors="coerce") / pd.to_numeric(lb["ANRHI"], errors="coerce")
                peak = ratio.groupby(lb["USUBJID"]).max()
                hits |= set(peak[peak >= float(crit["xuln_ge"])].index)
        return hits


GLUCOSE_MGDL_PER_MMOLL = 18.016  # molar mass 180.16 g/mol


def _parse_supplemental(text: str) -> set[str]:
    """Supplemental-term list from the Hypoglycemia ALGORITHM CRITERIA text ("** Supplemental Terms - a, b, ..., and z.")."""
    import re
    m = re.search(r"Supplemental Terms\s*[\u2013\u2014-]+\s*(.+)", text, flags=re.S)
    if not m:
        return set()
    body = m.group(1).replace("\n", " ").rstrip(" .")
    parts = re.split(r",\s*(?:and\s+)?|\s+and\s+(?=[A-Z])", body)
    return {p.strip().rstrip(".").upper() for p in parts if p.strip()}


def _glucose_mgdl(lb: pd.DataFrame) -> pd.Series:
    val = pd.to_numeric(lb["AVAL"], errors="coerce")
    unit = (lb["AVALU"].astype(str) if "AVALU" in lb else lb.get("PARAM", pd.Series("", index=lb.index)).astype(str)).str.lower()
    return val.where(~unit.str.contains("mmol"), val * GLUCOSE_MGDL_PER_MMOLL)


_DICT_CACHE: dict[tuple, OCMQDictionary] = {}


def load_dictionary(path: str | Path) -> OCMQDictionary:
    """Load (and cache by path, size and mtime) an OCMQ dictionary from .xlsx/.xlsm or JSON."""
    p = Path(path)
    st = p.stat()
    key = (str(p.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _DICT_CACHE:
        _DICT_CACHE[key] = _load_dictionary(p)
    return _DICT_CACHE[key]


def _load_dictionary(path: str | Path) -> OCMQDictionary:
    p = Path(path)
    if p.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        return OCMQDictionary.from_excel(p)
    return OCMQDictionary.from_json(p)
