"""Deterministic FDA STF-IG display generators emitting CDISC ARD JSON.

Every public generator takes validated ADaM data frames plus an
``ARSModificationSpec`` and returns a ``DisplayResult`` whose ``ard`` holds
all numbers (unrounded) and whose ``table`` is a formatted view derived from
those same numbers.

Derivation rules (documented for reviewers and mirrored in the R reference):

* Population: ADSL records with ``<population_flag> == 'Y'``, then cohort
  filters; arms = TRT01A, control arm first.  ``AGEGR65`` = ``>=65`` / ``<65``.
* TEAE: if ``teae_window_days`` is None, ``ADAE.TRTEMFL == 'Y'``; otherwise
  ``TRTSDT <= ASTDT <= TRTEDT + window`` (dates from ADSL).
* Subject-level incidence: a subject counts once per category.
* Risk difference active - control with Miettinen-Nurminen CI.
* EAIR: subjects with event per 100 PY; time = days to first event onset
  (ASTDT - TRTSDT + 1) for subjects with the event, else TRTDURD; subjects
  with missing TRTDURD are excluded from EAIR.
* eDISH: post-baseline (ADY >= 1, non-derived DTYPE) peak AVAL/ANRHI per
  subject; x = peak ALT, AST, or max(ALT, AST); y = peak BILI.  Quadrants:
  Hy's Law (x>=3, y>=2), Temple's corollary (x>=3, y<2), Hyperbilirubinemia
  (x<3, y>=2), Normal/Near-normal (x<3, y<2).  Peaks need not be concurrent.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from stfig_studio.engine.ard import ARD, dataframe_fingerprint
from stfig_studio.engine.ocmq_mapper import AlgorithmNotComputable, OCMQDictionary
from stfig_studio.engine.stats_core import eair, risk_difference_mn
from stfig_studio.spec import TEMPLATE_DOMAINS, TEMPLATE_TITLES, ARSModificationSpec

TRT = "TRT01A"
DAYS_PER_YEAR = 365.25


class DisplayError(ValueError):
    """Raised when a valid spec cannot be executed on the supplied data."""


@dataclass
class DisplayResult:
    display_id: str
    title: str
    table: pd.DataFrame
    ard: ARD
    plot_data: pd.DataFrame | None = None
    footnotes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def fmt_np(n: int, p: float) -> str:
    return f"{n} ({100 * p:.1f})"


def fmt_rd(rd: dict) -> str:
    return f"{100 * rd['risk_diff']:.1f} ({100 * rd['ci_low']:.1f}, {100 * rd['ci_high']:.1f})"


def _yes(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.upper() == "Y"


def add_derived_adsl(adsl: pd.DataFrame) -> pd.DataFrame:
    out = adsl.copy()
    if "AGE" in out:
        age = pd.to_numeric(out["AGE"], errors="coerce")
        out["AGEGR65"] = np.where(age >= 65, ">=65", np.where(age.notna(), "<65", None))
    return out


def population(adsl: pd.DataFrame, spec: ARSModificationSpec) -> pd.DataFrame:
    df = add_derived_adsl(adsl)
    if spec.population_flag not in df.columns:
        raise DisplayError(f"Population flag {spec.population_flag} not present in ADSL")
    df = df[_yes(df[spec.population_flag])]
    for f in spec.cohort_filters:
        if f.variable not in df.columns:
            raise DisplayError(f"Filter variable {f.variable} not present in ADSL")
        col = df[f.variable]
        if f.variable == "AGE":
            col = pd.to_numeric(col, errors="coerce")
            v = float(f.value)
            mask = {"==": col == v, "!=": col != v, ">=": col >= v, "<=": col <= v, ">": col > v, "<": col < v}[f.op]
        else:
            col = col.astype(str).str.strip().str.upper()
            vals = [str(x).strip().upper() for x in (f.value if isinstance(f.value, list) else [f.value])]
            known = set(col.unique())
            unknown = [x for x in vals if x not in known]
            if unknown:
                raise DisplayError(f"Unknown level(s) {unknown} for {f.variable}; available: {sorted(known)}")
            mask = col.isin(vals) if f.op in ("==", "in") else ~col.isin(vals)
        df = df[mask]
    if df.empty:
        raise DisplayError("Cohort is empty after applying population flag and filters")
    return df


def arm_order(pop: pd.DataFrame, control: str) -> list[str]:
    arms = sorted(pop[TRT].dropna().unique())
    if control not in arms:
        raise DisplayError(f"Control arm '{control}' not found; arms: {arms}")
    return [control] + [a for a in arms if a != control]


def teae_records(adae: pd.DataFrame, pop: pd.DataFrame, window_days: int | None) -> pd.DataFrame:
    ae = adae.drop(columns=[c for c in (TRT, "TRTSDT", "TRTEDT", "TRTDURD") if c in adae.columns])
    keep = [c for c in ("USUBJID", TRT, "TRTSDT", "TRTEDT", "TRTDURD") if c in pop.columns]
    ae = ae.merge(pop[keep], on="USUBJID", how="inner")
    if window_days is None:
        mask = _yes(ae["TRTEMFL"])
    else:
        for c in ("ASTDT", "TRTSDT", "TRTEDT"):
            if c not in ae.columns:
                raise DisplayError(f"TEAE window requires {c}")
        ast = pd.to_datetime(ae["ASTDT"], errors="coerce")
        sdt = pd.to_datetime(ae["TRTSDT"], errors="coerce")
        edt = pd.to_datetime(ae["TRTEDT"], errors="coerce")
        mask = (ast >= sdt) & (ast <= edt + pd.to_timedelta(window_days, unit="D"))
        mask = mask.fillna(False)
    return ae[mask.values].copy()


def _incidence_block(ard: ARD, analysis_id: str, variable: str, level: str | None, subj: set[str],
                     pop: pd.DataFrame, arms: list[str], alpha: float, extra_group: tuple[str, str] | None = None) -> dict:
    """Add n/N/p per arm and RD (+MN CI) vs control; returns dict for table building."""
    row: dict = {}
    counts = {}
    for arm in arms:
        ids = set(pop.loc[pop[TRT] == arm, "USUBJID"])
        n_big, n = len(ids), len(ids & subj)
        p = n / n_big if n_big else float("nan")
        counts[arm] = (n, n_big)
        g2 = dict(group2=extra_group[0], group2_level=extra_group[1]) if extra_group else {}
        ard.add(analysis_id, variable, "n", n, group1=TRT, group1_level=arm, variable_level=level, stat_label="n", **g2)
        ard.add(analysis_id, variable, "N", n_big, group1=TRT, group1_level=arm, variable_level=level, stat_label="N", **g2)
        ard.add(analysis_id, variable, "p", p, group1=TRT, group1_level=arm, variable_level=level, stat_label="%", **g2)
        row[arm] = fmt_np(n, p) if n_big else "-"
    x0, n0 = counts[arms[0]]
    for arm in arms[1:]:
        x1, n1 = counts[arm]
        if n1 == 0 or n0 == 0:
            row[f"RD {arm} vs {arms[0]}"] = "NE"
            continue
        rd = risk_difference_mn(x1, n1, x0, n0, alpha=alpha)
        cmp = f"{arm} vs {arms[0]}"
        g2 = dict(group2=extra_group[0], group2_level=extra_group[1]) if extra_group else {}
        for k, lab in (("risk_diff", "Risk difference"), ("ci_low", "RD lower CI (MN)"), ("ci_high", "RD upper CI (MN)")):
            name = {"risk_diff": "risk_diff", "ci_low": "rd_ci_low", "ci_high": "rd_ci_high"}[k]
            ard.add(analysis_id, variable, name, rd[k], group1="COMPARISON", group1_level=cmp,
                    variable_level=level, stat_label=lab, **g2)
        row[f"RD {arm} vs {arms[0]}"] = fmt_rd(rd)
    return row


def _new_ard(display_id: str, spec: ARSModificationSpec, data: dict[str, pd.DataFrame]) -> ARD:
    ard = ARD(display_id=display_id, spec=spec.model_dump(mode="json"))
    for dom in TEMPLATE_DOMAINS[spec.template_id]:
        if dom in data:
            ard.inputs[dom] = dataframe_fingerprint(data[dom])
    ard.add("ALPHA", "CONFIDENCE_LEVEL", "conf_level", 1 - spec.alpha, stat_label="Confidence level")
    if spec.teae_window_days is not None:
        ard.add("TEAE_WINDOW", "TEAE_WINDOW_DAYS", "window_days", spec.teae_window_days, stat_label="TEAE window (days)")
    return ard


def _pop_header(ard: ARD, pop: pd.DataFrame, arms: list[str]) -> dict[str, str]:
    hdr = {}
    for arm in arms:
        n = int((pop[TRT] == arm).sum())
        ard.add("BIGN", "USUBJID", "N", n, group1=TRT, group1_level=arm, stat_label="Subjects in arm")
        hdr[arm] = f"{arm} (N={n})"
    return hdr


# ---------------------------------------------------------------------------
# (1) Demographics & disposition
# ---------------------------------------------------------------------------
def demographics_table(data: dict[str, pd.DataFrame], spec: ARSModificationSpec) -> DisplayResult:
    pop = population(data["ADSL"], spec)
    arms = arm_order(pop, spec.control_arm)
    ard = _new_ard("STFIG_DEMO", spec, data)
    hdr = _pop_header(ard, pop, arms)
    groups = [(a, pop[pop[TRT] == a]) for a in arms] + [("Total", pop)]
    ard.add("BIGN", "USUBJID", "N", len(pop), group1=TRT, group1_level="Total", stat_label="Subjects in arm")
    rows = []
    if "AGE" in pop:
        stats = {}
        for g, df in groups:
            x = pd.to_numeric(df["AGE"], errors="coerce").dropna().to_numpy(float)
            s = {
                "N": int(x.size), "mean": float(np.mean(x)) if x.size else np.nan,
                "sd": float(np.std(x, ddof=1)) if x.size > 1 else np.nan,
                "median": float(np.median(x)) if x.size else np.nan,
                # quantile type 2 (SAS PCTLDEF=5 / R type=2 / {cards} default)
                "p25": float(np.quantile(x, 0.25, method="averaged_inverted_cdf")) if x.size else np.nan,
                "p75": float(np.quantile(x, 0.75, method="averaged_inverted_cdf")) if x.size else np.nan,
                "min": float(np.min(x)) if x.size else np.nan, "max": float(np.max(x)) if x.size else np.nan,
            }
            stats[g] = s
            for k, v in s.items():
                ard.add("DEMO_AGE", "AGE", k, v, group1=TRT, group1_level=g, stat_label=k)
        rows.append({"Characteristic": "Age (years), mean (SD)",
                     **{g: f"{stats[g]['mean']:.1f} ({stats[g]['sd']:.2f})" for g, _ in groups}})
        rows.append({"Characteristic": "Age (years), median (Q1, Q3)",
                     **{g: f"{stats[g]['median']:.1f} ({stats[g]['p25']:.1f}, {stats[g]['p75']:.1f})" for g, _ in groups}})
        rows.append({"Characteristic": "Age (years), min, max",
                     **{g: f"{stats[g]['min']:.0f}, {stats[g]['max']:.0f}" for g, _ in groups}})
    for var, label in (("AGEGR65", "Age group"), ("SEX", "Sex"), ("RACE", "Race"), ("ETHNIC", "Ethnicity"),
                       ("EOSSTT", "End of study status"), ("DCSREAS", "Discontinuation reason")):
        if var not in pop:
            continue
        levels = sorted(pop[var].dropna().astype(str).unique())
        for lev in levels:
            r = {"Characteristic": f"{label}: {lev}"}
            for g, df in groups:
                n_big = len(df)
                n = int((df[var].astype(str) == lev).sum())
                p = n / n_big if n_big else np.nan
                ard.add(f"DEMO_{var}", var, "n", n, group1=TRT, group1_level=g, variable_level=lev)
                ard.add(f"DEMO_{var}", var, "N", n_big, group1=TRT, group1_level=g, variable_level=lev)
                ard.add(f"DEMO_{var}", var, "p", p, group1=TRT, group1_level=g, variable_level=lev, stat_label="%")
                r[g] = fmt_np(n, p)
            rows.append(r)
    table = pd.DataFrame(rows).rename(columns={**hdr, "Total": f"Total (N={len(pop)})"})
    return DisplayResult("STFIG_DEMO", TEMPLATE_TITLES["STFIG_DEMO"], table, ard,
                         footnotes=["Percentages based on N per arm. Q1/Q3 use quantile definition type 2."])


# ---------------------------------------------------------------------------
# (2) Overview of TEAEs
# ---------------------------------------------------------------------------
AE_OVERVIEW_CATEGORIES = [
    ("ANY", "Any TEAE", lambda ae: pd.Series(True, index=ae.index)),
    ("SER", "Serious TEAE", lambda ae: _yes(ae["AESER"]) if "AESER" in ae else pd.Series(False, index=ae.index)),
    ("REL", "Drug-related TEAE (possible/probable/related)",
     lambda ae: (ae["AEREL"].astype(str).str.upper().isin(["POSSIBLE", "PROBABLE", "RELATED", "Y"])
                 if "AEREL" in ae else pd.Series(False, index=ae.index))),
    ("SEV", "Severe TEAE", lambda ae: ae["AESEV"].astype(str).str.upper().eq("SEVERE") if "AESEV" in ae else pd.Series(False, index=ae.index)),
    ("DISC", "TEAE leading to drug withdrawal",
     lambda ae: ae["AEACN"].astype(str).str.upper().eq("DRUG WITHDRAWN") if "AEACN" in ae else pd.Series(False, index=ae.index)),
    ("DTH", "TEAE leading to death", lambda ae: _yes(ae["AESDTH"]) if "AESDTH" in ae else pd.Series(False, index=ae.index)),
]


def ae_overview_table(data: dict[str, pd.DataFrame], spec: ARSModificationSpec) -> DisplayResult:
    pop = population(data["ADSL"], spec)
    arms = arm_order(pop, spec.control_arm)
    ard = _new_ard("STFIG_AE_OVERVIEW", spec, data)
    hdr = _pop_header(ard, pop, arms)
    ae = teae_records(data["ADAE"], pop, spec.teae_window_days)
    rows = []
    foot = []
    for code, label, fn in AE_OVERVIEW_CATEGORIES:
        subj = set(ae.loc[fn(ae).fillna(False).values, "USUBJID"]) if len(ae) else set()
        r = {"Category": label, **_incidence_block(ard, f"AEOV_{code}", "TEAE_CATEGORY", code, subj, pop, arms, spec.alpha)}
        rows.append(r)
    if "AEACN" in data["ADAE"] and data["ADAE"]["AEACN"].isna().all():
        foot.append("ADAE.AEACN is missing for all records; 'leading to drug withdrawal' cannot be derived and is 0 by construction.")
    # EAIR for any TEAE
    if "TRTDURD" in pop and "TRTSDT" in pop and len(ae):
        first = ae.assign(_ast=pd.to_datetime(ae["ASTDT"], errors="coerce")).groupby("USUBJID")["_ast"].min()
        r = {"Category": "Any TEAE, EAIR per 100 PY (95% CI)"}
        for arm in arms:
            df = pop[pop[TRT] == arm].copy()
            df = df[pd.to_numeric(df["TRTDURD"], errors="coerce").notna()]
            dur = pd.to_numeric(df["TRTDURD"], errors="coerce").to_numpy(float)
            onset = df["USUBJID"].map(first)
            sdt = pd.to_datetime(df["TRTSDT"], errors="coerce")
            days_to = ((onset - sdt).dt.days + 1).to_numpy(float)
            has = onset.notna().to_numpy()
            t = np.where(has, np.maximum(np.minimum(days_to, dur), 1.0), dur)
            res = eair(int(has.sum()), float(t.sum()) / DAYS_PER_YEAR, alpha=spec.alpha)
            for k in ("n_events", "person_years", "eair", "ci_low", "ci_high"):
                name = {"ci_low": "eair_ci_low", "ci_high": "eair_ci_high"}.get(k, k)
                ard.add("AEOV_EAIR", "TEAE_CATEGORY", name, res[k], group1=TRT, group1_level=arm, variable_level="ANY")
            r[arm] = f"{res['eair']:.1f} ({res['ci_low']:.1f}, {res['ci_high']:.1f})"
        rows.append(r)
        foot.append("EAIR: subjects with event per 100 person-years; time to first TEAE onset for subjects with event, "
                    "treatment duration otherwise; exact Poisson CI.")
    table = pd.DataFrame(rows).rename(columns=hdr)
    win = "ADAE.TRTEMFL" if spec.teae_window_days is None else f"onset from first dose to last dose + {spec.teae_window_days} days"
    foot.insert(0, f"TEAE definition: {win}. RD = risk difference (percentage points) with Miettinen-Nurminen "
                   f"{100 * (1 - spec.alpha):.0f}% CI.")
    return DisplayResult("STFIG_AE_OVERVIEW", TEMPLATE_TITLES["STFIG_AE_OVERVIEW"], table, ard, footnotes=foot)


# ---------------------------------------------------------------------------
# (3) OCMQ table and (4) forest data
# ---------------------------------------------------------------------------
def _ocmq_rows(data, spec, ocmq: OCMQDictionary, display_id: str):
    pop = population(data["ADSL"], spec)
    arms = arm_order(pop, spec.control_arm)
    ard = _new_ard(display_id, spec, data)
    hdr = _pop_header(ard, pop, arms)
    ae = teae_records(data["ADAE"], pop, spec.teae_window_days)
    names = spec.ocmq_names or ocmq.ocmq_names
    unknown = sorted(set(names) - set(ocmq.ocmq_names))
    if unknown:
        raise DisplayError(f"Unknown OCMQ name(s): {unknown}")
    scopes = ["Narrow", "Broad"] if spec.ocmq_scope == "Both" else [spec.ocmq_scope]
    adlb = data.get("ADLB")
    if adlb is not None:
        adlb = adlb[adlb["USUBJID"].isin(pop["USUBJID"])]
        adlb = _post_baseline(adlb)
    rows = []
    not_computed = []
    for name in names:
        todo = [(s, ocmq.subjects_with(ae, name, s)) for s in scopes]
        if spec.include_algorithmic and name in ocmq.algorithms:
            try:
                todo.append(("Algorithmic", ocmq.algorithmic_subjects(name, ae, adlb)))
            except AlgorithmNotComputable:
                not_computed.append(name)
        for scope, subj in todo:
            r = {"OCMQ": name, "Scope": scope,
                 **_incidence_block(ard, f"OCMQ_{scope.upper()}", "OCMQ", name, subj, pop, arms, spec.alpha,
                                    extra_group=("OCMQ_SCOPE", scope))}
            rows.append(r)
    if not_computed:
        ard.notes.append("Algorithmic OCMQ(s) not computed (algorithm not implemented): " + ", ".join(not_computed))
    return pop, arms, ard, hdr, rows


def ocmq_table(data: dict[str, pd.DataFrame], spec: ARSModificationSpec, ocmq: OCMQDictionary) -> DisplayResult:
    _, _, ard, hdr, rows = _ocmq_rows(data, spec, ocmq, "STFIG_OCMQ")
    table = pd.DataFrame(rows).rename(columns=hdr)
    foot = [f"OCMQ dictionary: version {ocmq.version}; source: {ocmq.source}.",
            "Broad scope = narrow + broad-only preferred terms. Subjects counted once per OCMQ.",
            f"RD = risk difference (percentage points), Miettinen-Nurminen {100 * (1 - spec.alpha):.0f}% CI."]
    if spec.include_algorithmic:
        foot.append("Algorithmic rows apply the dictionary's algorithm definition (AE term combinations and/or ADLB criteria).")
    foot += [n for n in ard.notes if n.startswith("Algorithmic OCMQ(s) not computed")]
    return DisplayResult("STFIG_OCMQ", TEMPLATE_TITLES["STFIG_OCMQ"], table, ard, footnotes=foot)


def forest_data(data: dict[str, pd.DataFrame], spec: ARSModificationSpec, ocmq: OCMQDictionary) -> DisplayResult:
    pop, arms, ard, hdr, rows = _ocmq_rows(data, spec, ocmq, "STFIG_FOREST")
    recs = ard.to_frame()
    cmp = recs[(recs["group1"] == "COMPARISON")]
    plot = cmp.pivot_table(index=["group1_level", "variable_level", "group2_level"], columns="stat_name",
                           values="stat", aggfunc="first").reset_index()
    plot.columns.name = None
    plot = plot.rename(columns={"group1_level": "comparison", "variable_level": "ocmq", "group2_level": "scope"})
    nn = recs[(recs["group1"] == TRT) & (recs["stat_name"].isin(["n", "N"]))]
    for stat in ("n", "N"):
        for arm in arms:
            m = nn[(nn["group1_level"] == arm) & (nn["stat_name"] == stat)].set_index(["variable_level", "group2_level"])["stat"]
            plot[f"{stat}_{arm}"] = [m.get((o, s)) for o, s in zip(plot["ocmq"], plot["scope"], strict=True)]
    table = pd.DataFrame(rows).rename(columns=hdr)
    return DisplayResult("STFIG_FOREST", TEMPLATE_TITLES["STFIG_FOREST"], table, ard, plot_data=plot,
                         footnotes=[f"Risk difference vs {arms[0]} with Miettinen-Nurminen {100 * (1 - spec.alpha):.0f}% CI.",
                                    f"OCMQ dictionary: version {ocmq.version}; source: {ocmq.source}."])


# ---------------------------------------------------------------------------
# (5) eDISH
# ---------------------------------------------------------------------------
def _post_baseline(adlb: pd.DataFrame) -> pd.DataFrame:
    lb = adlb
    if "DTYPE" in lb.columns:
        lb = lb[lb["DTYPE"].isna() | (lb["DTYPE"].astype(str).str.strip() == "")]
    if "ADY" in lb.columns:
        lb = lb[pd.to_numeric(lb["ADY"], errors="coerce") >= 1]
    elif "ABLFL" in lb.columns:
        lb = lb[~_yes(lb["ABLFL"])]
    return lb


def edish_subject_peaks(adlb: pd.DataFrame, pop: pd.DataFrame, x_param: str) -> pd.DataFrame:
    lb = _post_baseline(adlb[adlb["PARAMCD"].isin(["ALT", "AST", "BILI"])])
    lb = lb[lb["USUBJID"].isin(pop["USUBJID"])].copy()
    lb["XULN"] = pd.to_numeric(lb["AVAL"], errors="coerce") / pd.to_numeric(lb["ANRHI"], errors="coerce")
    peaks = lb.dropna(subset=["XULN"]).pivot_table(index="USUBJID", columns="PARAMCD", values="XULN", aggfunc="max")
    for c in ("ALT", "AST", "BILI"):
        if c not in peaks:
            peaks[c] = np.nan
    if x_param == "ALT_OR_AST":
        peaks["X"] = peaks[["ALT", "AST"]].max(axis=1, skipna=True)
    else:
        peaks["X"] = peaks[x_param]
    peaks["Y"] = peaks["BILI"]
    peaks = peaks.dropna(subset=["X", "Y"]).reset_index()
    peaks = peaks.merge(pop[["USUBJID", TRT]], on="USUBJID", how="inner")
    peaks["QUADRANT"] = np.select(
        [(peaks["X"] >= 3) & (peaks["Y"] >= 2), (peaks["X"] >= 3) & (peaks["Y"] < 2), (peaks["X"] < 3) & (peaks["Y"] >= 2)],
        ["Potential Hy's Law", "Temple's Corollary", "Hyperbilirubinemia"], default="Normal/Near-normal")
    return peaks


QUADRANTS = ["Potential Hy's Law", "Temple's Corollary", "Hyperbilirubinemia", "Normal/Near-normal"]


def edish_table(data: dict[str, pd.DataFrame], spec: ARSModificationSpec) -> DisplayResult:
    if "ADLB" not in data:
        raise DisplayError("eDISH requires ADLB")
    pop = population(data["ADSL"], spec)
    arms = arm_order(pop, spec.control_arm)
    ard = _new_ard("STFIG_EDISH", spec, data)
    peaks = edish_subject_peaks(data["ADLB"], pop, spec.edish_x_param)
    hdr = {}
    rows = []
    for arm in arms:
        n_lab = int((peaks[TRT] == arm).sum())
        ard.add("EDISH_BIGN", "USUBJID", "N", n_lab, group1=TRT, group1_level=arm, stat_label="Subjects with ALT/AST and BILI")
        hdr[arm] = f"{arm} (N={n_lab})"
    for q in QUADRANTS:
        r = {"Quadrant": q}
        for arm in arms:
            sub = peaks[peaks[TRT] == arm]
            n_big, n = len(sub), int((sub["QUADRANT"] == q).sum())
            p = n / n_big if n_big else np.nan
            ard.add("EDISH_QUAD", "QUADRANT", "n", n, group1=TRT, group1_level=arm, variable_level=q)
            ard.add("EDISH_QUAD", "QUADRANT", "N", n_big, group1=TRT, group1_level=arm, variable_level=q)
            ard.add("EDISH_QUAD", "QUADRANT", "p", p, group1=TRT, group1_level=arm, variable_level=q, stat_label="%")
            r[arm] = fmt_np(n, p) if n_big else "-"
        rows.append(r)
    xlab = {"ALT": "peak ALT", "AST": "peak AST", "ALT_OR_AST": "max(peak ALT, peak AST)"}[spec.edish_x_param]
    table = pd.DataFrame(rows).rename(columns=hdr)
    return DisplayResult("STFIG_EDISH", TEMPLATE_TITLES["STFIG_EDISH"], table, ard, plot_data=peaks,
                         footnotes=[f"x = {xlab} / ULN; y = peak total bilirubin / ULN; post-baseline values; "
                                    "peaks need not be concurrent. Reference lines at 3 x ULN and 2 x ULN.",
                                    "N = safety subjects with at least one post-baseline aminotransferase and bilirubin value."])


# ---------------------------------------------------------------------------
# (6) Subgroup table
# ---------------------------------------------------------------------------
def subgroup_table(data: dict[str, pd.DataFrame], spec: ARSModificationSpec) -> DisplayResult:
    pop = population(data["ADSL"], spec)
    arms = arm_order(pop, spec.control_arm)
    ard = _new_ard("STFIG_SUBGROUP", spec, data)
    _pop_header(ard, pop, arms)  # records the BIGN results in the ARD; this table builds its own header
    ae = teae_records(data["ADAE"], pop, spec.teae_window_days)
    rows = []
    cats = [("ANY", "Any TEAE", set(ae["USUBJID"])),
            ("SER", "Serious TEAE", set(ae.loc[_yes(ae["AESER"]).values, "USUBJID"]) if "AESER" in ae else set())]
    for var in spec.subgroup_variables:
        if var not in pop:
            raise DisplayError(f"Subgroup variable {var} not available in ADSL")
        for lev in sorted(pop[var].dropna().astype(str).unique()):
            sub_pop = pop[pop[var].astype(str) == lev]
            for code, label, subj in cats:
                r = {"Subgroup": f"{var} = {lev}", "Category": label}
                for arm in arms:
                    r[f"N {arm}"] = int((sub_pop[TRT] == arm).sum())
                r.update(_incidence_block(ard, f"SUBG_{code}", "TEAE_CATEGORY", code, subj, sub_pop, arms,
                                          spec.alpha, extra_group=(var, lev)))
                rows.append(r)
    table = pd.DataFrame(rows).rename(columns={a: f"{a} n (%)" for a in arms})
    return DisplayResult("STFIG_SUBGROUP", TEMPLATE_TITLES["STFIG_SUBGROUP"], table, ard,
                         footnotes=["Percentages based on subgroup N per arm. RD not estimable (NE) when a subgroup arm is empty.",
                                    f"Miettinen-Nurminen {100 * (1 - spec.alpha):.0f}% CI; small subgroups yield wide intervals."])


# ---------------------------------------------------------------------------
# dispatcher
# ---------------------------------------------------------------------------
def run_display(spec: ARSModificationSpec, data: dict[str, pd.DataFrame],
                ocmq: OCMQDictionary | None = None) -> DisplayResult:
    data = {k.upper(): v for k, v in data.items()}
    for dom in TEMPLATE_DOMAINS[spec.template_id]:
        if dom not in data:
            raise DisplayError(f"{spec.template_id} requires {dom}")
    tid = spec.template_id
    if tid == "STFIG_DEMO":
        return demographics_table(data, spec)
    if tid == "STFIG_AE_OVERVIEW":
        return ae_overview_table(data, spec)
    if tid in ("STFIG_OCMQ", "STFIG_FOREST"):
        if ocmq is None:
            raise DisplayError("OCMQ dictionary required")
        return ocmq_table(data, spec, ocmq) if tid == "STFIG_OCMQ" else forest_data(data, spec, ocmq)
    if tid == "STFIG_EDISH":
        return edish_table(data, spec)
    if tid == "STFIG_SUBGROUP":
        return subgroup_table(data, spec)
    raise DisplayError(f"Unsupported template {tid}")  # pragma: no cover
