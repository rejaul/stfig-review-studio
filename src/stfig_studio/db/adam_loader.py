"""CDISC ADaM dataset loader (.xpt/.csv/.parquet), strict schema validator and DuckDB store."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

# Minimal required variables per domain (ADaMIG v1.3 / BDS & OCCDS core needs of the STF-IG engine)
REQUIRED_COLUMNS: dict[str, set[str]] = {
    "ADSL": {"STUDYID", "USUBJID", "TRT01A", "SAFFL"},
    "ADAE": {"STUDYID", "USUBJID", "TRT01A", "TRTEMFL", "AEDECOD"},
    "ADLB": {"STUDYID", "USUBJID", "TRT01A", "PARAMCD", "AVAL", "ANRHI"},
    "ADVS": {"STUDYID", "USUBJID", "TRT01A", "PARAMCD", "AVAL"},
}
NUMERIC_COLUMNS: dict[str, set[str]] = {
    "ADSL": {"AGE", "TRTDURD"},
    "ADAE": {"ASTDY", "AENDY"},
    "ADLB": {"AVAL", "ANRHI", "ANRLO", "ADY", "AVAL_ULN"},
    "ADVS": {"AVAL", "ADY"},
}
FLAG_COLUMNS = {"SAFFL", "ITTFL", "EFFFL", "TRTEMFL", "AESER", "AESDTH", "ONTRTFL", "ANL01FL", "ABLFL", "DTHFL"}
DATE_COLUMNS = {"TRTSDT", "TRTEDT", "ASTDT", "AENDT", "ADT"}
SUPPORTED_DOMAINS = tuple(REQUIRED_COLUMNS)


@dataclass
class ValidationIssue:
    severity: str  # "error" | "warning"
    domain: str
    variable: str | None
    message: str


@dataclass
class ValidationReport:
    domain: str
    n_rows: int
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_records(self) -> list[dict]:
        return [i.__dict__ for i in self.issues]


class ADaMValidationError(ValueError):
    def __init__(self, report: ValidationReport):
        self.report = report
        super().__init__("; ".join(i.message for i in report.errors))


def validate_adam_schema(df: pd.DataFrame, domain: str) -> list[str]:
    """Return the sorted list of missing required variables (backward-compatible API)."""
    required = REQUIRED_COLUMNS.get(domain.upper(), set())
    return sorted(required - set(df.columns))


def validate_adam(df: pd.DataFrame, domain: str) -> ValidationReport:
    """Strict single-domain validation: required vars, types, flag codelists, keys."""
    dom = domain.upper()
    rep = ValidationReport(dom, len(df))
    if dom not in REQUIRED_COLUMNS:
        rep.issues.append(ValidationIssue("error", dom, None, f"Unsupported ADaM domain '{domain}'"))
        return rep
    for v in validate_adam_schema(df, dom):
        rep.issues.append(ValidationIssue("error", dom, v, f"{dom} missing required CDISC variable {v}"))
    bad_names = [c for c in df.columns if (len(str(c)) > 8 and c != "AVAL_ULN") or not str(c).isupper()]
    for c in bad_names:
        rep.issues.append(ValidationIssue("warning", dom, c, f"Variable name '{c}' is not ADaM-conformant (uppercase, <=8 chars)"))
    if len(df) == 0:
        rep.issues.append(ValidationIssue("error", dom, None, f"{dom} has zero records"))
    for c in NUMERIC_COLUMNS[dom] & set(df.columns):
        coerced = pd.to_numeric(df[c], errors="coerce")
        n_bad = int((coerced.isna() & df[c].notna() & (df[c].astype(str).str.strip() != "")).sum())
        if n_bad:
            rep.issues.append(ValidationIssue("error", dom, c, f"{dom}.{c} has {n_bad} non-numeric values"))
    for c in FLAG_COLUMNS & set(df.columns):
        vals = set(df[c].dropna().astype(str).str.strip()) - {"Y", "N", ""}
        if vals:
            rep.issues.append(ValidationIssue("error", dom, c, f"{dom}.{c} has values outside codelist (Y/N/null): {sorted(vals)[:5]}"))
    if "USUBJID" in df.columns and df["USUBJID"].isna().any():
        rep.issues.append(ValidationIssue("error", dom, "USUBJID", f"{dom}.USUBJID has missing values"))
    if dom == "ADSL" and "USUBJID" in df.columns and df["USUBJID"].duplicated().any():
        rep.issues.append(ValidationIssue("error", dom, "USUBJID", "ADSL must have one record per USUBJID"))
    if dom == "ADLB" and {"ANRHI"} <= set(df.columns):
        anrhi = pd.to_numeric(df["ANRHI"], errors="coerce")
        if (anrhi <= 0).any():
            rep.issues.append(ValidationIssue("error", dom, "ANRHI", "ADLB.ANRHI must be > 0 for xULN derivation"))
    for c in DATE_COLUMNS & set(df.columns):
        parsed = pd.to_datetime(df[c], errors="coerce")
        n_bad = int((parsed.isna() & df[c].notna() & (df[c].astype(str).str.strip() != "")).sum())
        if n_bad:
            rep.issues.append(ValidationIssue("warning", dom, c, f"{dom}.{c} has {n_bad} unparseable dates"))
    return rep


def validate_cross_domain(adsl: pd.DataFrame, others: dict[str, pd.DataFrame]) -> list[ValidationIssue]:
    """Referential integrity: every subject in BDS/OCCDS domains must exist in ADSL."""
    issues = []
    ids = set(adsl["USUBJID"])
    for dom, df in others.items():
        orphans = set(df["USUBJID"]) - ids
        if orphans:
            issues.append(ValidationIssue("error", dom.upper(), "USUBJID",
                                          f"{len(orphans)} {dom.upper()} subjects absent from ADSL (e.g. {sorted(orphans)[:3]})"))
        if "TRT01A" in df.columns:
            m = df[["USUBJID", "TRT01A"]].drop_duplicates().merge(adsl[["USUBJID", "TRT01A"]], on="USUBJID", suffixes=("", "_ADSL"))
            n_mis = int((m["TRT01A"] != m["TRT01A_ADSL"]).sum())
            if n_mis:
                issues.append(ValidationIssue("error", dom.upper(), "TRT01A", f"{n_mis} subjects with TRT01A inconsistent with ADSL"))
    return issues


def read_adam_file(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    suf = p.suffix.lower()
    if suf == ".csv":
        df = pd.read_csv(p, low_memory=False, keep_default_na=True)
    elif suf == ".parquet":
        df = pd.read_parquet(p)
    elif suf == ".xpt":
        try:
            import pyreadstat
            df, _ = pyreadstat.read_xport(str(p))
        except ImportError:  # pragma: no cover
            df = pd.read_sas(p, format="xport", encoding="utf-8")
    else:
        raise ValueError(f"Unsupported ADaM file format: {p.suffix} (use .xpt, .csv or .parquet)")
    for c in df.columns:  # strip SAS padding / normalise blank strings to NA
        if df[c].dtype == object:
            df[c] = df[c].map(lambda v: v.strip() if isinstance(v, str) else v).replace("", float("nan"))
    return df


def load_adam_table(path: str | Path, domain: str, strict: bool = True) -> pd.DataFrame:
    """Load and validate one ADaM dataset; raises ``ValueError`` on schema errors when strict."""
    df = read_adam_file(path)
    rep = validate_adam(df, domain)
    if strict and not rep.ok:
        missing = validate_adam_schema(df, domain)
        if missing:
            raise ValueError(f"{domain} missing required CDISC columns: {missing}")
        raise ADaMValidationError(rep)
    return df


class AdamStore:
    """DuckDB-backed store of validated ADaM tables (in-memory by default)."""

    def __init__(self, database: str = ":memory:"):
        import duckdb
        self.con = duckdb.connect(database)
        self.tables: dict[str, pd.DataFrame] = {}
        self.reports: dict[str, ValidationReport] = {}

    def register(self, domain: str, df: pd.DataFrame, strict: bool = True) -> ValidationReport:
        dom = domain.upper()
        rep = validate_adam(df, dom)
        self.reports[dom] = rep
        if strict and not rep.ok:
            raise ADaMValidationError(rep)
        self.tables[dom] = df
        self.con.register(f"{dom.lower()}_view", df)
        self.con.execute(f"CREATE OR REPLACE TABLE {dom.lower()} AS SELECT * FROM {dom.lower()}_view")
        return rep

    def load(self, path: str | Path, domain: str, strict: bool = True) -> ValidationReport:
        return self.register(domain, read_adam_file(path), strict=strict)

    def get(self, domain: str) -> pd.DataFrame:
        return self.tables[domain.upper()]

    def has(self, domain: str) -> bool:
        return domain.upper() in self.tables

    def sql(self, query: str) -> pd.DataFrame:
        return self.con.execute(query).df()

    def cross_check(self) -> list[ValidationIssue]:
        if "ADSL" not in self.tables:
            return [ValidationIssue("error", "ADSL", None, "ADSL is required for cross-domain checks")]
        return validate_cross_domain(self.tables["ADSL"], {k: v for k, v in self.tables.items() if k != "ADSL"})

    @classmethod
    def from_directory(cls, directory: str | Path, mapping: dict[str, str] | None = None,
                       strict: bool = True) -> AdamStore:
        d = Path(directory)
        mapping = mapping or {}
        store = cls()
        for dom in SUPPORTED_DOMAINS:
            fname = mapping.get(dom)
            cands: Iterable[Path] = [d / fname] if fname else [d / f"{dom.lower()}{s}" for s in (".parquet", ".xpt", ".csv")]
            for c in cands:
                if c.exists():
                    store.load(c, dom, strict=strict)
                    break
        return store
