"""Pydantic ARS-style analysis specification shared by the engine, GenAI planner, API and UI.

The specification is the *only* interface between natural language and the
deterministic engine: GenAI may propose a spec, but numbers are produced only
by executing a validated spec.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TemplateId = Literal[
    "STFIG_DEMO",          # (1) Demographics & disposition (ADSL)
    "STFIG_AE_OVERVIEW",   # (2) Overview of TEAEs (ADAE) with configurable window
    "STFIG_OCMQ",          # (3) OCMQ Narrow/Broad/Algorithmic grouped AE table
    "STFIG_FOREST",        # (4) Risk-difference forest plot (MN 95% CI)
    "STFIG_EDISH",         # (5) eDISH / Hy's Law quadrant plot (ADLB)
    "STFIG_SUBGROUP",      # (6) Subgroup-faceted safety summary
]
TEMPLATE_TITLES: dict[str, str] = {
    "STFIG_DEMO": "Demographics and Disposition, Safety Population",
    "STFIG_AE_OVERVIEW": "Overview of Treatment-Emergent Adverse Events",
    "STFIG_OCMQ": "Subjects With Adverse Events by OND Custom Medical Query (OCMQ)",
    "STFIG_FOREST": "Risk Difference Forest Plot by OCMQ (Miettinen-Nurminen 95% CI)",
    "STFIG_EDISH": "eDISH: Peak Aminotransferase vs Peak Total Bilirubin (x ULN)",
    "STFIG_SUBGROUP": "Treatment-Emergent Adverse Events by Subgroup",
}
TEMPLATE_DOMAINS: dict[str, tuple[str, ...]] = {
    "STFIG_DEMO": ("ADSL",),
    "STFIG_AE_OVERVIEW": ("ADSL", "ADAE"),
    "STFIG_OCMQ": ("ADSL", "ADAE"),
    "STFIG_FOREST": ("ADSL", "ADAE"),
    "STFIG_EDISH": ("ADSL", "ADLB"),
    "STFIG_SUBGROUP": ("ADSL", "ADAE"),
}

FilterVariable = Literal["AGE", "SEX", "RACE", "ETHNIC", "AGEGR1", "AGEGR65"]
SubgroupVariable = Literal["AGEGR65", "SEX", "RACE"]
NUMERIC_FILTER_VARS = {"AGE"}
SUPPORTED_STATISTICS = ("n", "N", "p", "mean", "sd", "median", "p25", "p75", "min", "max",
                        "risk_diff", "rd_ci_low", "rd_ci_high", "rr", "rr_ci_low", "rr_ci_high",
                        "eair", "eair_ci_low", "eair_ci_high")


class CohortFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    variable: FilterVariable
    op: Literal["==", "!=", ">=", "<=", ">", "<", "in"]
    value: float | str | list[str]

    @model_validator(mode="after")
    def _check(self) -> CohortFilter:
        if self.variable in NUMERIC_FILTER_VARS:
            if self.op == "in" or not isinstance(self.value, (int, float)):
                if isinstance(self.value, str):
                    try:
                        self.value = float(self.value)
                    except ValueError as e:
                        raise ValueError(f"{self.variable} filter requires a numeric value") from e
                else:
                    raise ValueError(f"{self.variable} filter requires a numeric value and comparison operator")
        else:
            if self.op in (">=", "<=", ">", "<"):
                raise ValueError(f"Ordering operator {self.op} not allowed for categorical {self.variable}")
            if self.op == "in" and not isinstance(self.value, list):
                raise ValueError("'in' requires a list value")
            if self.op != "in" and isinstance(self.value, list):
                raise ValueError("list value requires op 'in'")
            if isinstance(self.value, (int, float)):
                self.value = str(self.value)
        return self


class ARSModificationSpec(BaseModel):
    """One executable STF-IG display specification (ARS 'analysis' + 'method' choices)."""
    model_config = ConfigDict(extra="forbid")

    template_id: TemplateId
    population_flag: Literal["SAFFL", "ITTFL"] = "SAFFL"
    teae_window_days: int | None = Field(default=None, ge=0, le=365,
                                         description="Post-treatment TEAE window; None = use ADAE.TRTEMFL")
    ocmq_scope: Literal["Narrow", "Broad", "Both"] = "Narrow"
    include_algorithmic: bool = False
    ocmq_names: list[str] | None = None
    cohort_filters: list[CohortFilter] = Field(default_factory=list)
    subgroup_variables: list[SubgroupVariable] = Field(default_factory=lambda: ["AGEGR65", "SEX", "RACE"])
    control_arm: str = "Placebo"
    alpha: float = 0.05
    edish_x_param: Literal["ALT", "AST", "ALT_OR_AST"] = "ALT_OR_AST"

    @field_validator("alpha")
    @classmethod
    def _alpha(cls, v: float) -> float:
        if v not in (0.01, 0.05, 0.1):
            raise ValueError("alpha must be 0.01, 0.05 or 0.10 (99/95/90% CIs)")
        return v

    @field_validator("subgroup_variables")
    @classmethod
    def _nonempty(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("subgroup_variables must not be empty")
        return list(dict.fromkeys(v))

    def canonical(self) -> dict:
        """Canonical dict used for equality checks (sorted filters, defaults made explicit)."""
        d = self.model_dump()
        d["cohort_filters"] = sorted(
            [{**f, "value": sorted(f["value"]) if isinstance(f["value"], list) else f["value"]} for f in d["cohort_filters"]],
            key=lambda f: (f["variable"], f["op"], str(f["value"])))
        if d["ocmq_names"]:
            d["ocmq_names"] = sorted(d["ocmq_names"])
        return d


class ReportSpec(BaseModel):
    """Multi-display custom review report (Tier C requests)."""
    model_config = ConfigDict(extra="forbid")
    title: str = "Custom Safety Review Report"
    displays: list[ARSModificationSpec] = Field(min_length=1, max_length=12)
    include_narratives: bool = True
    formats: list[Literal["docx", "html"]] = Field(default_factory=lambda: ["docx", "html"])
