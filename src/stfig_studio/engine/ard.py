"""CDISC Analysis Results Dataset (ARD) container.

Records follow the long "one statistic per row" layout used by the CDISC
Analysis Results Standard and by the R ``{cards}`` package:

``analysis_id, display_id, group1, group1_level, group2, group2_level,
variable, variable_level, stat_name, stat_label, stat``

Numbers are stored unrounded.  ``to_json`` emits a deterministic document
(sorted keys, no timestamps unless requested) so that two runs on the same
inputs produce byte-identical JSON.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from stfig_studio import __version__

ARD_COLUMNS = [
    "analysis_id", "display_id", "group1", "group1_level", "group2", "group2_level",
    "variable", "variable_level", "stat_name", "stat_label", "stat",
]


def _clean(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return int(v)
    try:
        import numpy as np
        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, np.floating):
            v = float(v)
    except ImportError:  # pragma: no cover
        pass
    if isinstance(v, float):
        if math.isnan(v):
            return None
        if math.isinf(v):
            return "Inf" if v > 0 else "-Inf"
        return v
    return str(v)


def dataframe_fingerprint(df: pd.DataFrame) -> str:
    """SHA-256 of a canonical CSV serialisation (for audit traceability)."""
    canon = df.reindex(sorted(df.columns), axis=1).to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


@dataclass
class ARD:
    display_id: str
    spec: dict[str, Any] = field(default_factory=dict)
    records: list[dict[str, Any]] = field(default_factory=list)
    inputs: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def add(self, analysis_id: str, variable: str, stat_name: str, stat: Any, *,
            group1: str | None = None, group1_level: Any = None,
            group2: str | None = None, group2_level: Any = None,
            variable_level: Any = None, stat_label: str | None = None) -> None:
        self.records.append({
            "analysis_id": analysis_id,
            "display_id": self.display_id,
            "group1": group1,
            "group1_level": _clean(group1_level),
            "group2": group2,
            "group2_level": _clean(group2_level),
            "variable": variable,
            "variable_level": _clean(variable_level),
            "stat_name": stat_name,
            "stat_label": stat_label or stat_name,
            "stat": _clean(stat),
        })

    def extend(self, other: ARD) -> None:
        self.records.extend(other.records)
        self.inputs.update(other.inputs)
        self.notes.extend(other.notes)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.records, columns=ARD_COLUMNS)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ard_version": "stfig-ard/1.0 (CDISC ARS-aligned)",
            "engine": f"stfig_studio {__version__}",
            "display_id": self.display_id,
            "analysis_spec": self.spec,
            "input_fingerprints": dict(sorted(self.inputs.items())),
            "notes": self.notes,
            "results": self.records,
        }

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, ensure_ascii=False)

    def get(self, **criteria: Any) -> Any:
        """Return the single ``stat`` matching all criteria (raises if not exactly one)."""
        hits = [r for r in self.records if all(r.get(k) == v for k, v in criteria.items())]
        if len(hits) != 1:
            raise KeyError(f"{len(hits)} ARD records match {criteria}")
        return hits[0]["stat"]
