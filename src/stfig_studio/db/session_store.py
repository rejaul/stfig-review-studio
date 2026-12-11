"""Persistent review-session store (SQLAlchemy 2.x ORM).

Three tables give a reviewer workstation an audit trail that survives restarts:

* ``saved_templates``  - named, validated :class:`~stfig_studio.spec.ARSModificationSpec` JSON
* ``executed_runs``    - every executed display: spec JSON, display id, SHA-256 of the input datasets
                         (taken from the ARD ``input_fingerprints`` metadata), SHA-256 of the ARD JSON,
                         number of ARD records, UTC timestamp
* ``exported_reports`` - report exports: run ids, format (docx/html), filename, SHA-256 of the bytes

The database URL comes from ``STFIG_SESSION_DB`` (any SQLAlchemy URL); the default is a SQLite file
``data/stfig_sessions.sqlite`` under the project root.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import JSON, DateTime, Integer, String, create_engine, select
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from stfig_studio.spec import ARSModificationSpec

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = ROOT / "data" / "stfig_sessions.sqlite"


def default_url() -> str:
    return os.environ.get("STFIG_SESSION_DB") or f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _iso(dt: datetime) -> str:
    # SQLite returns naive datetimes; values are always written in UTC.
    return (dt if dt.tzinfo else dt.replace(tzinfo=UTC)).isoformat()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


class Base(DeclarativeBase):
    pass


class SavedTemplate(Base):
    __tablename__ = "saved_templates"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200), unique=True, nullable=False)
    spec: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "spec": self.spec, "created_at": _iso(self.created_at)}


class ExecutedRun(Base):
    __tablename__ = "executed_runs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    template_id: Mapped[str | None] = mapped_column(String(64))
    spec: Mapped[dict] = mapped_column(JSON, nullable=False)
    display_id: Mapped[str] = mapped_column(String(64), nullable=False)
    input_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    input_fingerprints: Mapped[dict] = mapped_column(JSON, nullable=False)
    ard_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    n_records: Mapped[int] = mapped_column(Integer, nullable=False)
    source: Mapped[str] = mapped_column(String(32), default="api", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "template_id": self.template_id, "spec": self.spec, "display_id": self.display_id,
                "input_sha256": self.input_sha256, "input_fingerprints": self.input_fingerprints,
                "ard_sha256": self.ard_sha256, "n_records": self.n_records, "source": self.source,
                "created_at": _iso(self.created_at)}


class ExportedReport(Base):
    __tablename__ = "exported_reports"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_ids: Mapped[list] = mapped_column(JSON, nullable=False)
    format: Mapped[str] = mapped_column(String(8), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "run_ids": list(self.run_ids), "format": self.format, "filename": self.filename,
                "sha256": self.sha256, "created_at": _iso(self.created_at)}


class TemplateExistsError(ValueError):
    pass


def ard_fingerprints(ard: Any) -> dict[str, Any]:
    """Audit fingerprints of an ARD object or its ``to_dict()`` form."""
    d = ard.to_dict() if hasattr(ard, "to_dict") else dict(ard)
    inputs = d.get("input_fingerprints") or {}
    return {"display_id": str(d.get("display_id", "")), "input_fingerprints": dict(inputs),
            "input_sha256": sha256_bytes(_canon(inputs).encode("utf-8")),
            "ard_sha256": sha256_bytes(_canon(d).encode("utf-8")), "n_records": len(d.get("results") or [])}


class SessionStore:
    """Thin repository over a SQLAlchemy engine; every method opens and closes its own session."""

    def __init__(self, url: str | None = None, *, echo: bool = False) -> None:
        self.url = url or default_url()
        u = make_url(self.url)
        kw: dict[str, Any] = {}
        if u.get_backend_name() == "sqlite":
            kw["connect_args"] = {"check_same_thread": False}
            if u.database and u.database != ":memory:":
                Path(u.database).parent.mkdir(parents=True, exist_ok=True)
        self.engine: Engine = create_engine(self.url, echo=echo, future=True, **kw)
        Base.metadata.create_all(self.engine)
        self._session = sessionmaker(self.engine, expire_on_commit=False)

    def dispose(self) -> None:
        self.engine.dispose()

    # ------------------------------------------------------------------ templates
    def save_template(self, name: str, spec: ARSModificationSpec | dict, *, overwrite: bool = False) -> dict[str, Any]:
        name = name.strip()
        if not name:
            raise ValueError("template name must not be empty")
        s = spec if isinstance(spec, ARSModificationSpec) else ARSModificationSpec.model_validate(spec)
        payload = s.model_dump(mode="json")
        with self._session() as ses:
            row = ses.scalar(select(SavedTemplate).where(SavedTemplate.name == name))
            if row is not None:
                if not overwrite:
                    raise TemplateExistsError(f"template {name!r} already exists")
                row.spec, row.created_at = payload, _utcnow()
            else:
                row = SavedTemplate(name=name, spec=payload)
                ses.add(row)
            try:
                ses.commit()
            except IntegrityError as e:  # concurrent insert of the same name
                ses.rollback()
                raise TemplateExistsError(f"template {name!r} already exists") from e
            return row.as_dict()

    def list_templates(self) -> list[dict[str, Any]]:
        with self._session() as ses:
            return [r.as_dict() for r in ses.scalars(select(SavedTemplate).order_by(SavedTemplate.name))]

    def get_template(self, name: str) -> dict[str, Any] | None:
        with self._session() as ses:
            r = ses.scalar(select(SavedTemplate).where(SavedTemplate.name == name))
            return r.as_dict() if r else None

    def load_spec(self, name: str) -> ARSModificationSpec:
        t = self.get_template(name)
        if t is None:
            raise KeyError(name)
        return ARSModificationSpec.model_validate(t["spec"])

    def delete_template(self, name: str) -> bool:
        with self._session() as ses:
            r = ses.scalar(select(SavedTemplate).where(SavedTemplate.name == name))
            if r is None:
                return False
            ses.delete(r)
            ses.commit()
            return True

    # ------------------------------------------------------------------ runs
    def record_run(self, ard: Any, spec: ARSModificationSpec | dict | None = None, *, source: str = "api") -> dict[str, Any]:
        fp = ard_fingerprints(ard)
        if spec is None:
            d = ard.to_dict() if hasattr(ard, "to_dict") else dict(ard)
            spec_json = d.get("analysis_spec") or {}
        else:
            spec_json = spec.model_dump(mode="json") if isinstance(spec, ARSModificationSpec) else dict(spec)
        with self._session() as ses:
            row = ExecutedRun(template_id=spec_json.get("template_id"), spec=spec_json, display_id=fp["display_id"],
                              input_sha256=fp["input_sha256"], input_fingerprints=fp["input_fingerprints"],
                              ard_sha256=fp["ard_sha256"], n_records=fp["n_records"], source=source)
            ses.add(row)
            ses.commit()
            return row.as_dict()

    def list_runs(self, limit: int | None = None) -> list[dict[str, Any]]:
        q = select(ExecutedRun).order_by(ExecutedRun.created_at.desc(), ExecutedRun.id.desc())
        if limit is not None:
            q = q.limit(limit)
        with self._session() as ses:
            return [r.as_dict() for r in ses.scalars(q)]

    def get_run(self, run_id: int) -> dict[str, Any] | None:
        with self._session() as ses:
            r = ses.get(ExecutedRun, run_id)
            return r.as_dict() if r else None

    # ------------------------------------------------------------------ reports
    def record_report(self, run_ids: list[int], fmt: str, filename: str, content: bytes) -> dict[str, Any]:
        if fmt not in ("docx", "html"):
            raise ValueError("format must be 'docx' or 'html'")
        with self._session() as ses:
            row = ExportedReport(run_ids=[int(i) for i in run_ids], format=fmt, filename=filename,
                                 sha256=sha256_bytes(content))
            ses.add(row)
            ses.commit()
            return row.as_dict()

    def list_reports(self, limit: int | None = None) -> list[dict[str, Any]]:
        q = select(ExportedReport).order_by(ExportedReport.created_at.desc(), ExportedReport.id.desc())
        if limit is not None:
            q = q.limit(limit)
        with self._session() as ses:
            return [r.as_dict() for r in ses.scalars(q)]


_STORES: dict[str, SessionStore] = {}
_LOCK = threading.Lock()


def get_store(url: str | None = None) -> SessionStore:
    """Process-wide store per URL (the URL is re-read from the environment on every call)."""
    u = url or default_url()
    with _LOCK:
        if u not in _STORES:
            _STORES[u] = SessionStore(u)
        return _STORES[u]


def reset_stores() -> None:
    with _LOCK:
        for s in _STORES.values():
            s.dispose()
        _STORES.clear()
