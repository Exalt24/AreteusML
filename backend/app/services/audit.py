"""Audit logging service with SQLAlchemy models."""

import json
import threading
import uuid
from collections import Counter, OrderedDict
from datetime import UTC, datetime
from pathlib import Path

from fastapi.concurrency import run_in_threadpool
from loguru import logger
from sqlalchemy import Column, DateTime, Integer, String, Text, create_engine, func, text
from sqlalchemy.orm import DeclarativeBase, Query, Session

from backend.app.core.config import settings


class Base(DeclarativeBase):
    pass


class AuditLog(Base):
    __tablename__ = "audit_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    action = Column(String(50), nullable=False, index=True)
    details = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))


class FeedbackLog(Base):
    __tablename__ = "feedback_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    feedback_id = Column(String(64), unique=True, nullable=False)
    prediction_id = Column(String(64), nullable=False, index=True)
    correct_label = Column(Integer, nullable=False)
    correct_label_name = Column(String(100), nullable=True)
    comment = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))


_engine = None
_engine_lock = threading.Lock()


def _sqlite_path() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "audit.db"


def _connect():
    """Postgres when it is configured and answers, otherwise a local SQLite file. Tables included."""
    if settings.postgres_host:
        try:
            engine = create_engine(settings.database_url, pool_pre_ping=True, connect_args={"connect_timeout": 3})
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            Base.metadata.create_all(engine)
            return engine
        except Exception as e:
            logger.warning(f"PostgreSQL not available ({e}), using SQLite for audit logs")
    path = _sqlite_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{path}")
    Base.metadata.create_all(engine)
    return engine


def _get_engine():
    """The one engine. A prediction log and a correction can be the first writes at the same moment,
    so the setup runs once and nothing sees the engine before its tables exist."""
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = _connect()
    return _engine


# IDs this process handed out: a correction can arrive before the log of its prediction is written.
_issued: OrderedDict[str, None] = OrderedDict()
ISSUED_KEPT = 10_000


def remember(prediction_id: str) -> None:
    _issued[prediction_id] = None
    while len(_issued) > ISSUED_KEPT:
        _issued.popitem(last=False)


async def was_predicted(prediction_id: str) -> bool:
    """Whether the API ever gave out this ID. Raises when the log cannot be read."""
    if prediction_id in _issued:
        return True

    def work():
        needle = f'"prediction_id": {json.dumps(prediction_id)}'
        with Session(_get_engine()) as session:
            found = session.query(AuditLog.id).filter(AuditLog.details.contains(needle, autoescape=True))
            return found.first() is not None

    return await run_in_threadpool(work)


def log_prediction(text: str, prediction: dict):
    """Log a prediction to the audit table."""
    try:
        engine = _get_engine()
        with Session(engine) as session:
            entry = AuditLog(
                action="prediction",
                details=json.dumps({"text_preview": text[:200], "prediction": prediction}),
            )
            session.add(entry)
            session.commit()
    except Exception as e:
        logger.warning(f"Failed to log prediction: {e}")


async def log_feedback(
    prediction_id: str,
    correct_label: int,
    correct_label_name: str | None = None,
    comment: str | None = None,
) -> str:
    """Save a correction and return its ID. Raises when nothing was stored."""

    def work():
        feedback_id = uuid.uuid4().hex
        engine = _get_engine()
        with Session(engine) as session:
            fb = FeedbackLog(
                feedback_id=feedback_id,
                prediction_id=prediction_id,
                correct_label=correct_label,
                correct_label_name=correct_label_name,
                comment=comment,
            )
            session.add(fb)

            audit = AuditLog(
                action="feedback",
                details=json.dumps(
                    {
                        "feedback_id": feedback_id,
                        "prediction_id": prediction_id,
                        "correct_label": correct_label,
                    }
                ),
            )
            session.add(audit)
            session.commit()
        return feedback_id

    return await run_in_threadpool(work)


def _model_labels(session: Session, wanted: set[str]) -> dict[str, int]:
    """The intent the model gave each of these predictions: one pass over the log, newest first."""
    found: dict[str, int] = {}
    if not wanted:
        return found
    logged: Query = session.query(AuditLog.details).filter(AuditLog.action == "prediction").order_by(AuditLog.id.desc())
    for (details,) in logged.yield_per(1000):
        prediction = json.loads(details)["prediction"]
        if (prediction_id := prediction.get("prediction_id")) in wanted:
            found[prediction_id] = prediction.get("label")
            if len(found) == len(wanted):
                break
    return found


def _standing(session: Session) -> list:
    """The corrections that hold: the latest one for each prediction, unless it only repeats the model's
    own intent, which confirms the answer or takes an earlier correction back."""
    latest: Query = session.query(func.max(FeedbackLog.id)).group_by(FeedbackLog.prediction_id)
    rows: list = (
        session.query(FeedbackLog.prediction_id, FeedbackLog.correct_label, FeedbackLog.correct_label_name)
        .filter(FeedbackLog.id.in_(latest))
        .all()
    )
    said = _model_labels(session, {row.prediction_id for row in rows})
    return [row for row in rows if row.correct_label != said.get(row.prediction_id)]


async def get_feedback_stats() -> dict:
    """Get feedback statistics. Raises when they cannot be read."""

    def work():
        engine = _get_engine()
        with Session(engine) as session:
            standing = _standing(session)
            counts = Counter((row.correct_label, row.correct_label_name) for row in standing)
            return {
                "total_corrections": len(standing),
                "top_corrected_classes": [
                    {"label": label, "label_name": name or f"class_{label}", "count": count}
                    for (label, name), count in counts.most_common(10)
                ],
            }

    return await run_in_threadpool(work)


async def get_recent_audit_logs(limit: int = 50) -> list[dict]:
    """Get recent audit log entries."""

    def work():
        try:
            engine = _get_engine()
            with Session(engine) as session:
                entries = session.query(AuditLog).order_by(AuditLog.id.desc()).limit(limit).all()
                return [
                    {
                        "id": e.id,
                        "action": e.action,
                        "details": e.details,
                        "created_at": e.created_at.isoformat() if e.created_at else "",
                    }
                    for e in entries
                ]
        except Exception as e:
            logger.warning(f"Failed to get audit logs: {e}")
            return []

    return await run_in_threadpool(work)
