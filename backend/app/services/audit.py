"""Audit logging service with SQLAlchemy models."""

import json
import threading
import uuid
from collections import OrderedDict
from datetime import UTC, datetime
from pathlib import Path

from fastapi.concurrency import run_in_threadpool
from loguru import logger
from sqlalchemy import Column, DateTime, Integer, String, Text, create_engine, func, text
from sqlalchemy.orm import DeclarativeBase, Session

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


def _model_label(session: Session, prediction_id: str) -> int | None:
    """The intent the model gave for this prediction, from the audit log."""
    needle = f'"prediction_id": {json.dumps(prediction_id)}'
    row = (
        session.query(AuditLog.details)
        .filter(AuditLog.action == "prediction", AuditLog.details.contains(needle, autoescape=True))
        .first()
    )
    return json.loads(row[0])["prediction"].get("label") if row else None


def _standing(session: Session) -> list:
    """The corrections that still hold: the latest one for each prediction. One that only repeats the
    model's own intent, sent after another, has withdrawn that other and is not a correction itself."""
    latest = session.query(func.max(FeedbackLog.id)).group_by(FeedbackLog.prediction_id)
    changed = (
        session.query(func.max(FeedbackLog.id), FeedbackLog.prediction_id)
        .group_by(FeedbackLog.prediction_id)
        .having(func.count(FeedbackLog.id) > 1)
        .all()
    )
    withdrawn = [
        row_id
        for row_id, prediction_id in changed
        if session.get(FeedbackLog, row_id).correct_label == _model_label(session, prediction_id)
    ]
    return [FeedbackLog.id.in_(latest), FeedbackLog.id.not_in(withdrawn)]


async def get_feedback_stats() -> dict:
    """Get feedback statistics. Raises when they cannot be read."""

    def work():
        engine = _get_engine()
        with Session(engine) as session:
            standing = _standing(session)
            total = session.query(func.count(FeedbackLog.id)).filter(*standing).scalar() or 0

            top_classes = (
                session.query(
                    FeedbackLog.correct_label,
                    FeedbackLog.correct_label_name,
                    func.count(FeedbackLog.id).label("count"),
                )
                .filter(*standing)
                .group_by(FeedbackLog.correct_label, FeedbackLog.correct_label_name)
                .order_by(func.count(FeedbackLog.id).desc())
                .limit(10)
                .all()
            )

            return {
                "total_corrections": total,
                "top_corrected_classes": [
                    {"label": r[0], "label_name": r[1] or f"class_{r[0]}", "count": r[2]} for r in top_classes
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
