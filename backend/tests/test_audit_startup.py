"""The first two database writes can arrive together: neither may be lost."""

import asyncio
import threading
import time

from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.app.services import audit


def test_writes_arriving_together_on_a_new_database_are_all_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "_engine", None)
    monkeypatch.setattr(audit, "_sqlite_path", lambda: tmp_path / "audit.db")
    monkeypatch.setattr(audit.settings, "postgres_host", "")
    create_all = audit.Base.metadata.create_all

    def slow_create_all(engine):
        time.sleep(0.2)  # holds the setup open long enough for the others to arrive
        create_all(engine)

    monkeypatch.setattr(audit.Base.metadata, "create_all", slow_create_all)
    errors = []

    def save():
        try:
            asyncio.run(audit.log_feedback(prediction_id="p", correct_label=1))
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=save) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    with Session(audit._engine) as session:
        assert session.query(func.count(audit.FeedbackLog.id)).scalar() == 4
    audit._engine.dispose()
