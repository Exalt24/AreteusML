"""Alerts go to the folder the API user can write to."""

from monitoring.alerts import AlertManager


def test_default_log_is_in_the_data_folder():
    assert AlertManager().alert_log_path.parts[0] == "data"


def test_low_confidence_is_saved(tmp_path):
    manager = AlertManager(alert_log_path=tmp_path / "alerts.jsonl")
    manager.check_all_alerts({"mean_confidence": 0.2})
    assert "confidence_drop" in (tmp_path / "alerts.jsonl").read_text()
