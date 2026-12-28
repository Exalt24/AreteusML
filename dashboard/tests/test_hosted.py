"""The one-process demo: the dashboard with the model inside it and no API."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
ROW = {
    "label": 11,
    "label_name": "card_arrival",
    "confidence": 0.97,
    "latency_ms": 8.0,
    "low_confidence": False,
    "alternatives": [],
    "prediction_id": "a" * 32,
}


@pytest.fixture
def hosted(monkeypatch):
    """The demo with a stand-in for the model, so no file is downloaded."""
    import sys

    sys.path.insert(0, str(Path(APP).parent))
    import local_model

    monkeypatch.setenv("IN_PROCESS_MODEL", "1")
    monkeypatch.setenv("WARM_MODEL", "0")  # a fresh import of the entry would otherwise fetch the real model
    monkeypatch.setattr(local_model, "classify", lambda messages: [{**ROW, "text": m} for m in messages])
    monkeypatch.setattr(local_model, "explain", lambda message: {"words": [], "words_left_out": 0})
    return local_model


def press(at, label):
    next(b for b in at.button if b.label == label).click().run()


def test_predicts_without_an_api(hosted):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_area[0].input("where is my card")
    press(at, "Predict")

    assert not at.exception and not at.error
    assert any(m.value == "Card arrival" for m in at.metric)
    assert "not stored" in " ".join(c.value for c in at.sidebar.caption)


def test_a_model_that_cannot_be_loaded_is_said_plainly(hosted, monkeypatch):
    def broken(messages):
        raise OSError("no network")

    monkeypatch.setattr(hosted, "classify", broken)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_area[0].input("where is my card")
    press(at, "Predict")

    assert not at.exception
    assert "could not be loaded" in at.error[0].value


def test_a_correction_is_kept_for_the_visit_only(hosted):
    at = AppTest.from_file(APP, default_timeout=30)
    at.query_params["page"] = "Feedback"
    at.session_state["issued"] = {"a" * 32}
    at.run()
    at.text_input[0].input("a" * 32)
    at.selectbox[0].set_value((11, "card_arrival"))
    press(at, "Submit Feedback")

    assert not at.exception
    assert at.success[0].value == "Correction noted."
    assert "does not store them" in " ".join(i.value for i in at.info)


def test_one_long_list_does_not_hold_the_model_between_messages(monkeypatch):
    import sys
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(APP).parent))
    import local_model

    from backend.app.services import inference

    held = []

    def stand_in(data, message):
        held.append(local_model._busy.locked())
        return SimpleNamespace(label=11, confidence=0.9, label_name="card_arrival", latency_ms=1.0, alternatives=[])

    monkeypatch.setattr(local_model, "model", dict)
    monkeypatch.setattr(inference, "classify_text", stand_in)
    free = []
    monkeypatch.setattr(local_model.time, "sleep", lambda seconds: free.append(not local_model._busy.locked()))

    assert len(local_model.classify(["a", "b", "c"])) == 3
    assert held == [True, True, True]
    assert free == [True, True, True]


def test_an_id_this_visit_never_got_is_refused(hosted):
    at = AppTest.from_file(APP, default_timeout=30)
    at.query_params["page"] = "Feedback"
    at.run()
    at.text_input[0].input("0123456789abcdef" * 2)
    at.selectbox[0].set_value((11, "card_arrival"))
    press(at, "Submit Feedback")

    assert not at.success
    assert "No answer from this visit has that ID" in at.warning[0].value


def test_explaining_a_long_message_frees_the_model_between_runs(monkeypatch):
    import sys

    sys.path.insert(0, str(Path(APP).parent))
    import local_model
    import numpy as np

    from backend.app.services import inference

    held = []

    def stand_in(data, text):
        held.append(local_model._busy.locked())
        return np.array([0.1, 0.9])

    monkeypatch.setattr(local_model, "model", dict)
    monkeypatch.setattr(inference, "get_model", dict)
    monkeypatch.setattr(inference, "intent_probabilities", stand_in)
    free = []
    monkeypatch.setattr(local_model.time, "sleep", lambda seconds: free.append(not local_model._busy.locked()))

    assert len(local_model.explain("one two three")["words"]) == 3
    assert held == [True] * 4
    assert free == [True] * 4


def test_a_correction_can_go_back_to_an_earlier_choice(hosted):
    at = AppTest.from_file(APP, default_timeout=30)
    at.query_params["page"] = "Feedback"
    at.session_state["issued"] = {"a" * 32}
    at.run()
    at.text_input[0].input("a" * 32)
    for choice in ((11, "card_arrival"), (32, "exchange_rate"), (11, "card_arrival")):
        at.selectbox[0].set_value(choice)
        press(at, "Submit Feedback")
        assert at.success, choice
        assert at.session_state["corrected_to"]["a" * 32] == choice[1]

    press(at, "Submit Feedback")
    assert "already saved" in at.info[0].value


ENTRY = Path(APP).parents[1] / "hosted" / "streamlit_app.py"


def test_the_hosted_page_loads_the_model_once_it_is_up(hosted, monkeypatch):
    loaded = []
    monkeypatch.setenv("WARM_MODEL", "1")
    monkeypatch.setattr(hosted, "model", lambda: loaded.append(True))
    at = AppTest.from_file(str(ENTRY), default_timeout=30).run()

    assert not at.exception
    assert loaded == [True]


def test_a_model_that_cannot_be_loaded_ahead_leaves_the_page_whole(hosted, monkeypatch):
    def broken():
        raise OSError("no network")

    monkeypatch.setenv("WARM_MODEL", "1")
    monkeypatch.setattr(hosted, "model", broken)
    at = AppTest.from_file(str(ENTRY), default_timeout=30).run()

    assert not at.exception
    assert any(b.label == "Predict" for b in at.button)


@pytest.fixture
def modules_put_back():
    """Dropping the backend and importing it again registers its metrics twice for whatever test runs next."""
    import sys

    saved = dict(sys.modules)
    yield
    sys.modules.update(saved)


def test_new_code_replaces_the_modules_the_host_had_already_imported(hosted, monkeypatch, modules_put_back):
    import sys

    cleared = []
    monkeypatch.setattr(hosted.model, "clear", lambda: cleared.append(True))
    at = AppTest.from_file(str(ENTRY), default_timeout=30).run()
    first = sys.modules["app"]

    model_code = sys.modules["ml.int8"]
    at.run()
    assert sys.modules["app"] is first  # nothing changed, so nothing is imported again
    assert not cleared

    sys.areteus_stamp = 0.0  # as if a push had landed since the last run
    at.run()
    assert not at.exception
    assert sys.modules["app"] is not first
    assert sys.modules.get("ml.int8") is not model_code  # the model's own code is pulled by the host too
    assert cleared == [True]  # or the old model would stay in memory beside the new one


def test_two_visitors_arriving_after_a_change_both_get_through(tmp_path, monkeypatch):
    import ast
    import gc
    import sys
    import threading
    import time
    from types import ModuleType

    class Slow(ModuleType):
        def __getattribute__(self, name):
            if name == "__file__":
                time.sleep(0.2)  # long enough for the second visitor to be in the same pass
            return super().__getattribute__(name)

    source = tmp_path / "dashboard" / "slow_module.py"
    source.parent.mkdir()
    source.write_text("", encoding="utf-8")
    module = Slow("slow_module")
    module.__file__ = str(source)
    monkeypatch.setitem(sys.modules, "slow_module", module)
    monkeypatch.delitem(sys.modules, "local_model", raising=False)
    monkeypatch.setattr(sys, "areteus_stamp", 0.0, raising=False)

    tree = ast.parse(ENTRY.read_text(encoding="utf-8"))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
    space = {"ROOT": tmp_path, "Path": Path, "gc": gc, "sys": sys, "threading": threading}
    exec(compile(ast.Module([function], []), str(ENTRY), "exec"), space)  # noqa: S102 - our own file's function

    failures = []

    def visit():
        try:
            space["drop_stale_modules"]()
        except Exception as exc:  # the thread would otherwise swallow it
            failures.append(exc)

    visitors = [threading.Thread(target=visit) for _ in range(2)]
    for visitor in visitors:
        visitor.start()
    for visitor in visitors:
        visitor.join()

    assert not failures
    assert "slow_module" not in sys.modules
