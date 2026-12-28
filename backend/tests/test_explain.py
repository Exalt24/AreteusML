"""The runner-up intents and the words an answer leans on, with a stand-in model."""

import numpy as np

from backend.app.services import inference


def fake_probabilities(model_data, text):
    """Three intents. The word "card" carries intent 1."""
    return np.array([0.1, 0.8, 0.1]) if "card" in text.split() else np.array([0.6, 0.2, 0.2])


def use_stand_in(monkeypatch):
    model = {"label_map": {"0": "other", "1": "card_arrival", "2": "change_pin"}}
    monkeypatch.setattr(inference, "get_model", lambda: model)
    monkeypatch.setattr(inference, "intent_probabilities", fake_probabilities)


def test_the_word_that_carries_the_answer_weighs_most(monkeypatch):
    use_stand_in(monkeypatch)
    result = inference.explain("where is card")
    assert result["label_name"] == "card_arrival"
    weights = {w["word"]: w["weight"] for w in result["words"]}
    assert weights == {"where": 0.0, "is": 0.0, "card": 0.6}


def test_a_long_message_says_how_many_words_were_skipped(monkeypatch):
    use_stand_in(monkeypatch)
    result = inference.explain("card " * (inference.MAX_EXPLAINED_WORDS + 5))
    assert len(result["words"]) == inference.MAX_EXPLAINED_WORDS
    assert result["words_left_out"] == 5


def test_alternatives_come_best_first(monkeypatch):
    use_stand_in(monkeypatch)
    result = inference.classify_text(inference.get_model(), "my card")
    assert result.alternatives[0]["label_name"] == "card_arrival"
    assert [a["confidence"] for a in result.alternatives] == [0.8, 0.1, 0.1]


def test_explain_without_a_model_is_503(test_client, monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("no model")

    monkeypatch.setattr(inference, "get_model", missing)
    response = test_client.post("/predict/explain", json={"text": "where is my card"})
    assert response.status_code == 503


def test_taking_a_word_out_keeps_the_line_breaks(monkeypatch):
    seen = []

    def probabilities(model_data, text):
        seen.append(text)
        return np.array([0.9, 0.1])

    monkeypatch.setattr(inference, "intent_probabilities", probabilities)
    monkeypatch.setattr(inference, "get_model", lambda: {"label_map": {}})

    inference.explain("Hi,\n\nmy card\nis gone")

    assert seen[1:] == [
        "my card\nis gone",
        "Hi,\n\ncard\nis gone",
        "Hi,\n\nmy\nis gone",
        "Hi,\n\nmy card\ngone",
        "Hi,\n\nmy card\nis",
    ]


def test_shouted_lines_are_lowered_and_ordinary_ones_are_not():
    assert inference.as_written("WHERE IS MY CARD? thanks") == "where is my card? thanks"
    assert inference.as_written("WHERE IS MY CARD?\nSent from my iPhone") == "where is my card?\nSent from my iPhone"
    assert inference.as_written("Where is my PIN?") == "Where is my PIN?"
    assert inference.as_written("12345 !!") == "12345 !!"


class Session:
    def get_inputs(self):
        return [type("Input", (), {"name": "input_ids"})()]

    def run(self, outputs, inputs):
        return [np.array([[2.0, 1.0]])]


def stand_in_tokenizer(monkeypatch):
    seen = []

    def tokenize(tokenizer, text, tensors):
        seen.append(text)
        return {"input_ids": np.zeros((1, 3))}

    monkeypatch.setattr(inference, "_tokenize", tokenize)
    model = {"tokenizer": None, "backend": "onnx", "session": Session(), "label_map": {}}
    monkeypatch.setattr(inference, "get_model", lambda: model)
    return seen, model


def test_the_model_is_handed_a_capitals_message_in_lower_case(monkeypatch):
    seen, model = stand_in_tokenizer(monkeypatch)
    inference.classify_text(model, "WHERE IS MY CARD")

    assert seen == ["where is my card"]


def test_taking_a_word_out_does_not_change_how_the_rest_is_read(monkeypatch):
    seen, _ = stand_in_tokenizer(monkeypatch)
    result = inference.explain("MY CARD pls")

    # Without "pls" the rest stays lowered, and the words are listed as typed.
    assert seen == ["my card pls", "card pls", "my pls", "my card"]
    assert [w["word"] for w in result["words"]] == ["MY", "CARD", "pls"]
