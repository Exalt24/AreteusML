"""The heatmaps show what each word receives, because the model classifies from the mean of every token."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from ml.explainability.attention_viz import extract_attention  # noqa: E402 - only where torch is installed


class Words:
    """A tokenizer for two words between the start and end marks."""

    all_special_ids = (0, 3)

    def __call__(self, text, **kwargs):
        return {"input_ids": torch.tensor([[0, 1, 2, 3]])}

    def convert_ids_to_tokens(self, ids):
        return [{1: "\u0120card", 2: "\u0120lost"}[token] for token in ids]


def test_a_word_is_coloured_by_every_token_that_looks_at_it_not_only_the_first():
    # The first token looks only at "card" and the other three only at "lost"
    rows = torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0]])

    def model(**inputs):
        return SimpleNamespace(attentions=(rows[None, None],), logits=torch.tensor([[0.1, 0.9]]))

    scaled, tokens, label = extract_attention(model, Words(), "card lost")

    assert tokens == ["card", "lost"]
    assert scaled.tolist() == pytest.approx([0.0, 1.0])
    assert label == 1
