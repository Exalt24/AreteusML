"""The attention pictures need attention weights, which the default attention code does not return."""

from unittest.mock import patch

import torch
from transformers import ModernBertConfig, ModernBertForSequenceClassification

from ml.explainability import attention_viz


def test_the_loaded_model_returns_its_attention(tmp_path):
    config = ModernBertConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_labels=3,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        cls_token_id=1,
        sep_token_id=2,
    )
    ModernBertForSequenceClassification(config).save_pretrained(tmp_path)

    with patch.object(attention_viz, "MODEL_DIR", tmp_path), patch.object(attention_viz, "AutoTokenizer"):
        model, _ = attention_viz.load_model()
    with torch.no_grad():
        outputs = model(input_ids=torch.tensor([[1, 5, 6, 2]]))

    assert len(outputs.attentions) == 2
