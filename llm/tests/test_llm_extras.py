"""Tests for the preference, synthetic-data, receipt and mixture-of-experts helpers. No model download, no GPU."""

from __future__ import annotations

import json
import math

import pandas as pd
import pytest

from llm.moe_stats import active_fraction
from llm.prefs import held_out_rows, pairs_from_answers
from llm.receipts import digits, norm_name, parse_json, predicted_fields, score, truth_fields
from llm.synth import parse_messages
from ml.training.labels import LABEL_NAMES


class FakeTok:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
        return "".join(f"<{m['role']}>{m['content']}" for m in msgs) + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_pairs_are_made_only_from_wrong_answers_and_keep_the_wrong_text():
    texts = ["a", "b", "c"]
    gold = [0, 1, 2]
    answers = [LABEL_NAMES[0], "something else", f" {LABEL_NAMES[2]}\n"]
    pairs = pairs_from_answers(texts, gold, answers)
    assert pairs == [{"text": "b", "chosen": LABEL_NAMES[1], "rejected": "something else"}]


def test_held_out_rows_exclude_exactly_the_rows_the_qlora_run_trained_on():
    df = pd.DataFrame({"text": [f"t{i}" for i in range(50)], "label": [i % 5 for i in range(50)]})
    used = df.sample(10, random_state=42).index
    rest = held_out_rows(df, sft_rows=10)
    assert len(rest) == 40 and not set(used) & set(rest.index)


def test_dpo_loss_is_log_two_with_no_margin_and_falls_when_the_policy_prefers_the_chosen_answer():
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from llm.train_dpo import dpo_loss

    z = torch.zeros(4)
    loss, acc, margin = dpo_loss(z, z, z, z, beta=0.1)
    assert math.isclose(loss.item(), math.log(2), rel_tol=1e-5) and acc.item() == 0.0 and margin.item() == 0.0
    better, acc2, margin2 = dpo_loss(z + 5, z, z, z, beta=0.1)
    assert better.item() < loss.item() and acc2.item() == 1.0 and margin2.item() > 0
    worse, _, _ = dpo_loss(z, z + 5, z, z, beta=0.1)
    assert worse.item() > loss.item()


def test_dpo_pair_encoding_starts_the_answer_after_the_prompt_and_pads_with_a_mask_on_answer_tokens_only():
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from llm.train_dpo import encode_pair, pad_batch

    short, s_start = encode_pair(FakeTok(), "hi", "ab", max_len=10_000)
    longer, l_start = encode_pair(FakeTok(), "hi", "abcd", max_len=10_000)
    assert "".join(map(chr, short[s_start:])) == "ab<|im_end|>"
    ids, att, mask = pad_batch([(short, s_start), (longer, l_start)], pad=0, device="cpu")
    assert ids.shape == att.shape == mask.shape
    assert mask[0].sum().item() == len(short) - s_start and mask[1].sum().item() == len(longer) - l_start
    assert ids[0, -len(short) :].tolist() == short and ids[0, : -len(short)].eq(0).all()
    assert mask[0, -1] and mask[1, -1] and att[0].sum().item() == len(short)
    assert isinstance(ids, torch.Tensor)


def test_teacher_reply_parsing_keeps_clean_messages_and_returns_nothing_for_bad_json():
    good = json.dumps({"messages": ["My card has not arrived yet", " short ", "x" * 500, 7, "Where is my new card?"]})
    assert parse_messages(good) == ["My card has not arrived yet", "Where is my new card?"]
    assert parse_messages("not json") == []
    assert parse_messages('{"other": []}') == []


def test_train_rows_from_synthetic_jsonl_map_intent_names_to_label_ids(tmp_path):
    pytest.importorskip("peft")
    from llm.train_qlora import load_jsonl_rows

    p = tmp_path / "s.jsonl"
    p.write_text(
        "\n".join(json.dumps({"text": f"msg {i}", "label": LABEL_NAMES[i]}) for i in (3, 40)) + "\n", encoding="utf-8"
    )
    df = load_jsonl_rows(str(p))
    assert list(df["label"]) == [3, 40] and list(df["text"]) == ["msg 3", "msg 40"]


def test_receipt_number_and_name_normalising_and_json_extraction():
    assert digits("1,591,600") == digits("1591600") == "1591600"
    assert digits(None) == ""
    assert norm_name("Nasi Campur  (Large)") == "nasicampurlarge"
    assert parse_json('Here: {"total": "10"} done') == {"total": "10"}
    assert parse_json("no braces") is None and parse_json("{broken") is None and parse_json("[1, 2]") is None


def test_receipt_truth_scoring_counts_a_field_only_where_the_truth_has_it():
    gt = {
        "menu": [{"nm": "Ice Tea", "price": "15,000"}, {"nm": "Cake", "price": "20,000"}],
        "sub_total": {"subtotal_price": "35,000"},
        "total": {"total_price": "38,500"},
    }
    t = truth_fields(gt)
    assert t == {
        "item_count": 2,
        "total": "38500",
        "subtotal": "35000",
        "first_item_name": "icetea",
        "first_item_price": "15000",
    }
    pred = predicted_fields(
        {"total": "38.500", "subtotal": "36000", "items": [{"name": "ice tea", "price": 15000}, {"name": "x"}]}
    )
    res = score([t, {"total": "5", "item_count": 1}], [pred, {}])
    assert res["total"] == {"documents": 2, "correct": 1, "accuracy": 0.5}
    assert res["subtotal"] == {"documents": 1, "correct": 0, "accuracy": 0.0}
    assert res["tax"]["accuracy"] is None
    assert res["item_count"]["correct"] == 1 and res["first_item_name"]["correct"] == 1


def test_lenient_scoring_takes_the_intent_name_that_appears_first_in_a_chatty_reply():
    from llm.evaluate import first_intent_in

    i, j = LABEL_NAMES.index("card_linking"), LABEL_NAMES.index("card_arrival")
    assert first_intent_in("To link it, use the card_linking intent, not card_arrival.") == i
    assert first_intent_in("card_arrival") == j
    assert first_intent_in("I cannot tell") == -1
    # one name that is the start of another: the longer one wins when both start at the same place
    longer = [n for n in LABEL_NAMES if any(n != m and n.startswith(m) for m in LABEL_NAMES)]
    if longer:
        assert LABEL_NAMES[first_intent_in(longer[0])] == longer[0]


def test_active_parameter_share_of_a_mixture_of_experts_model():
    assert active_fraction(8, 64) == 0.125


def test_direct_scoring_counts_an_answer_that_is_not_a_name_as_wrong():
    from llm.score_direct import score

    answers = iter([LABEL_NAMES[0], "no idea", LABEL_NAMES[1]])
    result = score(lambda batch, _: [(next(answers), 1) for _ in batch], ["a", "b", "c"], [0, 0, 1], batch_size=2)

    assert result["accuracy"] == 0.6667
    assert result["not_an_intent_name"] == 1
    assert result["rows"] == 3
