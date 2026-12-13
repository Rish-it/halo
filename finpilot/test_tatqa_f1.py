"""Check reporting against NExTplusplus/TAT-QA@870accc and the saved v7 calculate run."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from finpilot.public_eval import _evaluate, _summary
from finpilot.public_eval_calculate import _answer_text, _tatqa_answer
from finpilot.public_eval_data import Item
from finpilot.public_eval_finance import load_finance_scorers
from finpilot.rescore_tatqa import load_rerun_items, rescore


@pytest.fixture(scope="module")
def cache():
    if not (path := os.environ.get("FINPILOT_PUBLIC_EVAL_CACHE")):
        pytest.skip("Set FINPILOT_PUBLIC_EVAL_CACHE to the pinned public_eval assets")
    return Path(path)


@pytest.mark.parametrize("tools", ["none", "calculate"])
def test_tatqa_reports_f1_without_changing_pass(cache, tools):
    qa = {"question": "Which stock?", "answer_type": "span", "answer": ["common stock"], "scale": ""}
    items = [Item("tatqa", str(i), {"qa": qa, "paragraphs": [], "table": []}) for i in range(5)]

    def generate(_prompts, _batch, _turn):
        replies = []
        for text in ("common stock", "stock common", "stock", "nonsense", ""):
            reply = json.dumps({"answer": text, "scale": ""}) if tools == "none" and text else text
            replies.append({"reply": reply, "raw": reply, "finish_reason": "stop"})
        return replies

    rows = _evaluate("tatqa", items, generate, load_finance_scorers(cache), None, tools=tools)
    assert [row["correct"] for row in rows] == [True, False, False, False, False]
    assert [row["f1"] for row in rows] == [1.0, 1.0, 0.67, 0.0, 0.0]
    summary = _summary("tatqa", rows)
    assert summary["passed"] == 1 and summary["exact_match"] == 0.2
    assert summary["f1"] == summary["numeracy_f1"] == 2.67 / len(rows)


def test_tatqa_transport_error_withholds_both_metrics():
    summary = _summary("tatqa", [{"correct": False, "turns": [{"finish_reason": "transport_error", "f1": 0.0}]}])
    assert summary["exact_match"] is summary["f1"] is summary["numeracy_f1"] is None


def test_v7_taxonomy_spans_against_official_metric(cache):
    # Cover every span failure, including the 26 in the taxonomy, without selecting on F1.
    if not (path := os.environ.get("FINPILOT_V7_TATQA")):
        pytest.skip("Set FINPILOT_V7_TATQA to n06-v7-packed-r2/results/finance-calculate-v5.json")
    raw = Path(path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "4e59b1471b7cf10a2edb7939f7e2c05dccebc7db1ca6a28fd304af33f2875dff"
    report = json.loads(raw)
    items = load_rerun_items(cache)
    scorer = load_finance_scorers(cache)["tatqa"]
    rows = report["items"]["tatqa"]
    rows.reverse()
    summary, scores = rescore(report, "calculate", items, scorer)
    assert summary["passed"] == 174
    actual = dict(zip(items, scores, strict=True))
    metric = scorer()
    for row in rows:
        (turn,) = row["turns"]
        uid = row["id"]
        assert actual[uid] == turn["f1"]
        qa = items[uid].row["qa"]
        if row["correct"] or qa["answer_type"] not in ("span", "multi-span"):
            continue
        answer = _tatqa_answer(_answer_text(turn["reply"]))
        prediction = [] if "calculation" in turn else answer["answer"]
        metric(ground_truth=qa, prediction=prediction, pred_scale=answer["scale"])
        assert actual[uid] == metric.get_raw()[-1]["f1"], uid
    assert len(metric.get_raw()) == 60

    rows[0]["correct"] = not rows[0]["correct"]
    with pytest.raises(ValueError, match="EM changed"):
        rescore(report, "calculate", items, scorer)
    rows[0] = rows[1]
    with pytest.raises(ValueError, match="exactly once"):
        rescore(report, "calculate", items, scorer)
