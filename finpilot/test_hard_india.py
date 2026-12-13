"""Regression tests for the R30 calculators, generator and held-out gate."""

import json
from collections import Counter

import pytest

if __package__:
    from .fintools import call_tool, equity_capital_gains, income_tax
    from .gen_hard_india import CONDITIONAL_COUNTS, build_items, self_check
    from .hard_india_overlap import audit_corpus
else:
    from fintools import call_tool, equity_capital_gains, income_tax
    from gen_hard_india import CONDITIONAL_COUNTS, build_items, self_check
    from hard_india_overlap import audit_corpus


@pytest.mark.parametrize(
    ("gross", "slab_tax", "surcharge", "relief", "cess", "total"),
    [
        (5_150_000, 1_342_500, 70_000, 64_250, 56_500, 1_469_000),
        (10_250_000, 2_872_500, 421_250, 9_625, 131_750, 3_425_500),
    ],
)
def test_income_tax_department_surcharge_examples(gross, slab_tax, surcharge, relief, cess, total):
    # ITD old-regime illustrations, with the salary standard deduction added to the stated taxable income.
    # https://wmstatic-prd.incometaxindia.gov.in/web/guest/w/what-is-marginal-relief-and-how-it-is-computed-
    result = income_tax(gross, "old", include_surcharge=True)
    assert result["tax_on_slabs"] == slab_tax
    assert result["surcharge"] == surcharge
    assert result["surcharge_relief"] == relief
    assert result["cess"] == cess
    assert result["total_tax"] == total
    assert "error" in json.loads(call_tool("income_tax", {"gross_salary": gross, "regime": "old"}))


@pytest.mark.parametrize(
    ("regime", "deduction", "base_total"),
    [
        ("new", 75_000, 1_123_200),
        ("old", 50_000, 1_365_000),
    ],
)
def test_salary_surcharge_starts_above_taxable_threshold(regime, deduction, base_total):
    boundary = 5_000_000 + deduction
    at_boundary = income_tax(boundary, regime, include_surcharge=True)
    above = income_tax(boundary + 100, regime, include_surcharge=True)
    assert at_boundary["taxable_income"] == 5_000_000
    assert at_boundary["surcharge"] == 0
    assert at_boundary["total_tax"] == base_total
    assert above["surcharge"] == 70
    assert above["total_tax"] == base_total + 100


@pytest.mark.parametrize(
    ("cost", "fmv", "sale", "deemed", "gain"),
    [
        (100, 200, 250, 200, 50),
        (100, 200, 150, 150, 0),
        (100, 50, 150, 100, 50),
        (100, 200, 50, 100, -50),
    ],
)
def test_cbdt_grandfathering_worked_examples(cost, fmv, sale, deemed, gain):
    # CBDT FAQ on LTCG, Q7, scenarios 1 through 4 (cost and gain only).
    # https://www.incometaxindia.gov.in/documents/20117/14614766/FAQ-on-LTCG.pdf/ee01c0b5-ce30-d9b6-2a63-4b3b48b86ae8#page=3
    result = equity_capital_gains(cost, sale, 110, fmv_2018=fmv)
    assert (result["deemed_cost"], result["gain"]) == (deemed, gain)


@pytest.mark.parametrize(
    ("gain", "months", "loss", "loss_term", "offset", "unabsorbed"),
    [
        (19_000, 13, 25_000, "short", 19_000, 6_000),
        (30_000, 13, 100_000, "long", 30_000, 70_000),
        (140_000, 12, 100_000, "long", 0, 100_000),
        (125_000, 13, 65_000, "short", 65_000, 0),
    ],
)
def test_icai_capital_loss_worked_examples(gain, months, loss, loss_term, offset, unabsorbed):
    # ICAI Income Tax chapter 5, printed pages 5.11, 5.33 and 5.46 (capital-gains component only).
    # https://resource.cdn.icai.org/87172bos-aps1794-ch5.pdf#page=11
    result = equity_capital_gains(500_000, 500_000 + gain, months, capital_loss=loss, loss_term=loss_term)
    assert result["gain"] == gain - offset
    assert result["loss_set_off"] == offset
    assert result["unabsorbed_loss"] == unabsorbed
    assert result["can_set_off"] == bool(offset)


def test_set_off_reduces_gain_before_annual_equity_exemption():
    result = equity_capital_gains(
        500_000,
        625_000,
        13,
        other_ltcg_this_year=100_000,
        capital_loss=65_000,
        loss_term="short",
    )
    assert result["gain"] == 60_000
    assert result["taxable_gain"] == 35_000
    assert result["total_tax"] == 4_550


@pytest.mark.parametrize(
    "args",
    [
        {"fmv_2018": -10},
        {"capital_loss": 10},
        {"loss_term": "long"},
        {"loss_term": "medium", "capital_loss": 10},
    ],
)
def test_invalid_extension_arguments_fail_loudly(args):
    with pytest.raises(ValueError):
        equity_capital_gains(100, 200, 13, **args)


@pytest.mark.parametrize("seed", [3501, 3502])
def test_r30_counts_and_frozen_scorer_replay(seed):
    items = build_items(seed)
    assert len({item["id"] for item in items}) == 300
    assert Counter(item["family"] for item in items) == dict(
        zip("ABCDEFGHI", (40, 30, 35, 30, 45, 40, 35, 30, 15), strict=True)
    )
    assert Counter(item["tier"] for item in items) == {"T1": 90, "T2": 120, "T3": 90}
    assert Counter(item["extension"] for item in items if item["extension"]) == CONDITIONAL_COUNTS
    assert len({item["turns"][0]["user"] for item in items}) == 300
    assert items == build_items(seed)
    replay = self_check(items)
    assert replay["reference_items_passed"] == 300
    assert replay["reference_turns_passed"] == replay["turns"] == 340
    assert replay["nonsense_items_passed"] == replay["items_requiring_additional_review_checks"] == 55
    scorable = [item for item in items if all(turn["gold"] for turn in item["turns"])]
    assert len(scorable) == 245
    assert self_check(scorable)["nonsense_items_passed"] == 0


def test_r30_edges_and_chain():
    items = {item["id"].rsplit("-", 1)[-1]: item for item in build_items(3501)}
    assert items["A01"]["turns"][0]["gold"]["total_tax"] == 0
    assert items["A02"]["turns"][0]["gold"]["total_tax"] == 0
    assert all("deemed purchase cost" in items[f"E{index:02d}"]["turns"][0]["user"] for index in range(1, 16))
    comparisons = [items[f"C{index:02d}"]["turns"][0] for index in range(1, 36)]
    assert any(turn["gold"]["old_total_tax"] == turn["gold"]["new_total_tax"] for turn in comparisons)
    assert {turn["choice"] for turn in comparisons} == {"new", "old", None}
    correction = items["G05"]["turns"]
    assert [turn["choice"] for turn in correction] == ["old", "new"]
    turn = items["I01"]["turns"][0]
    assert [call["name"] for call in turn["calls"]] == ["hra_exemption", "income_tax"]
    assert turn["calls"][1]["args"]["hra_exemption"] == turn["gold"]["hra_exemption"]


def test_overlap_gate_checks_followups_and_canonical_calls(tmp_path):
    first = "Please spell the transaction label correctly before printing."
    second = "Correct that invoice amount to ₹1,25,000 and then recalculate."
    rows = [
        {
            "id": "shared",
            "messages": [
                {"role": "user", "content": first},
                {"role": "assistant", "content": ""},
                {"role": "user", "content": "Correct that invoice amount to 875000 and then recalculate."},
            ],
        },
        {
            "messages": [
                {"role": "user", "content": "An unrelated bank question"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "fd_maturity",
                                "arguments": '{"principal": 1000.0, "annual_rate_pct": 5, "years": 2}',
                            }
                        }
                    ],
                },
            ]
        },
    ]
    path = tmp_path / "train.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    exact_call = {
        "name": "fd_maturity",
        "args": {
            "principal": 1000,
            "annual_rate_pct": 5,
            "years": 2,
            "compounding": "quarterly",
        },
    }
    result = audit_corpus(
        [
            {"id": "shared", "turns": [{"user": first, "calls": []}, {"user": second, "calls": []}]},
            {"id": "call-only", "turns": [{"user": "I have a time deposit.", "calls": [exact_call]}]},
        ],
        path,
        kind="train",
    )
    assert not result["passed"]
    assert result["shared_id_items"] == 1
    assert result["shared_template_and_numbers_items"] == 1
    assert result["masked_exact_items"] == 1
    assert result["shared_call_items"] == 1
    assert result["jaccard_threshold_items"] == 1
    assert result["max_number_masked_word_5gram_jaccard"] == 1
