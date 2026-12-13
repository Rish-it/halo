"""SFT v5 corpus: the calculate tool, the public-dataset conversions, abstention rows and the overlap gate."""

import hashlib
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import build_v5 as b
import fintools
from fincalc import REPORT_TOOLS, calculate, call_calculate

TABLE = [
    ["", "2009", "2008"],
    ["net sales", "$ 1,200", "$ 1,000"],
    ["net sales", "$ 300", "$ 100"],
    ["margin", "12%", "( 4 )"],
    ["net loss", "$ -31 ( 31 )", "-5"],
]


def finqa_item(program, gold, question="what was the change in net sales?"):
    return {
        "id": "ABC/2015/page_10.pdf-1",
        "pre_text": ["net sales rose ."],
        "post_text": ["no other items ."],
        "table": TABLE,
        "qa": {"question": question, "program": program, "exe_ans": gold},
    }


class CalculateTests(unittest.TestCase):
    def test_finqa_program_semantics(self):
        self.assertEqual(calculate("subtract(5829, 5735), divide(#0, 5735)")["result"], 0.01639)
        self.assertEqual(calculate("multiply(2.5%, const_100)")["result"], 2.5)
        self.assertEqual(calculate("add(1,234, const_m1)")["result"], 1233.0)  # a comma inside a number is dropped
        self.assertEqual(calculate("greater(3, 2)")["result"], "yes")
        self.assertEqual(
            calculate("exp(2, 10), divide(#0, 4)")["steps"], ["exp(2, 10) = 1024.0", "divide(#0, 4) = 256.0"]
        )
        self.assertEqual(calculate("table_average(net sales, none)", {"net sales": [300, 100]})["result"], 200.0)

    def test_bad_programs_raise_and_the_call_reports_them(self):
        for program in (
            "modulo(3, 2)",
            "add(1, #0)",
            "divide(1, 0)",
            "add(1, 2) junk",
            "",
            "greater(2, 1), add(#0, 1)",
            "add(1, 2),add(#0, 1)",
            "exp(10, 1000)",
            "add(nan, 1)",
            "exp(-8, 0.5)",
        ):
            with self.subTest(program=program), self.assertRaises(ValueError):
                calculate(program)
        self.assertIn("error", json.loads(call_calculate({"program": "table_sum(x, none)"})))
        self.assertIn("error", json.loads(call_calculate({"program": "table_average(x, none)", "rows": {"x": []}})))
        self.assertEqual(json.loads(call_calculate('{"program": "add(1, 2)"}'))["result"], 3.0)
        for arguments in (
            {"program": "greater(nan, 1)"},
            {"program": "add(inf, 1)"},
            {"program": "table_sum(r, none)", "rows": ["r"]},
            {"program": "table_sum(r, none)", "rows": {"r": [1, float("nan")]}},
            {"program": "table_sum(r, none)", "rows": {"r": ["1"]}},
            {"program": ["add(1, 2)"]},
            {"program": "add(1, 2)", "extra": 1},
        ):
            with self.subTest(arguments=arguments):
                self.assertIn("error", json.loads(call_calculate(arguments)))

    def test_huge_rows_and_table_operands_other_than_none_are_errors(self):
        for arguments in (
            {"program": "table_sum(r, none)", "rows": {"r": [10**400]}},
            {"program": "table_sum(r, garbage)", "rows": {"r": [2, 3]}},
        ):
            with self.subTest(arguments=arguments):
                self.assertIn("error", json.loads(call_calculate(arguments)))

    def test_the_runtime_dispatches_calculate_without_declaring_it_to_the_india_prompt(self):
        # calculate dispatches through ALL_TOOLS only: not in the nine India TOOLS, not in the frozen India prompt.
        self.assertEqual(
            json.loads(fintools.call_tool("calculate", {"program": "add(2, 3)"}, tools=fintools.ALL_TOOLS))["result"],
            5,
        )
        self.assertIn(
            "error",
            json.loads(fintools.call_tool("calculate", {"program": "greater(nan, 1)"}, tools=fintools.ALL_TOOLS)),
        )
        self.assertNotIn("calculate", fintools.TOOLS)
        self.assertNotIn("calculate", [tool["function"]["name"] for tool in fintools.TOOL_SCHEMAS])

    def test_one_report_tool(self):
        self.assertEqual([tool["function"]["name"] for tool in REPORT_TOOLS], ["calculate"])


class ConversionTests(unittest.TestCase):
    def test_finqa_row_reads_the_last_repeated_label_and_quotes_the_result(self):
        row = b.finqa_row(finqa_item("table_sum(net sales, none), divide(#0, const_100)", 4.0))
        self.assertEqual(row["tools"], REPORT_TOOLS)
        self.assertEqual(row["reasoning_effort"], "none")
        call = row["messages"][2]["tool_calls"][0]["function"]
        self.assertEqual(
            call["arguments"],
            {"program": "table_sum(net sales, none), divide(#0, const_100)", "rows": {"net sales": [300.0, 100.0]}},
        )
        self.assertEqual(json.loads(row["messages"][3]["content"])["result"], 4.0)
        self.assertEqual(row["messages"][4]["content"], "The answer is 4.")
        self.assertIn("Table:\n | 2009 | 2008\nnet sales | $ 1,200", row["messages"][1]["content"])

    def test_finqa_gold_mismatch_and_bad_rows_are_rejected(self):
        with self.assertRaises(b.Rejected) as caught:
            b.finqa_row(finqa_item("subtract(1200, 1000)", 199.0))
        self.assertEqual(caught.exception.reason, "executed result disagrees with gold")
        with self.assertRaises(b.Rejected):
            b.finqa_row(finqa_item("table_max(margin, none)", 0.12))  # "( 4 )" is not a number to the executor

    def test_ratio_and_yes_no_answers(self):
        row = b.finqa_row(finqa_item("subtract(1200, 1000), divide(#0, 1000)", 0.2, "what percentage change?"))
        self.assertEqual(row["messages"][-1]["content"], "As a decimal ratio, the answer is 0.2.")
        row = b.finqa_row(finqa_item("greater(1200, 1000)", "yes", "did sales grow?"))
        self.assertEqual(row["messages"][-1]["content"], "Yes.")
        for question in ("what did the corporation earn?", "what was the duration of the operations?"):
            with self.subTest(question=question):  # whole words only: "corporation" holds "ratio"
                row = b.finqa_row(finqa_item("subtract(1200, 1000), divide(#0, 1000)", 0.2, question))
                self.assertEqual(row["messages"][-1]["content"], "The answer is 0.2.")
        for question in (
            "what is the ratio?",
            "what share of sales?",
            "in percentages?",
            "the change in %?",
            "what is the percentual increase?",
            "how much is that, percentually?",
            "what was the proportional increase?",
        ):
            with self.subTest(question=question):
                row = b.finqa_row(finqa_item("subtract(1200, 1000), divide(#0, 1000)", 0.2, question))
                self.assertEqual(row["messages"][-1]["content"], "As a decimal ratio, the answer is 0.2.")

    def test_units_follow_the_last_operation(self):
        cases = {
            ("subtract(57.3, 59.7)", -2.4, "what was the change in the percentage?"): "-2.4 percentage points",
            ("subtract(1200, 1000), multiply(#0, 2)", 400.0, "what share of sales doubled?"): "The answer is 400.",
            ("subtract(1200, 1000), divide(#0, 1000)", 0.2, "what share of sales?"): "decimal ratio",
        }
        for (program, gold, question), expected in cases.items():
            with self.subTest(program=program):
                self.assertIn(expected, b.finqa_row(finqa_item(program, gold, question))["messages"][-1]["content"])

    def test_a_lookup_must_come_from_the_year_asked(self):
        item = {
            "pre_text": [],
            "post_text": [],
            "table": TABLE,
            "annotation": {
                "dialogue_break": ["net sales in 2008?"],
                "turn_program": ["1000"],
                "exe_ans_list": [1000.0],
            },
        }
        self.assertEqual(b.convfinqa_row(item)["messages"][-1]["content"], "The report gives 1000.")
        item["annotation"]["dialogue_break"] = ["net sales in 2009?"]  # 1000 is the 2008 cell
        with self.assertRaises(b.Rejected) as caught:
            b.convfinqa_row(item)
        self.assertEqual(caught.exception.reason, "lookup cell is not for the year asked")

    def test_convfinqa_lookups_answer_directly_only_when_a_table_cell_holds_the_number(self):
        item = {
            "pre_text": ["cash was 206,588 in 2009 ."],
            "post_text": [],
            "table": TABLE,
            "annotation": {
                "dialogue_break": ["net sales in 2009?", "and the change from 2008?"],
                "turn_program": ["1200", "subtract(1200, 1000)"],
                "exe_ans_list": [1200.0, 200.0],
            },
        }
        row = b.convfinqa_row(item)
        roles = [m["role"] for m in row["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "user", "assistant", "tool", "assistant"])
        self.assertEqual(row["messages"][2]["content"], "The report gives 1200.")
        self.assertEqual(row["messages"][4]["tool_calls"][0]["id"], "call_1")
        negative = json.loads(json.dumps(item))
        negative["annotation"].update(turn_program=["-31", "add(-31, 1)"], exe_ans_list=[-31.0, -30.0])
        self.assertEqual(b.convfinqa_row(negative)["messages"][2]["content"], "The report gives -31.")
        for literal in ("206588", "31", "1201"):  # in the prose only, the cell's bracketed copy, nowhere
            item["annotation"]["turn_program"][0] = literal
            item["annotation"]["exe_ans_list"][0] = float(literal)
            with self.subTest(literal=literal), self.assertRaises(b.Rejected) as caught:
                b.convfinqa_row(item)
            self.assertEqual(caught.exception.reason, "lookup value is not a table cell")

    def test_derivation_programs(self):
        cases = {
            "(7,805 - 8,181)/8,181 ": "subtract(7805, 8181), divide(#0, 8181)",
            "90,735 / 4% ": "divide(90735, 4%)",
            "-5 + 3": "add(-5, 3)",
            "-(2 - 3) * 2": "subtract(2, 3), multiply(#0, const_m1), multiply(#1, 2)",
            "$1.5 x 2": "multiply(1.5, 2)",
        }
        for derivation, program in cases.items():
            with self.subTest(derivation=derivation):
                self.assertEqual(b.derivation_program(derivation), program)
        for derivation in ("2 ^ 3", "revenue - cost", "12", "(1 + 2"):
            with self.subTest(derivation=derivation), self.assertRaises(b.Rejected):
                b.derivation_program(derivation)

    def test_tatqa_rows(self):
        group = {
            "table": {"uid": "t", "table": [["", "2019"], ["Revenue", "24.6"]]},
            "paragraphs": [{"order": 2, "text": "Second."}, {"order": 1, "text": "Revenue was 2.3 later."}],
        }
        question = {
            "question": "What is the percentage change?",
            "answer": -90.65,
            "scale": "percent",
            "answer_type": "arithmetic",
            "derivation": "(2.3-24.6)/24.6",
        }
        row = b.tatqa_row(group, question)
        self.assertEqual(
            row["messages"][2]["tool_calls"][0]["function"]["arguments"]["program"],
            "subtract(2.3, 24.6), divide(#0, 24.6), multiply(#1, const_100)",
        )
        self.assertEqual(row["messages"][-1]["content"], "The answer is -90.65041%.")
        self.assertTrue(row["messages"][1]["content"].startswith("Report excerpts:\nRevenue was 2.3 later.\nSecond."))
        with self.assertRaises(b.Rejected):
            b.tatqa_row(group, {**question, "answer": -91.2})
        with self.assertRaises(b.Rejected):  # a gold written as a ratio under a percent scale is not accepted
            b.tatqa_row(group, {**question, "answer": -0.91})
        explicit = b.tatqa_row(group, {**question, "derivation": "(2.3-24.6)/24.6 * 100"})
        self.assertEqual(
            explicit["messages"][2]["tool_calls"][0]["function"]["arguments"]["program"],
            "subtract(2.3, 24.6), divide(#0, 24.6), multiply(#1, 100)",
        )
        mean = {**question, "scale": "", "answer": 77.51, "derivation": "(73.01 + 82.00)/2"}
        with self.assertRaises(b.Rejected):  # 77.505 rounds to 77.5 at the metric's two decimals
            b.tatqa_row(group, mean)
        span = b.tatqa_row(group, {**question, "answer_type": "span", "answer": ["24.6"], "scale": "million"})
        self.assertEqual([m["role"] for m in span["messages"]], ["system", "user", "assistant"])
        self.assertEqual(span["messages"][-1]["content"], "24.6 million")
        with self.assertRaises(b.Rejected):
            b.tatqa_row(group, {**question, "answer_type": "span", "answer": ["Cost"]})
        with self.assertRaises(b.Rejected) as caught:  # in the report, but in prose rather than a cell
            b.tatqa_row(group, {**question, "answer_type": "span", "answer": ["2.3"]})
        self.assertEqual(caught.exception.reason, "number in answer is not a table cell")
        text = b.tatqa_row(group, {**question, "answer_type": "span", "answer": ["Second."], "scale": ""})
        self.assertEqual(text["messages"][-1]["content"], "Second.")


class AbstentionTests(unittest.TestCase):
    def test_rows_declare_one_irrelevant_tool_and_call_nothing(self):
        rows = b.abstention_rows(320)
        self.assertEqual(len(rows), 320)
        self.assertEqual(len({json.dumps(row, sort_keys=True) for row in rows}), 320)
        irrelevant = [schema for schema, _ in b.IRRELEVANT_TOOLS]
        for row in rows:
            b.validate_new_row(row)
            self.assertIn(row["tools"][0], irrelevant)
            self.assertNotIn(row["tools"][0]["function"]["name"], {"calculate", "income_tax", "emi"})
            text = b.user_text(row) + row["messages"][-1]["content"]
            self.assertIsNone(re.search(r"\d{1,3},\d{3},\d{3}", text), text)  # rupees keep Indian grouping
            self.assertIsNone(re.search(r"dollar|euro|Social Security|401\(k\)", text), text)
            first = row["messages"][0]
            self.assertTrue(first["role"] == "user" or first["content"] == b.GENERIC_SYSTEM, first)
            self.assertNotIn("FinPilot", json.dumps(row))  # the India prompt's rows must call a tool
        self.assertGreater(sum("can't" in row["messages"][-1]["content"] for row in rows), 150)

    def test_answers_carry_no_numeral(self):
        for row in [*b.abstention_rows(400), *b.abstention_rows(40, held_out=True)]:
            self.assertIsNone(re.search(r"\d", row["messages"][-1]["content"]), row["messages"][-1]["content"])
        row = b.abstention_rows(1)[0]
        row["messages"][-1]["content"] = "Water boils at 100 °C."
        with self.assertRaises(ValueError):
            b.validate_new_row(row)

    def test_a_call_in_an_abstention_row_is_refused(self):
        row = b.abstention_rows(1)[0]
        row["messages"][-1]["tool_calls"] = [{"function": {"name": row["tools"][0]["function"]["name"]}}]
        with self.assertRaises(ValueError):
            b.validate_new_row(row)


class ExtraTrainTests(unittest.TestCase):
    def call_row(self):
        result = fintools.call_tool("calculate", {"program": "add(1, 2)"}, tools=fintools.ALL_TOOLS)
        return {
            "messages": [
                {"role": "user", "content": "What is 1 plus 2?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_0",
                            "type": "function",
                            "function": {"name": "calculate", "arguments": {"program": "add(1, 2)"}},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_0", "name": "calculate", "content": result},
                {"role": "assistant", "content": "The answer is 3."},
            ],
            "tools": REPORT_TOOLS,
            "reasoning_effort": "none",
        }

    def test_extra_row_replays_and_tampering_is_refused(self):
        b.validate_extra_row(self.call_row())
        tampered = json.loads(json.dumps(self.call_row()))
        tampered["messages"][2]["content"] = '{"result": 4}'
        with self.assertRaises(ValueError):
            b.validate_extra_row(tampered)
        undeclared = json.loads(json.dumps(self.call_row()))
        undeclared["messages"][1]["tool_calls"][0]["function"]["name"] = "emi"
        with self.assertRaises(ValueError):
            b.validate_extra_row(undeclared)

    def test_json_protocol_row_is_checked_as_json(self):
        row = {
            "messages": [
                {"role": "user", "content": "What is 1 plus 2?"},
                {"role": "assistant", "content": '[{"name": "calculate", "arguments": {"program": "add(1, 2)"}}]'},
            ],
            "tools": REPORT_TOOLS,
            "reasoning_effort": "none",
        }
        b.validate_extra_row(row)
        row["messages"][-1]["content"] = '[{"name": "emi", "arguments": {}}]'
        with self.assertRaises(ValueError):
            b.validate_extra_row(row)

    def test_write_splits_preserves_short_decimal_arguments_through_the_loader(self):
        row = self.call_row()
        row["messages"][1]["tool_calls"][0]["function"]["arguments"] = {
            "weights": [0.35, 0.3, 0.6],
            "long": 34.593156999964606,
            "n": 8,
        }
        with tempfile.TemporaryDirectory() as tmp:
            b.write_splits(Path(tmp), {"train": {"b28_distill": [row]}, "test": {"abstention_test": [row]}})
            loaded = b.load_from_disk(Path(tmp) / "dataset")["train"][0]
        self.assertEqual(json.loads(loaded["messages"]), row["messages"])
        self.assertEqual(json.loads(loaded["tools"]), row["tools"])
        loaded_args = json.loads(loaded["messages"])[1]["tool_calls"][0]["function"]["arguments"]
        self.assertEqual(
            json.dumps(loaded_args), json.dumps(row["messages"][1]["tool_calls"][0]["function"]["arguments"])
        )

    def test_extra_pins_match_the_committed_shards_and_never_the_probe(self):
        for name, (relpath, digest, count) in b.EXTRA_TRAIN_FILES.items():
            with self.subTest(shard=name):
                self.assertNotIn("probe", relpath)
                path = Path(__file__).parent / "data" / relpath
                lines = path.read_bytes().splitlines()
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
                self.assertEqual(len(lines), count)
                for line in lines[:5]:
                    b.validate_extra_row(json.loads(line))


def word(i):
    """A word unique to `i` that survives number masking."""
    return "w" + "".join(chr(97 + int(digit)) for digit in str(i))


def user_row(*turns):
    return {"messages": [{"role": "user", "content": turn} for turn in turns], "tools": [], "reasoning_effort": "none"}


class GateTests(unittest.TestCase):
    PROSE = " ".join(f"word{i}" for i in range(60))

    def pool(self):
        pool = b.Pool()
        pool.add("finqa:XYZ/2010/page_5.pdf-2", ["XYZ/2010/page_5.pdf-2"], [TABLE], ["What was net sales in 2009?"])
        pool.add("convfinqa:held", ["Double_QRS/2011/page_9.pdf"], texts=["intro", self.PROSE + " in 2011"])
        return pool

    def test_ids_pages_tables_and_near_turns_are_hits(self):
        pool = self.pool()
        self.assertIsNone(pool.hit(["ABC/2015/page_1.pdf-1"], [[["a", "1"]]], ["What was cash in 2009?"]))
        cases = {
            "held-out id or filing page": (["Single_XYZ/2010/page_5.pdf-7"], [], ["q"]),
            "shares a table": (
                [],
                [
                    [
                        ["", "2009", "2008"],
                        ["Net Sales", "$1,200", "1000"],
                        ["net sales", "300", "100"],
                        ["margin", "12 %", "( 4 )"],
                        ["net loss", "-31 (31)", "-5"],
                        ["", "", ""],
                    ]
                ],
                ["q"],
            ),
            "repeats a prompt, digits masked": ([], [], ["What was net sales in 2015?"]),
            f"5-gram Jaccard >= {b.JACCARD_DROP}, numbers masked": (
                [],
                [],
                ["a new opening", self.PROSE + " in 1999"],
            ),
        }
        for reason, (ids, tables, texts) in cases.items():
            with self.subTest(reason=reason):
                self.assertEqual(pool.hit(ids, tables, texts), reason)
        self.assertEqual(b.page_of("Double_QRS/2011/page_9.pdf_3"), "QRS/2011/page_9.pdf")  # a B33 turn id
        self.assertIsNone(b.page_of("0009bd87a55c3494b46c041853bd6f10"))

    def test_the_same_task_without_the_report_is_a_hit(self):
        pool = b.Pool()
        task = ("what was the change in diluted shares from 2016 to 2017?", b.numbers("subtract(303.1, 314.7)"), -11.6)
        pool.add("finqa:LMT/2017/page_80.pdf-3", tasks=[task])
        row = b.finqa_row(
            finqa_item("subtract(303.1, 314.7)", -11.6, "what was the change in diluted shares from 2015 to 2016?")
        )
        self.assertEqual(
            pool.hit([], [], b.user_turns(row), b.row_tasks(row)), "same question over the same operands or answer"
        )
        other = b.finqa_row(
            finqa_item("subtract(1200, 1000)", 200.0, "what was the change in diluted shares from 2015 to 2016?")
        )
        self.assertIsNone(pool.hit([], [], b.user_turns(other), b.row_tasks(other)))
        self.assertEqual(
            b.numbers("($115,549+$90,253)/(2019-2017+1)"), b.numbers("add(115549, 90253), subtract(2019, 2017)") | {1}
        )

    def test_india_numbers_must_have_a_source(self):
        row = {
            "tools": [],
            "messages": [
                {"role": "user", "content": "Salary 12,00,000?"},
                {"role": "tool", "content": '{"tax": -355000}'},
                {
                    "role": "assistant",
                    "content": "A loss of ₹3,55,000 on ₹12,00,000 (Pune is one of the 8 metro cities of Rule 279).",
                },
            ],
        }
        self.assertEqual(b.unsourced_numbers(row), {"8", "279"})
        self.assertEqual(b.unsourced_numbers(b.reword_india(row)), set())

    def test_gate_raises_on_any_hit(self):
        pool = self.pool()
        clean = ("A/1/page_1.pdf-1", ["A/1/page_1.pdf-1"], [], user_row("unrelated question about tea"), 10)
        self.assertEqual(b.gate({"finqa": [clean]}, pool)["finqa"]["max_jaccard"], 0.0)
        leaked = ("B/1/page_1.pdf-1", ["B/1/page_1.pdf-1"], [], user_row("hello", self.PROSE), 10)
        with self.assertRaisesRegex(ValueError, "finqa row B/1/page_1.pdf-1: 5-gram Jaccard"):
            b.gate({"finqa": [clean, leaked]}, pool)

    def test_select_separates_test_from_train_by_content_and_caps_tokens(self):
        pool = self.pool()
        shared = [["", "2020"], ["shared row", "7"]]

        def item(key, *turns, tables=(), tokens=10):
            return (key, [key], list(tables), {**user_row(*turns), "tokens": tokens})

        candidates = {
            "finqa": [
                item("A/1/page_1.pdf-1", "x", self.PROSE),  # near a held-out turn
                ("D/1/page_1.pdf-1", ["D/1/page_1.pdf-1"], [], b.Rejected("executed result disagrees with gold")),
                item("C/1/page_1.pdf-1", "too long", tokens=b.MAX_ROW_TOKENS),
                *[
                    item(f"B/1/page_{i}.pdf-1", f"unique question {word(i)} {word(i)}q {word(i)}r", tables=[shared])
                    for i in range(1, 5)
                ],
                *[
                    item(f"E/1/page_{i}.pdf-1", f"other words about {word(i)} {word(i)}x {word(i)}y {word(i)}z")
                    for i in range(1, 30)
                ],
            ]
        }
        targets = (b.TEST_TARGETS, b.TRAIN_TARGETS)
        try:
            b.TEST_TARGETS, b.TRAIN_TARGETS = {"finqa": 3}, {"finqa": 20}
            train, test, drops, _ = b.select(candidates, pool, lambda row: row["tokens"])
            b.TRAIN_TARGETS = {"finqa": 40}
            with self.assertRaisesRegex(ValueError, "eligible rows for a quota of 40"):
                b.select(candidates, pool, lambda row: row["tokens"])
        finally:
            b.TEST_TARGETS, b.TRAIN_TARGETS = targets
        self.assertEqual(drops["finqa"][f"5-gram Jaccard >= {b.JACCARD_DROP}, numbers masked"], 1)
        self.assertEqual(drops["finqa"]["executed result disagrees with gold"], 1)
        self.assertEqual((len(test["finqa"]), len(train["finqa"])), (3, 20))
        test_pool = b.Pool()
        for key, ids, tables, row, _ in test["finqa"]:
            test_pool.add(key, ids, tables, b.user_turns(row))
        b.gate(train, test_pool)  # no train row shares a table with or comes near a test row
        if any(tables for *_, tables, _, _ in test["finqa"]):
            self.assertFalse(any(tables for *_, tables, _, _ in train["finqa"]))

    def test_india_rows_must_match_the_v2_schema(self):
        registry = [{"type": "function", "function": {"name": f"tool{i}"}} for i in range(b.INDIA_TOOL_COUNT)]
        call = {"id": "call_0", "type": "function", "function": {"name": "tool0", "arguments": {"x": 1}}}
        row = {
            "messages": [{"role": "assistant", "content": "", "tool_calls": [call]}],
            "tools": registry,
            "reasoning_effort": "none",
        }
        b.validate_india_rows([row], registry)
        string_args = json.loads(json.dumps(row))
        string_args["messages"][0]["tool_calls"][0]["function"]["arguments"] = '{"x": 1}'
        for bad in (
            string_args,
            {**row, "tools": json.dumps(registry)},
            {**row, "v4_family": "copy"},
            {k: v for k, v in row.items() if k != "reasoning_effort"},
        ):
            with self.assertRaises(ValueError):
                b.validate_india_rows([bad], registry)
        with self.assertRaises(ValueError):
            b.validate_india_rows([row], registry[:6])


@unittest.skipUnless(os.environ.get("FINPILOT_V5_SRC"), "set FINPILOT_V5_SRC to the pinned public release files")
class ReleaseTests(unittest.TestCase):
    """Every FinQA and ConvFinQA train program runs to its released answer; ConvFinQA loses only prose lookups."""

    def test_released_programs_execute_to_gold(self):
        src = Path(os.environ["FINPILOT_V5_SRC"])
        finqa = json.loads(b.read_pinned(src / "finqa-train.json", b.PUBLIC_FILES["finqa-train.json"][2]))
        rejected = [item for item in finqa if isinstance(b._attempt(b.finqa_row, item), b.Rejected)]
        for item in rejected:  # only programs that pass a table operation something other than none
            self.assertRegex(item["qa"]["program"], r"table_[a-z]+\([^,()]+, (?!none\))")
        b.read_pinned(src / "convfinqa.zip", b.PUBLIC_FILES["convfinqa.zip"][2])
        with ZipFile(src / "convfinqa.zip") as archive:
            conv = json.loads(archive.read("data/train.json"))
        reasons = {getattr(b._attempt(b.convfinqa_row, item), "reason", "kept") for item in conv}
        self.assertLessEqual(  # every program runs to gold; conversations go only for lookups
            reasons, {"kept", "lookup value is not a table cell", "lookup cell is not for the year asked"}
        )


if __name__ == "__main__":
    unittest.main()
