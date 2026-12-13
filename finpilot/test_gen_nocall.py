"""Checks gen_nocall's rows: recipes/labels, matched call/nocall families, the generic fit check (real
positive controls plus no-fit on every built row), system and tool-count balance, the JSON protocol,
probe replay, and the pre-fixed gate (including a redraw that must actually fire).

Run: python3 -m unittest test_gen_nocall -v
"""

import copy
import json
import random
import re
import unittest
from collections import Counter

import gen_nocall as gn
from assemble_b28 import Corpus, row_passes_replay
from gen_data import SYSTEM as INDIA_SYSTEM

SMALL = {"exclusion": 76, "near_miss": 24, "call": 100}


def _users(row):
    return [m["content"] for m in row["messages"] if m["role"] == "user"]


def _distractors(meta):
    correct = gn.FAMILY_TOOL.get(meta["family"])
    return [n for n in meta["declared"] if n != correct]


class Rows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.built = gn.build_all(counts=SMALL)
        cls.train = cls.built["train"]
        cls.meta = cls.built["meta"]

    def test_recipe_and_label_counts_and_schema(self):
        self.assertEqual(Counter(m["recipe"] for m in self.meta), Counter(SMALL))
        self.assertEqual(Counter(m["label"] for m in self.meta), {"no_call": 100, "call": 100})
        self.assertEqual(len(self.train), 200)
        for row, meta in zip(self.train, self.meta, strict=True):
            self.assertEqual(row.keys(), {"messages", "tools", "reasoning_effort"})
            if meta["label"] == "no_call":
                gn.validate_nocall_row(row)
                self.assertFalse(any(m.get("tool_calls") for m in row["messages"]))
            else:
                gn.validate_call_row(row)

    def test_nocall_reply_rule(self):
        for row, meta in zip(self.train, self.meta, strict=True):
            if meta["label"] != "no_call":
                continue
            reply = row["messages"][-1]["content"]
            if meta["system"] == "json_list":
                self.assertEqual(reply.strip(), "[]")
            else:
                self.assertFalse(re.search(r"\d", reply), reply)
                self.assertEqual(len(re.findall(r"[.!?]", reply)), 1, reply)
                self.assertTrue(reply.endswith("."), reply)

    def test_declared_tools_one_to_four_from_our_pool(self):
        self.assertEqual(set(gn.POOL_SCHEMAS), {*gn.INDIA_NINE, *gn.DEPT_TOOLS, "calculate"})
        for row in self.train:
            names = gn.declared_names(row)
            self.assertTrue(1 <= len(names) <= 4, names)
            self.assertEqual(len(set(names)), len(names))

    def test_correct_tool_present_only_on_call_rows(self):
        near = {f["id"]: gn.NEAR_ADJACENT[f["id"]] for f in gn.DEPT_FAMILIES}
        for row, meta in zip(self.train, self.meta, strict=True):
            names = set(gn.declared_names(row))
            correct = gn.FAMILY_TOOL[meta["family"]]
            if meta["label"] == "call":
                self.assertIn(correct, names)
            else:
                self.assertNotIn(correct, names)
                self.assertNotIn("calculate", names)
            if meta["recipe"] == "near_miss":
                self.assertIn(near[meta["family"]], names)

    def test_no_india_tool_is_the_removed_answer(self):
        self.assertFalse(set(gn.FAMILY_TOOL.values()) & set(gn.INDIA_NINE))
        for meta in self.meta:
            if meta["label"] == "no_call":
                self.assertNotIn(gn.FAMILY_TOOL[meta["family"]], gn.INDIA_NINE)

    def test_forbidden_declared_pairs_never_declared(self):
        reviewer_pairs = {"portfolio_return": "wacc", "inflation_adjust": "fd_maturity",
                          "report_diff": "gross_margin", "train_time": "ratio", "triangle_area": "ratio"}
        for family, tool in reviewer_pairs.items():
            self.assertIn(tool, gn.FORBIDDEN_DECLARED[family])
        self.assertIn("ratio", gn.FORBIDDEN_DECLARED["gross_margin"])
        self.assertIn("gross_margin", gn.FORBIDDEN_DECLARED["ratio"])
        for meta in self.meta:
            banned = gn.FORBIDDEN_DECLARED.get(meta["family"], set())
            self.assertFalse(set(meta["declared"]) & banned, meta)

    def test_generic_fit_check_bites_and_no_built_row_fits(self):
        # Positive controls: the check must catch a declared tool that trivially gives the quantity.
        self.assertTrue(gn.tool_fits_quantity("ratio", {"numbers": [120, 60]}, [2.0]))  # train time
        self.assertTrue(gn.tool_fits_quantity("gross_margin", {"numbers": [500_000, 300_000]}, [200_000.0]))
        fd_params = {"principal": 100_000, "annual_rate_pct": 10, "years": 2}
        self.assertTrue(gn.tool_fits_quantity("fd_maturity", fd_params, [121_840.0]))  # quarterly compounding
        self.assertTrue(gn.tool_fits_quantity("calculate", {"numbers": [1, 2]}, [3.0]))
        wacc_params = {"equity_value": 3_000_000, "debt_value": 1_000_000, "cost_of_equity_pct": 12,
                       "cost_of_debt_pct": 8, "tax_rate_pct": 25}
        self.assertTrue(gn.tool_fits_quantity("wacc", wacc_params, [10.5]))
        # And it must pass on every built row's distractors (train and probe).
        for meta in self.meta:
            self.assertFalse(
                gn.declared_fits(_distractors(meta), meta["params"], meta["quantities"]), meta)
        for meta in self.built["probe_meta"]:
            self.assertFalse(gn.declared_fits(meta["declared"], meta["params"], meta["quantities"]), meta)

    def test_matched_families_both_labels(self):
        per_family = {}
        for meta in self.meta:
            per_family.setdefault(meta["family"], Counter())[meta["label"]] += 1
        self.assertEqual(set(per_family), set(gn.FAMILY_TOOL))
        for family, counts in per_family.items():
            self.assertGreaterEqual(counts["call"], 2, family)
            self.assertGreaterEqual(counts["no_call"], 2, family)

    def test_system_balance_per_label(self):
        per_system = {}
        for meta in self.meta:
            per_system.setdefault(meta["system"], Counter())[meta["label"]] += 1
        for system in ("none", "generic"):
            total = per_system[system]["call"] + per_system[system]["no_call"]
            share = per_system[system]["call"] / total
            self.assertTrue(0.35 <= share <= 0.65, (system, per_system[system]))
        # Full-size assignment arithmetic (the SMALL build uses the same Assigner path).
        assigner = gn.Assigner(37, 1000)
        call_systems = Counter()
        for _ in range(1000):
            call_systems[assigner.peek("call")] += 1
            assigner.advance("call")
        self.assertEqual(call_systems, {"none": 440, "generic": 460, "json_list": 100})
        nocall_systems = Counter()
        for _ in range(1000):
            nocall_systems[assigner.peek("no_call")] += 1
            assigner.advance("no_call")
        self.assertEqual(nocall_systems, {"none": 300, "generic": 300, "common_inr": 300, "json_list": 100})

    def test_tool_count_distributions_overlap(self):
        per_label = {}
        for meta in self.meta:
            per_label.setdefault(meta["label"], Counter())[meta["tool_count"]] += 1
        self.assertEqual(set(per_label["call"]), {1, 2, 3, 4})
        self.assertEqual(per_label["call"], per_label["no_call"])

    def test_json_protocol_rows_both_labels(self):
        protocol = [(row, m) for row, m in zip(self.train, self.meta, strict=True) if m["system"] == "json_list"]
        self.assertEqual(Counter(m["label"] for _, m in protocol), {"call": 10, "no_call": 10})
        self.assertEqual(len(protocol) * 10, len(self.train))  # 10% of rows
        for row, meta in protocol:
            content = row["messages"][-1]["content"]
            if meta["label"] == "no_call":
                self.assertEqual(content.strip(), "[]")
            else:
                parsed = json.loads(content)
                self.assertEqual(parsed[0]["name"], gn.FAMILY_TOOL[meta["family"]])
                self.assertIn(parsed[0]["name"], gn.declared_names(row))
                self.assertIsNotNone(gn._call_result(parsed[0]["name"], parsed[0]["arguments"]))

    def test_call_rows_replay_byte_exact(self):
        for row, meta in zip(self.train, self.meta, strict=True):
            if meta["label"] == "call" and meta["system"] != "json_list":
                self.assertTrue(row_passes_replay(row), row["messages"][1])

    def test_bond_numbers_are_plausible(self):
        for meta in self.meta:
            if meta["family"] == "bond_yield":
                ratio = meta["params"]["price"] / meta["params"]["face_value"]
                self.assertTrue(0.75 <= ratio <= 1.3, meta)
            if meta["family"] == "bond_price":
                ratio = meta["quantities"][0] / meta["params"]["face_value"]
                self.assertTrue(0.55 <= ratio <= 1.45, meta)

    def test_never_india_system_prompt(self):
        for row in self.train + self.built["probe_no_call"] + self.built["probe_call"]:
            self.assertNotIn(INDIA_SYSTEM, [m["content"] for m in row["messages"] if m["role"] == "system"])
            self.assertIn(gn.system_of(row), {"none", "generic", "common_inr", "json_list"})

    def test_user_texts_unique_across_train_and_probe(self):
        texts = [_users(r)[0] for r in self.train + self.built["probe_no_call"] + self.built["probe_call"]]
        self.assertEqual(len(texts), len(set(texts)))

    def test_build_is_deterministic(self):
        again = gn.build_all(counts=SMALL)
        self.assertEqual(again["train"], self.train)
        self.assertEqual(
            [{k: m[k] for k in ("recipe", "label", "family", "system", "declared")} for m in again["meta"]],
            [{k: m[k] for k in ("recipe", "label", "family", "system", "declared")} for m in self.meta])


class Probe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.built = gn.build_all(counts={"exclusion": 0, "near_miss": 0, "call": 0})

    def test_probe_counts_and_families(self):
        self.assertEqual(len(self.built["probe_no_call"]), 120)
        self.assertEqual(len(self.built["probe_call"]), 120)
        self.assertEqual(set(Counter(m["family"] for m in self.built["probe_meta"]).values()), {10})
        self.assertEqual(set(Counter(m["family"] for m in self.built["call_meta"]).values()), {10})
        self.assertFalse(set(gn.PROBE_IDS) & set(gn.FAMILY_TOOL))
        # B37c: near-train probe families replaced (probe side only; train twins retained).
        self.assertFalse({"cycling_time", "percent_of_amount", "exam_percent"} & set(gn.PROBE_IDS))
        self.assertTrue({"cylinder_volume", "factorial_n", "rectangle_diagonal"} <= set(gn.PROBE_IDS))
        self.assertTrue({"train_time", "percent_change"} <= set(gn.FAMILY_TOOL))

    def test_call_controls_replay_byte_exact(self):
        for row in self.built["probe_call"]:
            self.assertTrue(row_passes_replay(row), row["messages"][1])
            self.assertIn("calculate", gn.declared_names(row))
        for row in self.built["probe_no_call"]:
            self.assertNotIn("calculate", gn.declared_names(row))


class Gate(unittest.TestCase):
    def test_corpus_hit_and_function_name_hit(self):
        corpus = Corpus("synthetic")
        corpus.add_item({"id": "x_1", "messages": [{"role": "user", "content": "What is 5 plus 7 in total?"}]})
        row = {"messages": [{"role": "user", "content": "What is 9 plus 3 in total?"},
                            {"role": "assistant", "content": "No declared tool can add them; a calculator is needed."}],
               "tools": [copy.deepcopy(gn.POOL_SCHEMAS["emi"])], "reasoning_effort": "none"}
        self.assertEqual(gn.gate_hit(row, [corpus], set()), "synthetic:masked_text")
        self.assertIsNone(gn.gate_hit(row, [], {"some_bfcl_tool"}))
        self.assertEqual(gn.gate_hit(row, [], {"emi"}), "bfcl-v4:function_name")

    def test_protocol_call_key_hit(self):
        corpus = Corpus("synthetic")
        args = {"principal": 100000, "annual_rate_pct": 9, "tenure_months": 60}
        corpus.add_item({"id": "x_1", "messages": [
            {"role": "user", "content": "An unrelated question about a loan payment please."},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c0", "type": "function", "function": {"name": "emi", "arguments": args}}]},
            {"role": "tool", "tool_call_id": "c0", "name": "emi", "content": "{}"}]})
        row = {"messages": [{"role": "system", "content": gn.JSON_LIST_SYSTEM},
                            {"role": "user", "content": "Completely different wording about monthly payments."},
                            {"role": "assistant", "content": json.dumps([{"name": "emi", "arguments": args}])}],
               "tools": [copy.deepcopy(gn.POOL_SCHEMAS["emi"])], "reasoning_effort": "none"}
        self.assertEqual(gn.gate_hit(row, [corpus], set()), "synthetic:exact_call")

    def test_redraw_skips_a_gated_text(self):
        corpus = Corpus("synthetic")
        corpus.add_item({"id": "x_1", "messages": [
            {"role": "user", "content": "A train covers 120 km at a steady 60 km/h. How long is the journey?"}]})
        built = gn.build_all(counts={"exclusion": 0, "near_miss": 0, "call": 48}, corpora=[corpus])
        hits = [r for r in built["train"]
                if _users(r)[0] == "A train covers 120 km at a steady 60 km/h. How long is the journey?"]
        self.assertEqual(hits, [])
        gate_drops = sum(v for k, v in built["drops"].items()
                         if "masked_text" in k or "exact_text" in k or "jaccard" in k)
        self.assertGreater(gate_drops, 0, built["drops"])

    def test_bfcl_digests_are_64_hex_and_complete(self):
        for digest in gn.BFCL_SHA256.values():
            self.assertEqual(len(digest), 64)
            int(digest, 16)
        self.assertEqual(len(gn.BFCL_SHA256), 20)
        self.assertEqual(gn.EXPECTED_BFCL_ITEMS, 4696)

    def test_pool_has_no_bfcl_names_by_construction(self):
        self.assertFalse(set(gn.POOL_SCHEMAS) & {"determine_body_mass_index", "calculate_velocity"})

    def test_seeded_draws_are_stable(self):
        rng = random.Random(37)
        content = gn._calc_train_time(rng)
        self.assertTrue(content["args"]["program"].startswith("divide("))
        self.assertIn("calculate", content["tool"])


if __name__ == "__main__":
    unittest.main()
