"""Offline regression tests for Inkling generation, tool replay and numeric scoring."""

import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

if __package__:
    from . import eval_agent as agent
else:
    import eval_agent as agent


EMI = (
    "<|message_model|>emi<|content_invoke_tool_json|>"
    '{"name":"emi","args":{"principal":1200,"annual_rate_pct":0,"tenure_months":12}}<|end_message|>'
)
FINAL = "<|message_model|><|content_text|>Payment is $100.<|end_message|><|content_model_end_sampling|>"
THINKING = "<|message_model|><|content_thinking|>Perhaps 1200?<|end_message|>"


class Encoding(dict):
    def to(self, _device):
        return self


class ParserTests(unittest.TestCase):
    def test_rendered_call(self):
        self.assertEqual(
            agent.parse_tool_calls(EMI), [("emi", {"principal": 1200, "annual_rate_pct": 0, "tenure_months": 12})]
        )

    def test_malformed_call(self):
        for raw in (
            EMI.replace('"args":', '"args",'),
            EMI.replace('"name":"emi"', '"name":"income_tax"'),
            EMI.replace('"args":{', '"args":"{}", "unused":{'),
            EMI.removesuffix("<|end_message|>"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(agent.parse_tool_calls(raw), [])

    def test_no_call(self):
        self.assertEqual(agent.parse_tool_calls('<|message_model|><|content_text|>emi {"principal":1200}'), [])

    def test_two_calls(self):
        tax = '<|message_model|>income_tax<|content_invoke_tool_json|>{"name":"income_tax","args":{}}<|end_message|>'
        self.assertEqual(agent.parse_tool_calls(EMI + tax), agent.parse_tool_calls(EMI) + [("income_tax", {})])
        self.assertEqual(agent.parse_tool_calls(EMI.removesuffix("<|end_message|>") + tax), [("income_tax", {})])


class NumberTests(unittest.TestCase):
    def test_grouping_and_units(self):
        self.assertEqual(
            agent.numbers_in("1,25,000 / 12.5 lakh / 1.2 crore / 45k / $1,200"),
            [125000, 1250000, 12000000, 45000, 1200],
        )

    def test_inclusive_tolerance(self):
        for gold, boundary, outside in ((100, 98, 97.99), (10000, 10050, 10050.01), (-10000, -9950, -9949.99)):
            with self.subTest(gold=gold):
                self.assertTrue(agent.matches(gold, [0, boundary], ""))
                self.assertFalse(agent.matches(gold, [outside], ""))

    def test_zero(self):
        self.assertTrue(agent.matches(0, [0], ""))
        self.assertTrue(agent.matches(0, [], "nil income tax"))
        self.assertFalse(agent.matches(0, [1], "tax due"))


class RunnerTests(unittest.TestCase):
    def test_transformers_contract(self):
        for thinking, effort, seed in (
            ("off", {"reasoning_effort": "none"}, 0),
            ("low", {"reasoning_effort": "low"}, 42),
            ("default", {}, None),
        ):
            with self.subTest(thinking=thinking):
                hf, torch, halo = MagicMock(), MagicMock(), Mock()
                torch.inference_mode.return_value = lambda function: function
                inputs = Encoding(input_ids=Mock(shape=(1, 10)))
                tokenizer = hf.AutoTokenizer.from_pretrained.return_value
                tokenizer.apply_chat_template.return_value = inputs
                model = hf.AutoModelForMultimodalLM.from_pretrained.return_value
                tokenizer.decode.return_value = FINAL
                modules = {
                    "torch": torch,
                    "transformers": hf,
                    "halo.model_loading.finalization": halo,
                    "halo.model_loading.model_preparation": Mock(),
                }
                with patch.dict("sys.modules", modules):
                    generate = agent._load_generator("checkpoint", 128, seed, thinking)
                    messages = [{"role": "user", "content": "Monthly payment?"}]
                    generate.reseed(2)
                    self.assertEqual(generate(messages), FINAL)
                hf.AutoModelForMultimodalLM.from_pretrained.assert_called_once_with(
                    "checkpoint", revision=None, dtype=torch.bfloat16, device_map="cuda"
                )
                halo.finalize_loaded_model.assert_called_once_with(model)
                tokenizer.apply_chat_template.assert_called_once_with(
                    messages,
                    tools=agent.TOOL_SCHEMAS,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    **effort,
                )
                model.generate.assert_called_once_with(**inputs, do_sample=seed is not None, max_new_tokens=118)
                model.generate.return_value.__getitem__.assert_called_once_with((0, slice(10, None)))
                tokenizer.decode.assert_called_once_with(
                    model.generate.return_value.__getitem__.return_value, skip_special_tokens=False
                )
                if seed is None:
                    hf.set_seed.assert_not_called()
                else:
                    hf.set_seed.assert_called_once_with(seed + 2)

    def test_two_turns_and_summary(self):
        item = {
            "id": "E",
            "system": "Use the calculator.",
            "tool": "emi",
            "turns": [
                {"user": "Payment?", "gold": {"emi": 100}},
                {"user": "And total?", "gold": {"total": 1200}},
            ],
        }
        generate = Mock(side_effect=[THINKING + EMI, FINAL, THINKING + FINAL])
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            data, out = Path(tmp) / "items.jsonl", Path(tmp) / "result.jsonl"
            data.write_text(json.dumps(item) + "\n")
            with patch.object(agent, "_load_generator", return_value=generate):
                summary = agent.run("checkpoint", str(data), str(out))
            lines = [json.loads(line) for line in out.read_text().splitlines()]
        result = lines[0]
        self.assertEqual(lines[-1], {"summary": summary})
        messages = generate.call_args.args[0]
        self.assertEqual(
            [msg["role"] for msg in messages],
            ["system", "user", "assistant", "tool", "assistant", "user", "assistant"],
        )
        call = messages[2]["tool_calls"][0]
        self.assertEqual(call["function"]["arguments"], result["calls"][0]["args"])
        self.assertEqual(call["id"], messages[3]["tool_call_id"])
        self.assertEqual(json.loads(messages[3]["content"])["emi"], 100)
        expected = {
            "items_with_error": 0,
            "context_overflow": 0,
            "tool_call_valid": 0.5,
            "called_tool": 0.5,
            "call_format_valid": 1.0,
            "call_format_valid_when_called_tool": 1.0,
            "final_number_correct": 0.5,
            "turn_accuracy": 0.5,
            "item_accuracy": 0,
            "followup_accuracy": 0,
            "used_right_tool": 1,
            "no_tool_call": 0,
            "per_tool": {"emi": 0},
        }
        self.assertEqual({key: summary[key] for key in expected}, expected)
        self.assertIn("greedy", summary["reproducibility"])
        self.assertGreaterEqual(summary["seconds_per_item"], 0)
        self.assertEqual(result["log"][1]["answer"], "Payment is $100.")

    def test_independent_axes(self):
        item = {"id": "E", "system": "", "tool": "emi", "turns": [{"user": "Payment?", "gold": {"emi": 100}}]}
        high_income = (
            "<|message_model|>income_tax<|content_invoke_tool_json|>"
            '{"name":"income_tax","args":{"gross_salary":6000000}}<|end_message|>'
        )
        for replies, axes in [
            ([FINAL], (False, False, True, True)),
            ([EMI, FINAL.replace("100", "82")], (True, True, True, False)),
            ([high_income, FINAL], (False, True, True, True)),
            ([EMI.replace('"principal":1200', '"principal":null'), FINAL], (False, True, False, True)),
            ([EMI.replace('"tenure_months":12', '"tenure_months":"12"'), FINAL], (False, True, False, True)),
            ([EMI.replace('"args":', '"args",')], (False, False, False, False)),
            ([EMI.replace('"args":', '"args",') + FINAL], (False, False, False, True)),
            ([EMI + EMI.replace('"args":', '"args";'), FINAL], (False, True, False, True)),
            ([EMI] * 4, (False, True, False, False)),
        ]:
            with self.subTest(axes=axes, replies=replies):
                turn = agent._evaluate_item(item, Mock(side_effect=replies))["log"][0]
                self.assertEqual(
                    (
                        turn["tool_call_valid"],
                        turn["called_tool"],
                        turn["call_format_valid"],
                        turn["final_number_correct"],
                    ),
                    axes,
                )

    def test_token_cap_marks_truncated_turns(self):
        items = [
            {"id": "cut", "system": "", "tool": "emi", "turns": [{"user": "Payment?", "gold": {"emi": 100}}]},
            {"id": "done", "system": "", "tool": "emi", "turns": [{"user": "Payment?", "gold": {"emi": 100}}]},
        ]
        cut_final = FINAL.removesuffix(agent._EOS)
        generate = Mock(side_effect=[cut_final, FINAL])
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            data, out = Path(tmp) / "items.jsonl", Path(tmp) / "result.jsonl"
            data.write_text("\n".join(json.dumps(item) for item in items) + "\n")
            with patch.object(agent, "_load_generator", return_value=generate):
                summary = agent.run("checkpoint", str(data), str(out))
            lines = [json.loads(line) for line in out.read_text().splitlines()]
        self.assertEqual([line["log"][0]["truncated"] for line in lines[:2]], [True, False])
        self.assertEqual(summary["truncated_turns"], 1)
        self.assertEqual(summary["max_new_tokens"], agent.MAX_NEW_TOKENS)

    def test_max_rounds_keeps_history_clean(self):
        item = {
            "id": "E",
            "system": "Use the calculator.",
            "tool": "emi",
            "turns": [
                {"user": "Payment?", "gold": {"emi": 100}},
                {"user": "Follow up?", "gold": {"emi": 100}},
            ],
        }
        seen_roles = []
        replies = iter([EMI] * 4 + [FINAL])

        def generate(messages):
            seen_roles.append([msg["role"] for msg in messages])
            return next(replies)

        res = agent._evaluate_item(item, generate)
        self.assertFalse(res["log"][0]["tool_call_valid"])
        self.assertFalse(res["log"][0]["call_format_valid"])
        self.assertTrue(res["log"][0]["called_tool"])
        self.assertEqual(len(res["calls"]), 3)
        self.assertEqual(
            seen_roles[-1],
            ["system", "user", "assistant", "tool", "assistant", "tool", "assistant", "tool", "user"],
        )

    def test_context_limit_fails_item_and_continues(self):
        items = [
            {
                "id": "long",
                "system": "",
                "tool": "emi",
                "turns": [
                    {"user": "Payment?", "gold": {"emi": 100}},
                    {"user": "Total?", "gold": {"total": 1200}},
                ],
            },
            {
                "id": "short",
                "system": "",
                "tool": "emi",
                "turns": [{"user": "Payment?", "gold": {"emi": 100}}],
            },
        ]
        hf, torch, halo = MagicMock(), MagicMock(), Mock()
        torch.inference_mode.return_value = lambda function: function
        long_inputs = Encoding(input_ids=Mock(shape=(1, 128)))
        short_inputs = Encoding(input_ids=Mock(shape=(1, 10)))
        tokenizer = hf.AutoTokenizer.from_pretrained.return_value
        tokenizer.apply_chat_template.side_effect = [long_inputs, short_inputs, short_inputs]
        tokenizer.decode.side_effect = [EMI, FINAL]
        modules = {
            "torch": torch,
            "transformers": hf,
            "halo.model_loading.finalization": halo,
            "halo.model_loading.model_preparation": Mock(),
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            patch.dict("sys.modules", modules),
        ):
            data, out = Path(tmp) / "items.jsonl", Path(tmp) / "result.jsonl"
            data.write_text("\n".join(json.dumps(item) for item in items) + "\n")
            summary = agent.run("checkpoint", str(data), str(out), max_model_len=128)
            lines = [json.loads(line) for line in out.read_text().splitlines()]
        self.assertEqual(len(lines), 3)
        long_res, short_res = lines[0], lines[1]
        self.assertEqual(len(long_res["log"]), 2)
        self.assertTrue(all(not t["correct"] and not t["tool_call_valid"] for t in long_res["log"]))
        self.assertTrue(all("context limit" in t["error"] for t in long_res["log"]))
        self.assertTrue(short_res["log"][0]["correct"])
        self.assertEqual(summary["item_accuracy"], 0.5)
        self.assertEqual(summary["followup_accuracy"], 0.0)
        self.assertEqual(summary["items_with_error"], 1)
        self.assertEqual(summary["context_overflow"], 1)

    def test_batch_keeps_prompt_tokens_budgets_and_eos(self):
        hf, torch, halo = MagicMock(), MagicMock(), Mock()
        torch.inference_mode.return_value = lambda function: function
        tokenizer = hf.AutoTokenizer.from_pretrained.return_value
        model = hf.AutoModelForMultimodalLM.from_pretrained.return_value
        model.generation_config.eos_token_id = [90, 91]
        encoded = []
        for ids in ([10, 11], [20, 21, 22], list(range(1028)), list(range(1030))):
            tensor = MagicMock(shape=(1, len(ids)))
            tensor[0].tolist.return_value = ids
            mask = MagicMock()
            mask[0].tolist.return_value = [1] * len(ids)
            encoded.append(Encoding(input_ids=tensor, attention_mask=mask))
        tokenizer.apply_chat_template.side_effect = encoded
        padded = Encoding(input_ids=Mock(shape=(2, 3)), attention_mask=Mock())
        tokenizer.pad.return_value = padded
        batch_output, single_output = MagicMock(), MagicMock()
        batch_output[:, 3:].tolist.return_value = [[5, 91, 99], [99, 6, 7]]
        model.generate.side_effect = [batch_output, single_output]
        tokenizer.decode.side_effect = ["early EOS", "full cap", "short cap"]
        conversations = [[{"role": "user", "content": str(i)}] for i in range(4)]
        modules = {
            "torch": torch,
            "transformers": hf,
            "halo.model_loading.finalization": halo,
            "halo.model_loading.model_preparation": Mock(),
        }
        with patch.dict("sys.modules", modules):
            replies = agent._load_generator("checkpoint", 1030, None, "off").batch(conversations)

        self.assertEqual(replies[:3], ["early EOS", "full cap", "short cap"])
        self.assertIsInstance(replies[3], agent.ContextLimitError)
        for conversation, call in zip(conversations, tokenizer.apply_chat_template.call_args_list, strict=True):
            self.assertEqual(call.args, (conversation,))
            self.assertEqual(call.kwargs["reasoning_effort"], "none")
            self.assertIs(call.kwargs["tools"], agent.TOOL_SCHEMAS)
        tokenizer.pad.assert_called_once_with(
            [
                {"input_ids": [10, 11], "attention_mask": [1, 1]},
                {"input_ids": [20, 21, 22], "attention_mask": [1, 1, 1]},
            ],
            padding=True,
            padding_side="left",
            return_tensors="pt",
        )
        self.assertEqual(
            model.generate.call_args_list[0].kwargs, {**padded, "do_sample": False, "max_new_tokens": 1024}
        )
        self.assertEqual(
            model.generate.call_args_list[1].kwargs, {**encoded[2], "do_sample": False, "max_new_tokens": 2}
        )
        self.assertEqual(tokenizer.decode.call_args_list[0].args, ([5, 91],))
        self.assertEqual(tokenizer.decode.call_args_list[1].args, ([99, 6, 7],))
        single_output.__getitem__.assert_called_with((0, slice(1028, None)))

    def test_batch_matches_serial_tool_rounds_and_item_order(self):
        turns = [{"user": "Payment?", "gold": {"emi": 100}}, {"user": "Follow up?", "gold": {"emi": 100}}]
        items = [
            {"id": name, "system": name, "tool": "emi", "turns": turns[:count]}
            for name, count in [("tools", 2), ("short", 1), ("overflow", 2), ("tail", 1)]
        ]

        def replay(batch_sizes, prompts):
            def one(messages):
                name = messages[0]["content"]
                prompts.setdefault(name, []).append(deepcopy(messages))
                if name == "overflow" and messages[-1]["role"] == "tool":
                    raise agent.ContextLimitError("context limit")
                if name in {"tools", "overflow"} and messages[-1]["content"] == "Payment?":
                    return EMI
                return FINAL if name != "short" else FINAL.removesuffix(agent._EOS)

            def batch(conversations):
                batch_sizes.append(len(conversations))
                replies = []
                for messages in conversations:
                    try:
                        replies.append(one(messages))
                    except agent.ContextLimitError as exc:
                        replies.append(exc)
                return replies

            one.batch = batch
            return one

        outputs, prompt_sets, batch_sizes = [], [], []
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            data = Path(tmp) / "items.jsonl"
            data.write_text("\n".join(map(json.dumps, items)) + "\n")
            for size in (1, 3):
                out = Path(tmp) / f"{size}.jsonl"
                prompts = {}
                with patch.object(agent, "_load_generator", return_value=replay(batch_sizes, prompts)):
                    agent.run("checkpoint", str(data), str(out), thinking="off", batch_size=size)
                rows = [json.loads(line) for line in out.read_text().splitlines()]
                del rows[-1]["summary"]["seconds_per_item"]
                self.assertEqual(rows[-1]["summary"].pop("batch_size"), size)
                outputs.append(rows)
                prompt_sets.append(prompts)

        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(prompt_sets[0], prompt_sets[1])
        self.assertEqual(batch_sizes, [3, 2, 1, 1])
        self.assertEqual([row["id"] for row in outputs[1][:-1]], [item["id"] for item in items])
        self.assertEqual(outputs[1][-1]["summary"]["items_with_error"], 1)

    def test_batch_with_seed_seeds_once_and_samples(self):
        hf, torch = MagicMock(), MagicMock()
        torch.inference_mode.return_value = lambda function: function
        tokenizer = hf.AutoTokenizer.from_pretrained.return_value
        model = hf.AutoModelForMultimodalLM.from_pretrained.return_value
        model.generation_config.eos_token_id = [90]
        encoded = []
        for ids in ([10, 11], [20, 21]):
            tensor = MagicMock(shape=(1, len(ids)))
            tensor[0].tolist.return_value = ids
            mask = MagicMock()
            mask[0].tolist.return_value = [1] * len(ids)
            encoded.append(Encoding(input_ids=tensor, attention_mask=mask))
        tokenizer.apply_chat_template.side_effect = encoded
        tokenizer.pad.return_value = Encoding(input_ids=Mock(shape=(2, 2)), attention_mask=Mock())
        model.generate.return_value[:, 2:].tolist.return_value = [[5, 90], [6, 90]]
        tokenizer.decode.side_effect = ["a", "b"]
        modules = {
            "torch": torch,
            "transformers": hf,
            "halo.model_loading.finalization": Mock(),
            "halo.model_loading.model_preparation": Mock(),
        }
        with patch.dict("sys.modules", modules):
            generate = agent._load_generator("checkpoint", 1030, 7, "off")
            replies = generate.batch([[{"role": "user", "content": "x"}]] * 2)

        self.assertEqual(replies, ["a", "b"])
        hf.set_seed.assert_called_once_with(7)
        self.assertTrue(model.generate.call_args.kwargs["do_sample"])

    def test_overflow_at_turn1_and_after_tool_round(self):
        item_turn1 = {
            "id": "turn1-overflow",
            "system": "",
            "tool": "emi",
            "turns": [
                {"user": "Payment?", "gold": {"emi": 100}},
                {"user": "Total?", "gold": {"total": 1200}},
            ],
        }
        res_turn1 = agent._evaluate_item(item_turn1, Mock(side_effect=[agent.ContextLimitError("turn 1 too long")]))
        self.assertEqual(len(res_turn1["log"]), 2)
        self.assertEqual(res_turn1["log"][0]["tool_rounds"], 0)
        self.assertFalse(res_turn1["log"][0]["called_tool"])
        self.assertTrue(all(t["context_overflow"] and "turn 1 too long" in t["error"] for t in res_turn1["log"]))

        res_after_tool = agent._evaluate_item(
            item_turn1,
            Mock(side_effect=[EMI, agent.ContextLimitError("after tool round")]),
        )
        self.assertEqual(len(res_after_tool["log"]), 2)
        first, second = res_after_tool["log"]
        self.assertEqual(first["tool_rounds"], 1)
        self.assertTrue(first["called_tool"])
        self.assertFalse(first["call_format_valid"])
        self.assertFalse(first["tool_call_valid"])
        self.assertFalse(first["correct"])
        self.assertTrue(first["context_overflow"])
        self.assertIn("after tool round", first["error"])
        self.assertEqual(second["tool_rounds"], 0)
        self.assertFalse(second["called_tool"])
        self.assertTrue(second["context_overflow"])
        self.assertIn("after tool round", second["error"])

    def test_per_item_exception_recorded_and_summary_written(self):
        items = [
            {"id": "ok-1", "system": "", "tool": "emi", "turns": [{"user": "Payment?", "gold": {"emi": 100}}]},
            {"id": "oom", "system": "", "tool": "emi", "turns": [{"user": "Payment?", "gold": {"emi": 100}}]},
            {"id": "ok-2", "system": "", "tool": "emi", "turns": [{"user": "Payment?", "gold": {"emi": 100}}]},
        ]
        generate = Mock(side_effect=[FINAL, RuntimeError("CUDA out of memory"), FINAL])
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            data, out = Path(tmp) / "items.jsonl", Path(tmp) / "result.jsonl"
            data.write_text("\n".join(json.dumps(item) for item in items) + "\n")
            with patch.object(agent, "_load_generator", return_value=generate):
                summary = agent.run("checkpoint", str(data), str(out))
            lines = [json.loads(line) for line in out.read_text().splitlines()]
        self.assertEqual(len(lines), 4)
        self.assertEqual(lines[-1], {"summary": summary})
        self.assertEqual(lines[1]["log"][0]["error"], "RuntimeError: CUDA out of memory")
        self.assertFalse(lines[1]["log"][0]["context_overflow"])
        self.assertFalse(lines[1]["log"][0]["correct"])
        self.assertEqual(summary["items"], 3)
        self.assertEqual(summary["items_with_error"], 1)
        self.assertEqual(summary["context_overflow"], 0)
        self.assertEqual(summary["item_accuracy"], round(2 / 3, 4))

    def test_call_format_valid_when_called_tool_summary(self):
        items = [
            {"id": "malformed-nocall", "system": "", "tool": "emi", "turns": [{"user": "P?", "gold": {"emi": 100}}]},
            {"id": "valid-call", "system": "", "tool": "emi", "turns": [{"user": "P?", "gold": {"emi": 100}}]},
        ]
        generate = Mock(side_effect=[EMI.replace('"args":', '"args",'), EMI, FINAL])
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            data, out = Path(tmp) / "items.jsonl", Path(tmp) / "result.jsonl"
            data.write_text("\n".join(json.dumps(item) for item in items) + "\n")
            with patch.object(agent, "_load_generator", return_value=generate):
                summary = agent.run("checkpoint", str(data), str(out))
        self.assertEqual(summary["called_tool"], 0.5)
        self.assertEqual(summary["call_format_valid"], 0.5)
        self.assertEqual(summary["call_format_valid_when_called_tool"], 1.0)

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            data, out = Path(tmp) / "items.jsonl", Path(tmp) / "none_called.jsonl"
            data.write_text(json.dumps(items[0]) + "\n")
            with patch.object(agent, "_load_generator", return_value=Mock(return_value=FINAL)):
                no_call_summary = agent.run("checkpoint", str(data), str(out))
        self.assertEqual(no_call_summary["called_tool"], 0.0)
        self.assertEqual(no_call_summary["call_format_valid"], 1.0)
        self.assertIsNone(no_call_summary["call_format_valid_when_called_tool"])
        self.assertIsNone(no_call_summary["followup_accuracy"])

    def test_per_item_reseed_matches_limit_prefix_and_streams_jsonl(self):
        items = [
            {"id": f"item-{i}", "system": "", "tool": "emi", "turns": [{"user": "Payment?", "gold": {"emi": 100}}]}
            for i in range(3)
        ]
        hf, torch, halo = MagicMock(), MagicMock(), Mock()
        torch.inference_mode.return_value = lambda function: function
        tokenizer = hf.AutoTokenizer.from_pretrained.return_value
        tokenizer.apply_chat_template.return_value.to.return_value = {"input_ids": Mock(shape=(1, 10))}
        tokenizer.decode.return_value = FINAL
        modules = {
            "torch": torch,
            "transformers": hf,
            "halo.model_loading.finalization": halo,
            "halo.model_loading.model_preparation": Mock(),
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            patch.dict("sys.modules", modules),
        ):
            data = Path(tmp) / "items.jsonl"
            out_full, out_lim = Path(tmp) / "full.jsonl", Path(tmp) / "limit.jsonl"
            data.write_text("\n".join(json.dumps(item) for item in items) + "\n")
            full_summary = agent.run("checkpoint", str(data), str(out_full), seed=10)
            full_seeds = [c.args[0] for c in hf.set_seed.call_args_list]
            hf.set_seed.reset_mock()
            limit_summary = agent.run("checkpoint", str(data), str(out_lim), limit=2, seed=10)
            limit_seeds = [c.args[0] for c in hf.set_seed.call_args_list]
        self.assertEqual(full_seeds, [10, 11, 12])
        self.assertEqual(limit_seeds, [10, 11])
        self.assertIn("seed + item_index", full_summary["reproducibility"])
        self.assertEqual(limit_summary["items"], 2)

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            data, out = Path(tmp) / "items.jsonl", Path(tmp) / "stream.jsonl"
            data.write_text("\n".join(json.dumps(item) for item in items[:2]) + "\n")
            mid_run_lines = []
            calls = 0

            def generate(_messages):
                nonlocal calls
                calls += 1
                if calls == 2:
                    mid_run_lines.extend(json.loads(line) for line in out.read_text().splitlines())
                return FINAL

            with patch.object(agent, "_load_generator", return_value=generate):
                summary = agent.run("checkpoint", str(data), str(out))
            final_lines = [json.loads(line) for line in out.read_text().splitlines()]
        self.assertEqual(len(mid_run_lines), 1)
        self.assertEqual(mid_run_lines[0]["id"], "item-0")
        self.assertEqual(len(final_lines), 3)
        self.assertEqual(final_lines[-1], {"summary": summary})

    def test_refuses_existing_nonempty_out_unless_overwrite(self):
        item = {"id": "E", "system": "", "tool": "emi", "turns": [{"user": "Payment?", "gold": {"emi": 100}}]}
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            data, out = Path(tmp) / "items.jsonl", Path(tmp) / "existing.jsonl"
            data.write_text(json.dumps(item) + "\n")
            out.write_text('{"keep": true}\n')
            load_mock = Mock(return_value=Mock(return_value=FINAL))
            with patch.object(agent, "_load_generator", load_mock), self.assertRaises(FileExistsError):
                agent.run("checkpoint", str(data), str(out))
            load_mock.assert_not_called()
            self.assertEqual(out.read_text(), '{"keep": true}\n')

            with patch.object(agent, "_load_generator", load_mock):
                summary = agent.run("checkpoint", str(data), str(out), overwrite=True)
            lines = [json.loads(line) for line in out.read_text().splitlines()]
            self.assertEqual(lines[-1], {"summary": summary})

            empty_out = Path(tmp) / "empty.jsonl"
            empty_out.touch()
            with patch.object(agent, "_load_generator", load_mock):
                agent.run("checkpoint", str(data), str(empty_out))
            self.assertEqual(len(empty_out.read_text().splitlines()), 2)

    def test_generic_over_tool_schemas(self):
        schema = {
            "type": "function",
            "function": {
                "name": "goal_plan",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target_today": {"type": "number"},
                        "currency": {"type": "string", "enum": ["INR", "USD"]},
                        "tags": {"type": "array"},
                        "meta": {"type": "object"},
                        "untyped": {"description": "no type"},
                        "custom": {"type": "decimal"},
                    },
                    "required": ["target_today"],
                },
            },
        }
        with patch.object(agent, "TOOL_SCHEMAS", [schema]):
            self.assertTrue(agent._arguments_valid("goal_plan", {"target_today": 500000, "currency": "USD"}))
            self.assertFalse(agent._arguments_valid("goal_plan", {"target_today": 500000, "currency": "EUR"}))
            self.assertFalse(agent._arguments_valid("goal_plan", {}))
            self.assertFalse(agent._arguments_valid("goal_plan", {"target_today": 500000, "tags": ["a"]}))
            self.assertFalse(agent._arguments_valid("goal_plan", {"target_today": 500000, "meta": {"a": 1}}))
            self.assertFalse(agent._arguments_valid("goal_plan", {"target_today": 500000, "untyped": "x"}))
            self.assertFalse(agent._arguments_valid("goal_plan", {"target_today": 500000, "custom": "1.2"}))

        emi_unknown = {
            "type": "function",
            "function": {
                "name": "emi",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "principal": {"type": "unknown"},
                        "annual_rate_pct": {"type": "number"},
                        "tenure_months": {"type": "integer"},
                    },
                    "required": ["principal", "annual_rate_pct", "tenure_months"],
                },
            },
        }
        item = {"id": "E", "system": "", "tool": "emi", "turns": [{"user": "Payment?", "gold": {"emi": 100}}]}
        with patch.object(agent, "TOOL_SCHEMAS", [emi_unknown]):
            turn = agent._evaluate_item(item, Mock(side_effect=[EMI, FINAL]))["log"][0]
        self.assertFalse(turn["call_format_valid"])
        self.assertFalse(turn["tool_call_valid"])

    def test_adapter_wiring_and_validation(self):
        item = {"id": "E", "system": "", "tool": "emi", "turns": [{"user": "Payment?", "gold": {"emi": 100}}]}
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            data = Path(tmp) / "items.jsonl"
            data.write_text(json.dumps(item) + "\n")
            with (
                patch.object(agent, "_load_generator", return_value=Mock(return_value=FINAL)) as load,
                self.assertRaisesRegex(ValueError, "--adapter requires --backend local"),
            ):
                agent.run("checkpoint", str(data), str(Path(tmp) / "bad.jsonl"), backend="nebius", adapter="org/repo")
            load.assert_not_called()

            with patch.object(agent, "_load_generator", return_value=Mock(return_value=FINAL)) as load:
                summary = agent.run("base-model", str(data), str(Path(tmp) / "with.jsonl"), adapter="org/adapter")
            load.assert_called_once_with("base-model", 16384, None, "default", adapter="org/adapter")
            self.assertEqual(summary["adapter"], "org/adapter")

            with patch.object(agent, "_load_generator", return_value=Mock(return_value=FINAL)) as load:
                base_summary = agent.run("base-model", str(data), str(Path(tmp) / "empty.jsonl"), adapter="")
            load.assert_called_once_with("base-model", 16384, None, "default", adapter=None)
            self.assertNotIn("adapter", base_summary)

            # An adapter passed as --model is loaded onto the Inkling-2-Mini base.
            only = Path(tmp) / "finpilot-adapter"
            only.mkdir()
            (only / "adapter_config.json").write_text("{}")
            with patch.object(agent, "_load_generator", return_value=Mock(return_value=FINAL)) as load:
                agent.run(str(only), str(data), str(Path(tmp) / "as-model.jsonl"))
            load.assert_called_once_with(agent.BASE_MODEL, 16384, None, "default", adapter=str(only))

    @unittest.skipUnless(importlib.util.find_spec("peft"), "needs torch, peft and Halo (the Halo image)")
    def test_merge_adapter_folds_lora_and_ignores_stale_base_path(self):
        import torch  # noqa: PLC0415
        from peft import LoraConfig, get_peft_model  # noqa: PLC0415

        from halo.model_loading.model_preparation import auto_load_model  # noqa: PLC0415
        from tests.common.adapters import randomize_adapters  # noqa: PLC0415
        from tests.common.tiny_models import (  # noqa: PLC0415
            TINY_DENSE_FAMILY,
            build_tiny_family_checkpoint,
            word_level_tokenizer,
        )

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            base_dir, adapter_dir = f"{tmp}/base", f"{tmp}/adapter"
            build_tiny_family_checkpoint(TINY_DENSE_FAMILY, base_dir, word_level_tokenizer(), seed=0)
            torch.manual_seed(1)
            trained = get_peft_model(
                auto_load_model(base_dir, dtype=torch.float32),
                LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]),
            )
            randomize_adapters(trained, std=0.1)
            trained.save_pretrained(adapter_dir)
            config_path = Path(adapter_dir) / "adapter_config.json"
            config = json.loads(config_path.read_text())
            config["base_model_name_or_path"] = "/tmp/mini-local"  # v6's training-host path, absent here
            config_path.write_text(json.dumps(config))
            published = config_path.read_bytes()
            expected = trained.merge_and_unload().state_dict()

            merged = agent._merge_adapter(auto_load_model(base_dir, dtype=torch.float32), adapter_dir).state_dict()

            self.assertEqual(merged.keys(), expected.keys())
            self.assertTrue(all(torch.allclose(merged[key], expected[key]) for key in expected))
            base = auto_load_model(base_dir, dtype=torch.float32).state_dict()
            self.assertFalse(all(torch.equal(merged[key], base[key]) for key in base))
            self.assertEqual(config_path.read_bytes(), published)

    def test_loader_prepares_both_arms_alike(self):
        modules = {
            name: Mock()
            for name in (
                "torch",
                "transformers",
                "halo.model_loading.finalization",
                "halo.model_loading.model_preparation",
            )
        }
        transformers, prep = modules["transformers"], modules["halo.model_loading.model_preparation"]
        network = transformers.AutoModelForMultimodalLM.from_pretrained.return_value
        with patch.dict("sys.modules", modules), patch.object(agent, "_merge_adapter") as merge:
            merge.return_value = network
            agent._load_generator(agent.BASE_MODEL, 128, None, "off")
            prep.apply_family_patches.assert_called_once_with(network.config, None)
            merge.assert_not_called()
            _, kwargs = transformers.AutoModelForMultimodalLM.from_pretrained.call_args
            self.assertEqual(kwargs["revision"], agent.BASE_REVISION)

            prep.apply_family_patches.reset_mock()
            agent._load_generator(agent.BASE_MODEL, 128, None, "off", adapter="org/adapter")
            merge.assert_called_once_with(network, "org/adapter")
            prep.apply_family_patches.assert_not_called()  # apply_adapter does it

    def test_merge_adapter_downloads_a_repo_id(self):
        modules = {
            "huggingface_hub": Mock(snapshot_download=Mock(return_value="/cache/v6")),
            "halo.checkpoint.adapters": Mock(),
            "halo.checkpoint.tools.adapter_merge": Mock(),
        }
        with patch.dict("sys.modules", modules):
            merged = agent._merge_adapter("network", "org/finpilot-adapter")
        modules["huggingface_hub"].snapshot_download.assert_called_once_with("org/finpilot-adapter")
        apply = modules["halo.checkpoint.tools.adapter_merge"].apply_adapter
        self.assertEqual(apply.call_args.args, ("/cache/v6", "network"))
        self.assertIs(merged, apply.return_value.merge_and_unload.return_value)

    def test_frozen_india_200_rebuild(self):
        generator = Path(__file__).with_name("gen_data.py")
        with tempfile.TemporaryDirectory() as tmp:
            for split, count, seed, flags in (("train", 2400, 1, ["--original-train-sampling"]), ("eval", 200, 3, [])):
                subprocess.run(
                    [sys.executable, str(generator), "--split", split, "--n", str(count), "--seed", str(seed), *flags],
                    cwd=tmp,
                    check=True,
                )
            data = (Path(tmp) / "data" / "eval.jsonl").read_bytes()
        self.assertEqual(
            hashlib.sha256(data).hexdigest(),
            "84e00f46bb0a8a42d7ffbf7e421955801ea623679b64ad6b612ada746e7b492e",
        )
        items = [json.loads(line) for line in data.splitlines()]
        self.assertEqual(len(items), 200)
        self.assertEqual(len({item["id"] for item in items}), 200)


if __name__ == "__main__":
    unittest.main()
