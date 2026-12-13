"""Verify native tool replay and billing without contacting Nebius."""

import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from decimal import Decimal
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

if __package__:
    from . import eval_agent as agent
    from .test_eval_agent import EMI, FINAL
else:
    import eval_agent as agent
    from test_eval_agent import EMI, FINAL


class NebiusTests(unittest.TestCase):
    model = "thinkingmachines/Inkling-2-Small"

    @classmethod
    def _response(cls, message, reason="stop"):
        return {
            "model": cls.model,
            "usage": {
                "prompt_tokens": 1_200,
                "completion_tokens": 20,
                "prompt_tokens_details": {"cached_tokens": 800},
            },
            "choices": [{"message": message, "finish_reason": reason}],
        }

    def test_native_tool_replay_and_records_match_gpu_runner(self):
        item = {
            "id": "E",
            "system": "Use the calculator.",
            "tool": "emi",
            "turns": [
                {"user": "Payment?", "gold": {"emi": 100}},
                {"user": "And total?", "gold": {"total": 1200}},
            ],
        }
        native_call = {
            "id": "provider-call-id",
            "type": "function",
            "function": {"name": "emi", "arguments": '{"principal":1200,"annual_rate_pct":0,"tenure_months":12}'},
        }
        replies = [
            self._response({"content": None, "tool_calls": [native_call]}, "tool_calls"),
            self._response({"content": "Payment is $100."}),
            self._response({"content": "Total is $1,200."}),
        ]
        gpu = Mock(side_effect=[EMI + agent._EOS, FINAL, "Total is $1,200." + agent._EOS])
        expected = agent._evaluate_item(item, gpu)
        with (
            tempfile.TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            patch.dict("os.environ", {"TEST_NEBIUS_KEY": "test-key"}),
            patch.object(agent, "HTTPSConnection") as connect,
            patch.object(agent, "_load_generator") as load_gpu,
        ):
            data, out = Path(tmp) / "items.jsonl", Path(tmp) / "api.jsonl"
            data.write_text(json.dumps(item) + "\n")
            conn = connect.return_value
            response = conn.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.read.side_effect = [json.dumps(reply).encode() for reply in replies]
            summary = agent.run(
                self.model,
                str(data),
                str(out),
                limit=1,
                backend="nebius",
                thinking="off",
                api_key_env="TEST_NEBIUS_KEY",
                batch_size=8,
                api_budget=Decimal("4"),
            )
            load_gpu.assert_not_called()
            connect.assert_called_with("api.tokenfactory.nebius.com", timeout=180)
            sent = [json.loads(request.args[2]) for request in conn.request.call_args_list]
            self.assertEqual(len(sent), 3)
            self.assertEqual(conn.request.call_args.args[:2], ("POST", "/v1/chat/completions"))
            result, footer = map(json.loads, out.read_text().splitlines())

        self.assertEqual(result, expected)
        self.assertEqual(footer, {"summary": summary})
        self.assertEqual(summary["item_accuracy"], 1)
        self.assertEqual(summary["turn_accuracy"], 1)
        self.assertEqual(summary["mean_tokens_per_item"], 3660)
        self.assertAlmostEqual(summary["cost_usd_per_item"], 0.000564)
        self.assertEqual(summary["api_budget_usd"], 4)
        self.assertAlmostEqual(summary["projected_200_usd_at_list_price"], 0.228)
        for request in sent:
            self.assertEqual(request["tools"], agent.TOOL_SCHEMAS)
            self.assertEqual(len(request["tools"]), 9)
            self.assertEqual(request["model"], self.model)
            self.assertEqual(request["temperature"], 0)
            self.assertEqual(request["reasoning_effort"], "none")
            self.assertEqual(request["max_tokens"], 1024)
        self.assertEqual(
            sent[0]["messages"],
            [{"role": "system", "content": item["system"]}, {"role": "user", "content": item["turns"][0]["user"]}],
        )
        assistant, tool = sent[1]["messages"][2:]
        self.assertEqual(assistant["tool_calls"][0]["id"], native_call["id"])
        self.assertEqual(json.loads(assistant["tool_calls"][0]["function"]["arguments"]), expected["calls"][0]["args"])
        self.assertEqual(tool["tool_call_id"], native_call["id"])
        self.assertEqual(json.loads(tool["content"])["emi"], 100)
        self.assertEqual(sent[2]["messages"][-1]["content"], "And total?")

    def test_malformed_native_call_uses_the_existing_format_axis(self):
        choice = {
            "message": {
                "content": "The payment is $100.",
                "tool_calls": [
                    {"id": "invalid", "type": "function", "function": {"name": "emi", "arguments": "not JSON"}}
                ],
            },
            "finish_reason": "tool_calls",
        }
        item = {"id": "E", "system": "", "tool": "emi", "turns": [{"user": "Payment?", "gold": {"emi": 100}}]}
        record = agent._evaluate_item(item, lambda _: agent._decode_api(choice))
        turn = record["log"][0]
        self.assertTrue(turn["correct"])
        self.assertFalse(turn["call_format_valid"])
        self.assertFalse(turn["tool_call_valid"])
        self.assertEqual(record["calls"], [])

    def test_budget_reserves_all_inflight_requests(self):
        with (
            patch.dict("os.environ", {"TEST_NEBIUS_KEY": "test-key"}),
            patch.object(agent._Nebius, "_request") as request,
        ):
            api = agent._Nebius(self.model, "TEST_NEBIUS_KEY", Decimal("0.63"))
            with self.assertRaisesRegex(RuntimeError, "available API budget"):
                api._submit_group([[], []])
            request.assert_not_called()

    def test_logical_batch_uses_smaller_groups_when_the_budget_is_tight(self):
        replies = [(self._response({"content": answer}), 1) for answer in ("First", "Second")]
        with (
            patch.dict("os.environ", {"TEST_NEBIUS_KEY": "test-key"}),
            patch.object(agent._Nebius, "_request", side_effect=replies),
        ):
            api = agent._Nebius(self.model, "TEST_NEBIUS_KEY", Decimal("0.4"))
            self.assertEqual([reply.answer for reply in api.batch([[], []])], ["First", "Second"])
            self.assertEqual(api.cost_ceiling, Decimal("0.000376"))

    def test_unusable_provider_responses_leave_the_reserved_cost_available(self):
        reasoning = self._response({"content": "Answer", "reasoning": "Thinking"})
        unmetered = self._response({"content": "Answer"})
        del unmetered["usage"]["completion_tokens"]
        for bad_response in (
            reasoning,
            unmetered,
            self._response({"content": "Partial answer"}, "content_filter"),
            self._response({"content": [{"unexpected": "content type"}]}),
        ):
            with (
                self.subTest(bad_response=bad_response),
                patch.dict("os.environ", {"TEST_NEBIUS_KEY": "test-key"}),
                patch.object(agent._Nebius, "_request", return_value=(bad_response, 1)),
            ):
                api = agent._Nebius(self.model, "TEST_NEBIUS_KEY", Decimal("5"))
                with self.assertRaisesRegex(RuntimeError, "unexpected model, completion, or usage"):
                    api.batch([[]])
                self.assertEqual(api.cost_ceiling, Decimal("0.3155968"))

    def test_transport_retry_preserves_the_unmetered_cost_reservation(self):
        reply = self._response({"content": "Answer"})
        with patch.dict("os.environ", {"TEST_NEBIUS_KEY": "test-key"}), patch.object(agent, "sleep"):
            api = agent._Nebius(self.model, "TEST_NEBIUS_KEY", Decimal("0.64"))
            with patch.object(api, "_request", side_effect=[(None, 60), (reply, 1)]) as request:
                (answer,) = api.batch([[]])
            self.assertEqual(answer.answer, "Answer")
            self.assertEqual(request.call_count, 2)
            self.assertEqual(api.cost_ceiling, Decimal("0.3157848"))
            self.assertEqual(api.unmetered_requests, 1)
            self.assertEqual(api.request_seconds, 61)

            api = agent._Nebius(self.model, "TEST_NEBIUS_KEY", Decimal("0.63"))
            with (
                patch.object(api, "_request", return_value=(None, 60)) as request,
                self.assertRaisesRegex(RuntimeError, "available API budget"),
            ):
                api.batch([[]])
            self.assertEqual(request.call_count, 1)
            self.assertEqual(api.cost_ceiling, Decimal("0.3155968"))

    def test_transport_retry_backs_off_three_times(self):
        reply = self._response({"content": "Answer"})
        with (
            patch.dict("os.environ", {"TEST_NEBIUS_KEY": "test-key"}),
            patch.object(agent, "sleep") as backoff,
            patch.object(agent._Nebius, "_request", side_effect=[(None, 180)] * 3 + [(reply, 1)]) as request,
        ):
            api = agent._Nebius(self.model, "TEST_NEBIUS_KEY", Decimal("2"))
            self.assertEqual(api.batch([[]])[0].answer, "Answer")
            self.assertEqual(request.call_count, 4)
            self.assertEqual([call.args[0] for call in backoff.call_args_list], [1, 2, 4])
            self.assertEqual(api.cost_ceiling, Decimal("0.9469784"))

    def test_streaming_failures_release_reservation_and_preserve_exposure(self):
        entered = Event()
        release = Event()
        malformed = self._response({"content": "Answer"})
        del malformed["usage"]

        def request(messages, tools=None):
            if messages == ["invalid"]:
                return malformed, 1
            if messages == ["fatal"]:
                entered.set()
                if not release.wait(timeout=5):
                    raise AssertionError("Timed out waiting for the second worker")
                raise RuntimeError("HTTP 401")
            return self._response({"content": "Answer"}), 1

        # Two requests fit, but three do not. The invalid response must remain reserved.
        with (
            patch.dict("os.environ", {"TEST_NEBIUS_KEY": "test-key"}),
            patch.object(agent._Nebius, "_request", side_effect=request),
        ):
            api = agent._Nebius(self.model, "TEST_NEBIUS_KEY", Decimal("0.64"))
            with ThreadPoolExecutor(max_workers=2) as executor:
                fatal = executor.submit(api.request_one, ["fatal"])
                try:
                    self.assertTrue(entered.wait(timeout=5))
                    invalid = executor.submit(api.request_one, ["invalid"])
                    with self.assertRaisesRegex(RuntimeError, "unexpected model, completion, or usage"):
                        invalid.result(timeout=5)
                    self.assertEqual(api.cost_ceiling, 2 * agent._REQUEST_COST_CEILING)
                finally:
                    release.set()
                with self.assertRaisesRegex(RuntimeError, "HTTP 401"):
                    fatal.result(timeout=5)
            self.assertEqual(api._active_requests, 0)
            self.assertEqual(api.unmetered_requests, 2)
            self.assertEqual(api.cost_ceiling, 2 * agent._REQUEST_COST_CEILING)
            with self.assertRaisesRegex(RuntimeError, "available API budget"):
                api.request_one(["cannot afford"])

    def test_candidate_stream_stops_on_fatal_error_without_scheduling_more_items(self):
        items = [{"system": "", "id": str(i), "turns": [{"user": "Prompt."}]} for i in range(3)]
        with (
            patch.dict("os.environ", {"TEST_NEBIUS_KEY": "test-key"}),
            patch.object(agent._Nebius, "_request", side_effect=RuntimeError("HTTP 401")) as request,
        ):
            api = agent._Nebius(self.model, "TEST_NEBIUS_KEY", Decimal("2"))
            with self.assertRaisesRegex(RuntimeError, "HTTP 401"):
                list(agent._evaluate_streaming(items, api, max_workers=1, candidates_mode=True))
        request.assert_called_once()
        self.assertEqual(api.unmetered_requests, 1)

    def test_candidate_stream_keeps_completed_items_when_a_peer_fails(self):
        items = [{"id": str(i), "kind": "abstain", "turns": [{"user": str(i)}]} for i in range(3)]
        api = Mock()

        def request(messages, tools=None):
            if messages[-1]["content"] == "0":
                raise agent._NebiusRequestError("HTTP 401")
            return agent._Reply("No matching tool.", "", [], 0, False)

        def failed_future_first(futures, return_when):
            done, pending = original_wait(futures)
            return sorted(done, key=lambda future: future.exception() is None), pending

        api.request_one.side_effect = request
        original_wait = agent.wait
        with patch.object(agent, "wait", side_effect=failed_future_first):
            results = agent._evaluate_streaming(items, api, max_workers=2, candidates_mode=True)
            self.assertEqual(next(results)["id"], "1")
            with self.assertRaisesRegex(RuntimeError, "HTTP 401"):
                next(results)
        self.assertEqual(api.request_one.call_count, 2)

    def test_resume_skips_completed_ids_and_writes_one_summary_in_eval_order(self):
        items = [
            {
                "id": f"E{index}",
                "system": "Use the calculator.",
                "tool": "emi",
                "turns": [{"user": f"Question {index}", "gold": {"emi": 100}}],
            }
            for index in range(3)
        ]
        earlier = agent._evaluate_item(items[2], Mock(return_value=FINAL))
        with (
            tempfile.TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            patch.dict("os.environ", {"TEST_NEBIUS_KEY": "test-key"}),
            patch.object(
                agent._Nebius, "_request", return_value=(self._response({"content": "Payment is $100."}), 1)
            ) as request,
        ):
            data, out = Path(tmp) / "items.jsonl", Path(tmp) / "api.jsonl"
            data.write_text("".join(json.dumps(item) + "\n" for item in items))
            out.write_text((json.dumps(earlier) + "\n") * 2)
            opts = {
                "limit": 3,
                "backend": "nebius",
                "thinking": "off",
                "api_key_env": "TEST_NEBIUS_KEY",
                "api_budget": Decimal("2"),
                "batch_size": 8,
                "resume": True,
            }
            summary = agent.run(self.model, str(data), str(out), **opts)
            records = [json.loads(line) for line in out.read_text().splitlines()]
            self.assertEqual(agent.run(self.model, str(data), str(out), **opts), summary)

        self.assertEqual([record["id"] for record in records[:-1]], ["E0", "E1", "E2"])
        self.assertEqual(records[2], earlier)
        self.assertEqual(records[-1], {"summary": summary})
        self.assertEqual(summary["item_accuracy"], 1)
        self.assertEqual(summary["resumed_items"], 1)
        self.assertEqual(summary["usage_items"], 2)
        self.assertCountEqual(
            [call.args[0][1]["content"] for call in request.call_args_list], ["Question 0", "Question 1"]
        )
