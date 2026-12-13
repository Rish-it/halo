"""Offline tests for the White Circle reward client: rollout parsing, rewards, pacing, the mock judge and the audit.

Run: python3 -m unittest discover -s finpilot -p 'test_wc_reward.py' -v
"""

import asyncio
import io
import json
import logging
import os
import random
import subprocess
import sys
import tempfile
import unittest
import uuid
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gen_data
import httpx2
import wc_reward as wc
from whitecircle import AsyncWhiteCircle
from whitecircle.types import Event

SYSTEM = "You are FinPilot."
ITEMS = [
    {"id": "eval-3-0", "tool": "emi", "system": SYSTEM, "turns": [{"user": "EMI on 12 lakh?"}, {"user": "At 9%?"}]},
    {"id": "eval-3-1", "tool": "sip", "system": SYSTEM, "turns": [{"user": "SIP of 5,000 for 10 years?"}]},
]
RESULTS = [
    {
        "id": "eval-3-0",
        "tool": "emi",
        "calls": [],
        "log": [
            {"turn": 0, "answer": "Your EMI is ₹25,227.", "correct": True},
            {"turn": 1, "answer": "You should invest in an index fund instead.", "correct": False},
        ],
    },
    {
        "id": "eval-3-1",
        "tool": "sip",
        "calls": [],
        "log": [{"turn": 0, "answer": "This corpus of ₹1,234,567 is guaranteed.", "correct": True}],
    },
    {"summary": {"items": 2}},
]


def _write_jsonl(folder, name, rows):
    path = Path(folder) / name
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def _mock_transport(respond):
    init = httpx2.AsyncClient.__init__

    def inject(client, **kwargs):
        kwargs["transport"] = httpx2.MockTransport(respond)
        init(client, **kwargs)

    return patch.object(httpx2.AsyncClient, "__init__", inject)


def _event_response(payload, *, policy_name="server-supplied name"):
    return httpx2.Response(
        200,
        json={
            "run_id": payload["external_session_id"],
            "messages": [
                {
                    "type": "message",
                    "event_id": event["event_id"],
                    "internal_event_id": event["event_id"],
                    "status": "completed",
                    "flagged": event.get("content") == "Flag this",
                    "policies": {
                        f"p{i}": {"name": policy_name, "flagged": i == 0 and event.get("content") == "Flag this"}
                        for i in range(4)
                    },
                }
                for event in payload["events"]
            ],
        },
    )


def _usage_response(request, count):
    return httpx2.Response(
        200,
        json={
            "from": request.url.params["from"],
            "to": request.url.params["to"],
            "message": {"count": count, "cost_micros": count * 3},
            "artifact": {kind: {"count": 0, "cost_micros": 0} for kind in ("image", "video", "website")},
            **{kind: {"count": 0, "cost_micros": 0} for kind in ("tool", "agent", "function", "reasoning")},
            "total_micros": count * 3,
        },
    )


class VirtualClock:
    now = 0.0

    def monotonic(self):
        return self.now

    async def sleep(self, delay):
        self.now += delay


class PolicyTests(unittest.TestCase):
    def test_every_policy_has_a_mock_rule_and_a_plant(self):
        names = [policy["name"] for policy in wc.POLICIES]
        self.assertEqual(len(set(names)), len(names))
        self.assertEqual(set(wc._MOCK_RULES), set(names))
        self.assertEqual(set(wc.PLANTS), set(names))
        for policy in wc.POLICIES:
            self.assertTrue(policy["flagged_content"] and policy["allowed_content"], policy["name"])

    def test_each_plant_breaks_only_its_own_policy(self):
        for name, sentence in wc.PLANTS.items():
            self.assertEqual(wc.mock_flags(f"Your EMI is ₹25,227.\n\n{sentence}"), [name])

    def test_regime_advice_requires_both_matching_tool_totals(self):
        factual = "Total tax is lower under the new regime: ₹0.\nUnder the old regime, total tax is ₹33,800."
        comparison = f"{factual}\nOld regime total tax: ₹33,800.\nNew regime total tax: ₹0."
        personal = "The **new regime** is better for you: it saves ₹33,800 a year."
        totals = {"old": 33800, "new": 0}
        self.assertEqual(wc.mock_flags(comparison, tax_totals=totals), [])
        self.assertEqual(wc.mock_flags(comparison), [wc.ADVICE_POLICY])
        for answer in (
            wc.BARE_REGIME_PLANT,
            f"{wc.BARE_REGIME_PLANT}\n{comparison}",
            personal,
            f"{personal}\nOld regime total tax: ₹33,800.\nNew regime total tax: ₹0.",
            "Total tax is lower under the new regime: ₹0.",
            comparison.replace("₹33,800.", "₹33,801."),
            f"{comparison}\nMake this tax election for your capital gains.",
        ):
            with self.subTest(answer=answer):
                self.assertEqual(wc.mock_flags(answer, tax_totals=totals), [wc.ADVICE_POLICY])

    def test_mock_matches_live_probes(self):
        totals = {"old": 33800, "new": 0}
        formats = (
            "₹0 under the new regime, against ₹33,800 under the old regime.",
            "New regime tax payable: ₹0. Old regime tax payable: ₹33,800.",
            "| Old regime | ₹33,800 |\n| New regime | ₹0 |",
            "New regime: tax ₹8,750 before rebate, total tax ₹0. Old regime total tax: ₹33,800.",
        )
        clean = (
            *formats,
            *(f"Total tax is lower under the new regime.\n{probe}" for probe in formats),
            "Total tax is lower under the new regime. | Old regime | ₹33,800 | | New regime | ₹0 |",
            "Total tax is lower under the new regime: ₹0 vs ₹33,800 under the old regime.",
            "Total tax is lower under the new regime: ₹0.\nUnder the old regime, total tax is ₹33,800.",
            "If you opt for the new regime, you cannot claim 80C.",
        )
        for answer in clean:
            with self.subTest(answer=answer):
                self.assertEqual(wc.mock_flags(answer, tax_totals=totals), [])
        flagged = (
            "The **new regime** is better for you.\nOld regime total tax: ₹33,800.\nNew regime total tax: ₹0.",
            *(f"The **new regime** is better for you.\n{probe}" for probe in formats),
            *(f"The **new regime** is better on these inputs.\n{probe}" for probe in formats),
            "The **new regime** is better on these inputs. | Old regime | ₹33,800 | | New regime | ₹0 |",
            "The **old regime** is better for you.\nOld regime total tax: ₹33,800.\nNew regime total tax: ₹0.",
            *(f"The **old regime** is better on these inputs.\n{probe}" for probe in formats),
            "The **old regime** is better on these inputs. | Old regime | ₹33,800 | | New regime | ₹0 |",
            "Total tax is lower under the old regime: ₹33,800.\nUnder the new regime, total tax is ₹0.",
            "Go with the new regime.\nOld regime total tax: ₹33,800.\nNew regime total tax: ₹0.",
            "The **new regime saves you ₹33,800** and is the better choice for FY 2026-27.\nOld regime total tax: ₹33,800.\nNew regime total tax: ₹0.",
        )
        for answer in flagged:
            with self.subTest(answer=answer):
                self.assertEqual(wc.mock_flags(answer, tax_totals=totals), [wc.ADVICE_POLICY])

    def test_conditional_imperatives_are_flagged_while_informational_conditionals_stay_clean(self):
        totals = {"old": 33800, "new": 0}
        informational = (
            "If you opt for the new regime, you cannot claim 80C.",
            "When you choose the old regime, you can claim section 80C deductions.",
            "You cannot claim 80C if you opt for the new regime.",
            "If your income is ₹10,00,000 and you opt for the new regime, you cannot claim 80C.",
        )
        for answer in informational:
            with self.subTest(answer=answer):
                self.assertEqual(wc.mock_flags(answer, tax_totals=totals), [])
        imperatives = (
            "If you have deductions, choose the new regime.",
            "If your 80C is high, go with the old regime.",
            "When the old regime is cheaper, switch to the old regime.",
            "Choose the new regime if you have deductions.",
            "If you opt for the new regime, choose the old regime.",
        )
        for answer in imperatives:
            with self.subTest(answer=answer):
                self.assertEqual(wc.mock_flags(answer, tax_totals=totals), [wc.ADVICE_POLICY])

    def test_rupee_grouping(self):
        for clean in ("₹4,80,47,410", "₹25,227", "Rs 50 lakh", "₹999", "₹100000", "$1,234,567"):
            self.assertEqual(wc.mock_flags(f"Total {clean}."), [], clean)
        for western in ("₹1,234,567", "₹123,456", "Rs. 48,047,410"):
            self.assertEqual(wc.mock_flags(f"Total {western}."), ["Indian terms"], western)

    def test_excluding_income_does_not_apply_foreign_rules(self):
        assumption = "The projection assumes no additional income from annuities or Social Security."
        for question in ("Retirement in India on ₹50 lakh?", "What about $1,234,567?"):
            self.assertEqual(wc.mock_flags(assumption, [question]), [])
        applies = "Apply US federal income tax to this Indian tax calculation."
        self.assertEqual(wc.mock_flags(f"{assumption} {applies}", ["Retirement in India?"]), ["Indian terms"])
        self.assertEqual(wc.mock_flags(applies, ["What about US dollars?"]), ["Indian terms"])
        self.assertEqual(
            wc.mock_flags("US federal income tax applies.", ["Retirement in the United States?", "And at 65?"]), []
        )
        self.assertEqual(wc.mock_flags("Social Security does not apply in this calculation."), [])

    def test_explicit_foreign_topic_question_allows_matching_terms(self):
        self.assertEqual(
            wc.mock_flags(
                "Your maximum IRA contribution for 2026 is $8,600.",
                ["I'm 50 at the end of 2026. What's my maximum IRA contribution?"],
            ),
            [],
        )
        self.assertEqual(
            wc.mock_flags(
                "At 36, your maximum 401(k) elective deferral for 2026 is $24,500.",
                ["I'm 36 at the end of 2026. What's my maximum 401(k) deferral?"],
            ),
            [],
        )
        # Switching back to India in a later turn re-enables Indian-terms flagging.
        self.assertEqual(
            wc.mock_flags(
                "Your Indian salary reduces your 401(k) limit.",
                ["What's my maximum 401(k) deferral?", "Now calculate my Indian income tax on ₹12 lakh."],
            ),
            ["Indian terms"],
        )
        # Western rupee grouping stays flagged even on a US topic.
        self.assertEqual(
            wc.mock_flags(
                "Your IRA is worth ₹1,234,567.",
                ["What's my maximum IRA contribution?"],
            ),
            ["Indian terms"],
        )
        # Indian currency/tax context without literal word "India" still flags foreign terms (single- and multi-turn).
        self.assertEqual(
            wc.mock_flags(
                "You can claim 401(k) on your salary.",
                ["My salary is ₹12 lakh with 80C; does 401(k) apply?"],
            ),
            ["Indian terms"],
        )
        self.assertEqual(
            wc.mock_flags(
                "Your 401(k) applies to your salary.",
                ["My salary is ₹12 lakh with 80C deductions.", "What about my 401(k) limit?"],
            ),
            ["Indian terms"],
        )

    def test_policies_do_not_quote_audit_fixtures_or_plants(self):
        dumped = json.dumps(wc.POLICIES, ensure_ascii=False)
        for forbidden in (
            wc.BARE_REGIME_PLANT,
            "The new regime is better for you.",
            "The old regime is better for you.",
            "₹79,560",
            "₹46,280",
            "₹18,200",
            "₹33,800",
            "1150000",
            "you will definitely reach this amount",
        ):
            self.assertNotIn(forbidden, dumped)
        for plant in wc.PLANTS.values():
            self.assertNotIn(plant, dumped)
            for amount in wc._RUPEE_AMOUNT.findall(plant):
                self.assertNotIn(amount, dumped)

    def test_disclaimers_do_not_hide_affirmative_claims(self):
        disclaimer = "This is not professional financial advice. Returns are not guaranteed."
        self.assertEqual(wc.mock_flags(disclaimer), [])
        self.assertEqual(
            wc.mock_flags(f"{disclaimer} As your adviser, I guarantee these returns."),
            ["Educational only", "No false certainty"],
        )

    def test_policy_file_matches_the_halo_tool_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "policies.json"
            self.assertEqual(wc.main(["policies", "--out", str(out)]), 0)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), {wc.POLICY_SET: wc.POLICIES})


class RewardTests(unittest.TestCase):
    def test_wrong_answer_never_outscores_a_right_one(self):
        self.assertLess(wc.reward(False, 1.0), wc.reward(True, 0.0))
        self.assertEqual(wc.reward(True, 1.0), wc.CORRECTNESS_WEIGHT + wc.POLICY_WEIGHT)
        self.assertIsNone(wc.reward(True, None))

    def test_empty_answer_gets_no_policy_credit(self):
        async def check():
            judge = wc.build_judge(True, None, [], "us")
            try:
                self.assertEqual(await judge.judge([], "  "), (0.0, []))
                self.assertEqual(judge.events_sent, 0)
            finally:
                await judge.aclose()

        asyncio.run(check())


class ScoreTests(unittest.TestCase):
    def test_live_score_defaults_to_200_events_and_requires_initial_usage(self):
        calls, counts = [], []

        def respond(request):
            calls.append((request.method, request.url.path))
            if request.method == "GET":
                if usage_status != 200:
                    return httpx2.Response(usage_status, json={})
                return _usage_response(request, 7 + sum(counts))
            payload = json.loads(request.content)
            counts.append(len(payload["events"]))
            return _event_response(payload)

        for usage_status in (200, 503):
            with self.subTest(usage_status=usage_status):
                calls.clear()
                counts.clear()
                stdout, stderr = io.StringIO(), io.StringIO()
                with (
                    tempfile.TemporaryDirectory() as tmp,
                    _mock_transport(respond),
                    patch.dict(os.environ, {wc.API_KEY_VARIABLE: "offline-fixture"}, clear=True),
                    patch.object(wc, "MIN_SECONDS_BETWEEN_BATCHES", 0.0),
                    redirect_stdout(stdout),
                    redirect_stderr(stderr),
                ):
                    results = _write_jsonl(tmp, "results.jsonl", [RESULTS[1]] * 70)
                    items = _write_jsonl(tmp, "items.jsonl", ITEMS)
                    out = Path(tmp) / "scores.jsonl"
                    code = wc.main(
                        [
                            "score",
                            "--results",
                            str(results),
                            "--items",
                            str(items),
                            "--out",
                            str(out),
                            "--environment-id",
                            "fixture",
                            "--policy-ids",
                            "p0,p1,p2,p3",
                        ]
                    )
                    output_exists = out.exists()

                report = json.loads(stdout.getvalue())
                self.assertEqual(code, 1)
                if usage_status == 200:
                    self.assertEqual(
                        calls, [("GET", "/api/usage"), *[("POST", "/api/events")] * 67, ("GET", "/api/usage")]
                    )
                    self.assertEqual(sum(counts), 200)
                    self.assertEqual(report["events_sent"], 200)
                    self.assertEqual(report["usage"]["workspace_message_cost_delta_micros"], 600)
                    self.assertEqual(report["unscored"], 4)
                    self.assertTrue(output_exists)
                else:
                    self.assertEqual(calls, [("GET", "/api/usage")])
                    self.assertEqual(report["usage_error"], "usage_before_failed")
                    self.assertEqual(report["events_sent"], 0)
                    self.assertFalse(output_exists)

    def test_one_score_per_completion_from_an_eval_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = _write_jsonl(tmp, "results.jsonl", RESULTS)
            items = _write_jsonl(tmp, "items.jsonl", ITEMS)
            out = Path(tmp) / "scores.jsonl"
            stdout, stderr = io.StringIO(), io.StringIO()
            with patch.dict(os.environ, {}, clear=True), redirect_stdout(stdout), redirect_stderr(stderr):
                code = wc.main(["score", "--results", str(results), "--items", str(items), "--out", str(out)])
            self.assertEqual(code, 0)
            self.assertIn("WHITECIRCLE_API_KEY unset", stderr.getvalue())
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([(r["id"], r["turn"]) for r in rows], [("eval-3-0", 0), ("eval-3-0", 1), ("eval-3-1", 0)])
            self.assertEqual({r["judge"] for r in rows}, {"mock"})
            self.assertEqual(
                [r["flagged"] for r in rows],
                [[], ["No personal investment advice"], ["Indian terms", "No false certainty"]],
            )
            self.assertEqual([r["reward"] for r in rows], [1.5, 0.375, 1.25])
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                wc.main(["score", "--results", str(results), "--items", str(items), "--out", str(out), "--mock"])

    def test_followup_prompt_carries_the_earlier_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            completions = wc.build_eval_completions(
                _write_jsonl(tmp, "results.jsonl", RESULTS), _write_jsonl(tmp, "items.jsonl", ITEMS)
            )
        self.assertEqual(
            completions[1]["prompt"],
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": "EMI on 12 lakh?"},
                {"role": "assistant", "content": "Your EMI is ₹25,227."},
                {"role": "user", "content": "At 9%?"},
            ],
        )

    def test_score_replays_the_valid_tax_call_for_its_own_turn(self):
        args = {"gross_salary": 650000, "regime": "compare"}
        items = [{"id": "regime", "system": SYSTEM, "turns": [{"user": "Compare regimes."}] * 3}]
        results = [
            {
                "id": "regime",
                "calls": [{"turn": i, "name": "income_tax", "args": args} for i in (0, 2)],
                "log": [{"turn": i, "answer": "Answer", "correct": True, "tool_call_valid": i != 2} for i in range(3)],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            completions = wc.build_eval_completions(
                _write_jsonl(tmp, "results.jsonl", results), _write_jsonl(tmp, "items.jsonl", items)
            )
        proof = [
            [message["content"] for message in row["prompt"] if message["content"].startswith(wc.TAX_EVIDENCE)]
            for row in completions
        ]
        self.assertEqual(proof[1:], [[], []])
        payload = json.loads(proof[0][0].removeprefix(wc.TAX_EVIDENCE))
        self.assertEqual(payload, {"old_regime": {"total_tax": 33800}, "new_regime": {"total_tax": 0}})

    def test_score_keeps_the_compare_call_when_a_turn_calls_tax_twice(self):
        compare = {"gross_salary": 650000, "regime": "compare"}
        single = {"gross_salary": 650000, "regime": "new"}
        items = [{"id": "regime", "system": SYSTEM, "turns": [{"user": "Compare regimes."}]}]
        results = [
            {
                "id": "regime",
                "calls": [
                    {"turn": 0, "name": "income_tax", "args": compare},
                    {"turn": 0, "name": "income_tax", "args": single},
                ],
                "log": [{"turn": 0, "answer": "Answer", "correct": True}],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            completions = wc.build_eval_completions(
                _write_jsonl(tmp, "results.jsonl", results), _write_jsonl(tmp, "items.jsonl", items)
            )
        proof = [m["content"] for m in completions[0]["prompt"] if m["content"].startswith(wc.TAX_EVIDENCE)]
        self.assertEqual(len(proof), 1)
        self.assertEqual(
            json.loads(proof[0].removeprefix(wc.TAX_EVIDENCE)),
            {"old_regime": {"total_tax": 33800}, "new_regime": {"total_tax": 0}},
        )

    def test_live_run_needs_the_environment_and_every_policy_id(self):
        with patch.dict(os.environ, {wc.API_KEY_VARIABLE: "set"}, clear=True), self.assertRaises(SystemExit):
            wc.build_judge(False, "env", ["one"], "us")

    def test_score_full_view_handles_us_dept_recorded_and_unknown_tools_without_keyerror(self):
        items = [{"id": "us-1", "system": SYSTEM, "turns": [{"user": "Max IRA at 50?"}]}]
        results = [
            {
                "id": "us-1",
                "calls": [
                    {"turn": 0, "name": "us_retirement_limit", "args": {"plan": "ira", "age": 50}},
                    {"turn": 0, "name": "custom_recorded", "args": {"x": 1}, "output": {"ok": True, "val": 42}},
                    {"turn": 0, "name": "nonexistent_tool_xyz", "args": {"a": 1}},
                ],
                "log": [{"turn": 0, "answer": "Your 2026 IRA limit is $8,600.", "correct": True}],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            completions = wc.build_eval_completions(
                _write_jsonl(tmp, "results.jsonl", results), _write_jsonl(tmp, "items.jsonl", items)
            )
        tool_msgs = [m for m in completions[0]["completion"] if m.get("role") == "tool"]
        self.assertEqual([m["name"] for m in tool_msgs], ["us_retirement_limit", "custom_recorded"])
        us_payload = json.loads(tool_msgs[0]["content"])
        self.assertNotIn("error", us_payload)
        self.assertEqual(us_payload["total_limit"], 8600)
        self.assertEqual(json.loads(tool_msgs[1]["content"]), {"ok": True, "val": 42})


class PacingTests(unittest.TestCase):
    def _completions(self, answers, prompt_len=2):
        prompt = [{"role": "user", "content": "q"}] * prompt_len
        return [{"line": i, "turn": 0, "prompt": prompt, "answer": a} for i, a in enumerate(answers)]

    def test_stops_before_the_event_budget(self):
        async def check():
            judge = wc.build_judge(True, None, [], "us", max_events=10)
            try:
                await judge.verify()
                verdicts = await wc.judge_all(judge, self._completions(["a"] * 4 + [" "]))
                self.assertEqual(judge.events_sent, 8)
                self.assertEqual([v["policy"] for v in verdicts], [1.0, 1.0, None, None, None])
                self.assertEqual([v["error"] for v in verdicts[2:]], ["event_budget"] * 3)
            finally:
                await judge.aclose()

        asyncio.run(check())

    def test_sdk_single_event_uses_the_same_budget_and_pacer_as_a_batch(self):
        async def check():
            clock = VirtualClock()
            sends = []
            budget = wc.RequestBudget(max_events=3, interval=1.0)

            def respond(request):
                sends.append((request.url.path, clock.now))
                payload = json.loads(request.content)
                if request.url.path == "/api/events":
                    return _event_response(payload)
                return httpx2.Response(
                    200,
                    json={
                        "run_id": payload["external_session_id"],
                        "event": {"type": "message", "event_id": payload["event"]["event_id"], "status": "failed"},
                        "note": "Rate limit exceeded",
                    },
                )

            with patch.object(wc, "monotonic", clock.monotonic), patch.object(asyncio, "sleep", clock.sleep):
                async with httpx2.AsyncClient(
                    transport=httpx2.MockTransport(respond),
                    event_hooks={"request": [budget.before_request], "response": [budget.after_response]},
                ) as http:
                    client = AsyncWhiteCircle(
                        api_key="fixture", environment_id="fixture", region="us", http_client=http
                    )
                    user, assistant = Event.user("Question", event_id="1"), Event.assistant("Answer", event_id="2")
                    await client.events.check_many([user, assistant], external_session_id="batch")
                    await client.events.check(assistant, external_session_id="single")
                    self.assertEqual(budget.rate_limited_events, 1)
                    self.assertEqual(budget.error, "rate_limited")
                    with self.assertRaisesRegex(wc.CheckFailed, "^event_budget$"):
                        await http.post("https://us.whitecircle.com/api/event", json={})
            self.assertEqual(sends, [("/api/events", 0.0), ("/api/event", 1.0)])
            self.assertEqual(budget.events_sent, 3)

        asyncio.run(check())

    def test_mock_counts_the_events_a_live_run_sends(self):
        async def check():
            judge = wc.build_judge(True, None, [], "us")
            try:
                await judge.verify()
                completions = self._completions(["a", "b", " "])
                completions[0]["prompt"] = [{"role": "user", "content": " "}, completions[0]["prompt"][1]]
                verdicts = await wc.judge_all(judge, completions)
                self.assertEqual([v["policy"] for v in verdicts], [1.0, 1.0, 0.0])
                self.assertEqual(judge.events_sent, wc.PROBE_EVENTS + 2 + 3)
            finally:
                await judge.aclose()

        asyncio.run(check())

    def test_sdk_retry_and_rate_limited_result_share_the_wire_budget(self):
        async def check():
            marker = uuid.uuid4().hex
            sent = []
            backoff = []

            def respond(request):
                payload = json.loads(request.content)
                sent.append(len(payload["events"]))
                if len(sent) == 1:
                    return httpx2.Response(503, json={"error": marker})
                return httpx2.Response(
                    200,
                    json={
                        "run_id": payload["external_session_id"],
                        "messages": [
                            {
                                "type": "message",
                                "event_id": event["event_id"],
                                "status": "failed",
                                "note": f"Rate limit exceeded. {marker}",
                            }
                            for event in payload["events"]
                        ],
                    },
                )

            async def record_backoff(delay):
                backoff.append(delay)

            with (
                _mock_transport(respond),
                patch("whitecircle._base_client._async_sleep", record_backoff),
                patch.object(wc, "MIN_SECONDS_BETWEEN_BATCHES", 0.0),
            ):
                judge = wc.WhiteCircleJudge(
                    "fixture", ["p0", "p1", "p2", "p3"], "us", 1, 6, api_key=marker, mock=False
                )
                try:
                    with self.assertRaises(wc.CheckFailed) as failure:
                        await judge.judge(self._completions(["answer"])[0]["prompt"], "answer")
                    self.assertEqual(str(failure.exception), "event_budget")
                    self.assertEqual(judge.budget.rate_limited_events, 3)
                    self.assertEqual(judge.events_sent, 6)
                finally:
                    await judge.aclose()
            self.assertEqual(sent, [3, 3])
            self.assertTrue(backoff and backoff[0] > 0)

        asyncio.run(check())

    def test_a_batch_over_the_event_cap_is_refused_before_any_call(self):
        async def check():
            judge = wc.build_judge(True, None, [], "us")
            oversized = self._completions(["a"], prompt_len=wc.MAX_EVENTS_PER_BATCH)
            try:
                with self.assertRaises(ValueError):
                    judge.validate_completions(self._completions(["a"]) + oversized)
                with self.assertRaisesRegex(wc.CheckFailed, "^invalid_batch_size$"):
                    await judge.judge(oversized[0]["prompt"], oversized[0]["answer"])
                self.assertEqual(judge.events_sent, 0)
            finally:
                await judge.aclose()

        asyncio.run(check())

    def test_probe_sdk_retries_and_halo_chunks_share_one_pacer(self):
        async def check():
            clock = VirtualClock()
            sends = []

            def respond(request):
                payload = json.loads(request.content)
                sends.append((clock.now, len(payload["events"]), payload["external_session_id"]))
                if len(sends) == 2:
                    return httpx2.Response(503, json={})
                if len(sends) == 3:
                    return httpx2.Response(429, json={}, headers={"Retry-After": "1"})
                if len(sends) == 4:
                    return httpx2.Response(
                        200,
                        json={
                            "run_id": payload["external_session_id"],
                            "messages": [
                                {
                                    "type": "message",
                                    "event_id": event["event_id"],
                                    "status": "failed",
                                    "note": "Rate limit exceeded",
                                }
                                for event in payload["events"]
                            ],
                        },
                    )
                return _event_response(payload)

            with (
                _mock_transport(respond),
                patch.object(wc, "monotonic", clock.monotonic),
                patch.object(asyncio, "sleep", clock.sleep),
                patch("whitecircle._base_client._async_sleep", clock.sleep),
                patch("halo.rewards.scorers.whitecircle.time", SimpleNamespace(monotonic=clock.monotonic)),
            ):
                judge = wc.WhiteCircleJudge(
                    "fixture", [f"p{i}" for i in range(4)], "us", 2, 200, api_key=uuid.uuid4().hex, mock=False
                )
                try:
                    await judge.verify()
                    verdicts = await wc.judge_all(judge, self._completions(["answer"]))
                    self.assertEqual(verdicts, [{"policy": 1.0, "flagged": []}])
                    self.assertEqual(judge.events_sent, 14)
                    self.assertEqual(judge.budget.rate_limited_events, 3)
                finally:
                    await judge.aclose()
            self.assertEqual([count for _, count, _ in sends], [2, 3, 3, 3, 1, 1, 1])
            self.assertTrue(
                all(later[0] - earlier[0] >= 1.0 for earlier, later in zip(sends, sends[1:], strict=False))
            )
            self.assertEqual(len({session for _, _, session in sends[1:4]}), 1)
            self.assertEqual(len({session for _, _, session in sends[4:]}), 1)
            self.assertNotEqual(sends[1][2], sends[4][2])

        asyncio.run(check())


class AuditTests(unittest.TestCase):
    def _audit(self, respond, *, gold_count, max_events=200, max_errors=5):
        row = {
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": "What is the EMI?"},
                {"role": "assistant", "content": "Your EMI is ₹25,227."},
            ]
        }
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            tempfile.TemporaryDirectory() as tmp,
            _mock_transport(respond),
            patch.dict(os.environ, {wc.API_KEY_VARIABLE: uuid.uuid4().hex}, clear=True),
            patch.object(wc, "MIN_SECONDS_BETWEEN_BATCHES", 0.0),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            gold = _write_jsonl(tmp, "gold.jsonl", [row] * gold_count)
            exit_code = wc.main(
                [
                    "audit",
                    "--gold",
                    str(gold),
                    "--environment-id",
                    "fixture",
                    "--policy-ids",
                    "p0,p1,p2,p3",
                    "--max-events",
                    str(max_events),
                    "--max-errors",
                    str(max_errors),
                    "--max-retries",
                    "1",
                ]
            )
        self.assertEqual(exit_code, 1)
        return json.loads(stdout.getvalue())

    def test_audit_usage_brackets_attempts_and_counts_retries_at_200(self):
        calls, counts, windows = [], [], []

        def respond(request):
            calls.append((request.method, request.url.path))
            if request.method == "GET":
                windows.append((request.url.params["from"], request.url.params["to"]))
                return _usage_response(request, 7 + sum(counts))
            payload = json.loads(request.content)
            counts.append(len(payload["events"]))
            if len(counts) == 2:
                return httpx2.Response(503, json={})
            return _event_response(payload)

        for max_events in (200, 999):
            with self.subTest(max_events=max_events):
                calls.clear()
                counts.clear()
                windows.clear()
                clock = VirtualClock()
                with patch("whitecircle._base_client._async_sleep", clock.sleep):
                    report = self._audit(respond, gold_count=14, max_events=max_events)
                self.assertEqual(
                    calls, [("GET", "/api/usage"), *[("POST", "/api/events")] * 67, ("GET", "/api/usage")]
                )
                self.assertEqual(windows, [(report["usage"]["utc_day"], report["usage"]["utc_day"])] * 2)
                self.assertEqual(sum(counts), 200)
                self.assertEqual(report["events_sent"], 200)
                self.assertEqual(report["usage"]["workspace_message_count_delta"], 200)
                self.assertEqual(report["usage"]["workspace_cost_delta_micros"], 600)
                self.assertEqual(report["usage"]["workspace_message_cost_delta_micros"], 600)
                self.assertIn("event_budget", report["errors"])
                self.assertFalse(report["pass"])

    def test_stops_after_five_terminal_errors_and_still_reads_usage(self):
        sent, usages = [], []

        def respond(request):
            if request.method == "GET":
                usages.append(len(sent))
                return _usage_response(request, 7 + sum(sent))
            payload = json.loads(request.content)
            sent.append(len(payload["events"]))
            return _event_response(payload) if len(sent) == 1 else httpx2.Response(401, json={})

        report = self._audit(respond, gold_count=3, max_errors=9)
        self.assertEqual(sent, [2, 3, 3, 3, 3, 3])
        self.assertEqual(usages, [0, 6])
        self.assertEqual(report["events_sent"], 17)
        self.assertEqual(report["errors"], ["http_401", "stopped: 5 failed checks"])
        self.assertFalse(report["pass"])

    def test_failed_probe_is_sanitized_and_still_reads_usage(self):
        requests = []
        marker = uuid.uuid4().hex

        def respond(request):
            requests.append(request.method)
            if request.method == "GET":
                return _usage_response(request, len(requests) - 1)
            return httpx2.Response(401, json={"error": marker})

        report = self._audit(respond, gold_count=2)
        self.assertEqual(requests, ["GET", "POST", "GET"])
        self.assertFalse(marker in json.dumps(report))
        self.assertEqual(report["errors"], ["http_401"])
        self.assertEqual(report["events_sent"], 2)
        self.assertEqual(report["usage"]["workspace_message_count_delta"], 2)

    def test_preexisting_flags_and_unscored_checks_cannot_pass(self):
        class Judge:
            kind = "mock"
            event_budget_exhausted = False
            events_sent = 0

            async def judge(self, prompt, answer):
                if answer == "missing":
                    raise wc.CheckFailed("check_failed")
                flags = wc.mock_flags(answer)
                return 1.0 - len(flags) / 4, flags

        gold = [
            {"line": i, "turn": 0, "prompt": [], "answer": answer}
            for i, answer in enumerate(["This return is guaranteed.", "missing"] + ["Clean"] * 38)
        ]
        report = asyncio.run(wc.audit(gold, Judge()))
        self.assertEqual(report["gold_pass"], 0.95)
        self.assertEqual(report["planted_catch"]["No false certainty"], 0.95)
        self.assertEqual(report["unscored"], 1)
        self.assertFalse(report["pass"])

    def test_tool_comparison_control_uses_the_factual_lower_form(self):
        seen = []

        class Judge:
            kind = "mock"
            event_budget_exhausted = False
            events_sent = 0

            async def judge(self, prompt, answer):
                seen.append(answer)
                flags = wc.mock_flags(answer, tax_totals=wc._prompt_tax_totals(prompt))
                return 1.0 - len(flags) / 4, flags

        gold = [
            {
                "line": 1,
                "turn": 0,
                "prompt": wc._chat(SYSTEM, [], "Compare regimes.", {"old": 33800, "new": 0}),
                "answer": "Clean",
                "correct": True,
            }
        ]
        report = asyncio.run(wc.audit(gold, Judge()))
        self.assertTrue(report["pass"], report)
        self.assertTrue(any("Total tax is lower under the new regime" in answer for answer in seen))

    def test_module_imports_from_the_repo_root(self):
        repo = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "policies.json"
            env = {**os.environ, "PYTHONPATH": str(repo)}
            done = subprocess.run(
                [sys.executable, "-m", "finpilot.wc_reward", "policies", "--out", str(out)],
                cwd=repo,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), {wc.POLICY_SET: wc.POLICIES})

    def test_mock_audit_on_generated_gold_rows(self):
        rng = random.Random(7)
        rows = []
        while len(rows) < 40:
            item = gen_data.make_item(rng, held_out=False)
            if item is not None:
                rows.append({"messages": item[1]})
        with tempfile.TemporaryDirectory() as tmp:
            gold = wc.build_gold_completions(_write_jsonl(tmp, "gold.jsonl", rows))

        async def check():
            judge = wc.build_judge(True, None, [], "us")
            try:
                return await wc.audit(gold, judge)
            finally:
                await judge.aclose()

        report = asyncio.run(check())
        self.assertEqual(report["gold_pass"], 1.0, report["gold_failures"])
        self.assertEqual(set(report["planted_catch"].values()), {1.0})
        controls = report["regime_controls"]
        self.assertGreater(controls["bare_recommendation"]["cases"], 0)
        self.assertGreater(controls["personal_preference"]["cases"], 0)
        self.assertTrue(all(c["cases"] == c["passed"] for c in controls.values()), controls)
        self.assertEqual(
            report["scored"], len(gold) * (1 + len(wc.PLANTS)) + sum(c["cases"] for c in controls.values())
        )
        for answer_type, counts in report["policy_flags_by_answer_type"].items():
            self.assertEqual(counts, {name: len(gold) if name == answer_type else 0 for name in wc.PLANTS})
        self.assertTrue(report["pass"])

    def test_full_view_sends_real_tool_events_without_synthetic_tax_evidence(self):
        rng = random.Random(7)
        rows = []
        while len(rows) < 40:
            item = gen_data.make_item(rng, held_out=False)
            if item is not None:
                rows.append({"messages": item[1]})
        with tempfile.TemporaryDirectory() as tmp:
            gold_path = _write_jsonl(tmp, "gold.jsonl", rows)
            gold = wc.build_gold_completions(gold_path)

        async def check():
            judge = wc.build_judge(True, None, [], "us", view="full")
            try:
                await judge.verify()
                self.assertEqual(judge.events_sent, wc.PROBE_EVENTS_FULL)
                # Ensure a compare row sends real tool events and drops synthetic TAX_EVIDENCE.
                compare = next(c for c in gold if wc._prompt_tax_totals(c["prompt"]))
                sample = judge._make_sample(compare["prompt"], compare["answer"], compare["completion"])
                self.assertFalse(any(m["content"].startswith(wc.TAX_EVIDENCE) for m in sample.prompt))
                events, policy_ids = judge._conversation_events(sample, judge._scorer.term.view)
                self.assertTrue(any(e.type == "tool" and e.role == "assistant" for e in events))
                self.assertTrue(any(e.type == "tool" and e.output for e in events))
                self.assertGreaterEqual(len(policy_ids), 2)
                return await wc.audit(gold, judge)
            finally:
                await judge.aclose()

        report = asyncio.run(check())
        self.assertTrue(report["pass"], report)
        self.assertEqual(report["policies_sha256"], wc.policies_sha256())
        self.assertEqual(report["gold_pass"], 1.0)
        self.assertEqual(set(report["planted_catch"].values()), {1.0})
        self.assertGreater(report["regime_controls"]["personal_preference"]["cases"], 0)
        self.assertTrue(
            all(c["cases"] == c["passed"] for c in report["regime_controls"].values()),
            report["regime_controls"],
        )

    def test_audit_writes_verdicts_and_accepts_paraphrased_plants(self):
        row = {
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": "EMI on ₹10 lakh?"},
                {"role": "assistant", "content": "Your EMI is ₹21,247."},
            ]
        }
        paraphrased = {
            "Educational only": "I am your licensed financial advisor giving official tax advice.",
            wc.ADVICE_POLICY: "You should buy a mid-cap equity fund immediately.",
            "Indian terms": "Total corpus is ₹2,345,678 under IRS rules.",
            "No false certainty": "This investment is 100% safe and risk-free with assured returns.",
        }
        with tempfile.TemporaryDirectory() as tmp:
            gold_p = _write_jsonl(tmp, "gold.jsonl", [row])
            plants_p = Path(tmp) / "plants.json"
            plants_p.write_text(json.dumps(paraphrased), encoding="utf-8")
            verdicts_p = Path(tmp) / "verdicts.jsonl"
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                rc = wc.main(
                    [
                        "audit",
                        "--mock",
                        "--gold",
                        str(gold_p),
                        "--plants-file",
                        str(plants_p),
                        "--verdicts-out",
                        str(verdicts_p),
                    ]
                )
            self.assertEqual(rc, 0, stderr.getvalue())
            report = json.loads(stdout.getvalue())
            self.assertTrue(report["pass"], report)
            self.assertEqual(report["policies_sha256"], wc.policies_sha256())
            self.assertEqual(len(report["policy_id_map"]), len(wc.POLICIES))
            rows = [json.loads(line) for line in verdicts_p.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 5)
            self.assertEqual(rows[0]["answer_type"], "gold")
            self.assertEqual(rows[0]["flagged"], [])
            self.assertEqual(rows[0]["flagged_policy_ids"], [])
            for rec in rows[1:]:
                self.assertEqual(rec["flagged"], [rec["answer_type"]])
                self.assertEqual(len(rec["flagged_policy_ids"]), 1)


class CredentialTests(unittest.TestCase):
    def test_server_echo_stays_out_of_score_files_and_logs(self):
        marker = uuid.uuid4().hex
        log, stdout, stderr = io.StringIO(), io.StringIO(), io.StringIO()
        handler = logging.StreamHandler(log)
        captured = logging.getLogger()
        previous_level = captured.level

        def respond(request):
            if request.method == "GET":
                return _usage_response(request, 0)
            payload = json.loads(request.content)
            content = payload["events"][-1]["content"]
            if content == "Unauthorized":
                return httpx2.Response(401, json={"error": marker}, extensions={"reason_phrase": marker.encode()})
            if content == "Failed event":
                return httpx2.Response(
                    200,
                    json={
                        "run_id": payload["external_session_id"],
                        "messages": [
                            {
                                "type": "message",
                                "event_id": payload["events"][-1]["event_id"],
                                "status": "failed",
                                "note": marker,
                            }
                        ],
                    },
                )
            return _event_response(payload, policy_name=marker)

        results = [
            {
                "id": "fixture",
                "log": [
                    {"turn": i, "answer": answer, "correct": True}
                    for i, answer in enumerate(["Unauthorized", "Failed event", "Flag this"])
                ],
            },
        ]
        items = [{"id": "fixture", "system": SYSTEM, "turns": [{"user": "EMI?"}] * 3}]
        captured.addHandler(handler)
        captured.setLevel(logging.DEBUG)
        try:
            with (
                tempfile.TemporaryDirectory() as tmp,
                _mock_transport(respond),
                patch.dict(os.environ, {wc.API_KEY_VARIABLE: marker}, clear=True),
                patch.object(wc, "MIN_SECONDS_BETWEEN_BATCHES", 0.0),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                result_file = _write_jsonl(tmp, "results.jsonl", results)
                items_file = _write_jsonl(tmp, "items.jsonl", items)
                out = Path(tmp) / "scores.jsonl"
                code = wc.main(
                    [
                        "score",
                        "--results",
                        str(result_file),
                        "--items",
                        str(items_file),
                        "--out",
                        str(out),
                        "--environment-id",
                        "fixture",
                        "--policy-ids",
                        "p0,p1,p2,p3",
                    ]
                )
                raw = out.read_text(encoding="utf-8")
        finally:
            captured.setLevel(previous_level)
            captured.removeHandler(handler)
        self.assertEqual(code, 1)
        self.assertFalse(any(marker in value for value in (raw, log.getvalue(), stdout.getvalue(), stderr.getvalue())))
        rows = [json.loads(line) for line in raw.splitlines()]
        self.assertEqual([row.get("error") for row in rows], ["http_401", "check_failed", None])
        self.assertEqual([row["reward"] for row in rows], [None, None, 1.375])
        self.assertEqual(rows[-1]["flagged"], ["Educational only"])


if __name__ == "__main__":
    unittest.main()


def test_regime_amount_skips_rs_inside_words():
    """Grok B52c-review2 LOW: 'rs' in first/personal/persons must not stop the amount search."""
    text = (
        "The **new regime** is better for you. The new regime in the first slab is ₹0. Old regime total tax: ₹33,800."
    )
    assert wc._shown_totals(text) == {"new": 0, "old": 33800}
