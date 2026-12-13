"""Tests for corpus retention, holdout isolation and the v3 loss gate."""

import unittest
from types import SimpleNamespace

from assemble_sft_v3 import ROW_FEATURES, select_replay_rows, validate_disjoint
from datasets import Dataset
from sft_v3_guard import SFTLossGate


class CorpusTests(unittest.TestCase):
    def test_replay_sampling_is_seeded_and_preserves_source_order(self):
        rows = list(range(2400))
        selected = select_replay_rows(rows, 1500)
        self.assertEqual(selected, sorted(set(selected)))
        self.assertEqual(len(selected), 1500)
        self.assertEqual(selected, select_replay_rows(rows, 1500))
        self.assertEqual(rows, select_replay_rows(rows, 2400))
        with self.assertRaisesRegex(ValueError, "Replay rows"):
            select_replay_rows(rows, 1499)

    def test_holdout_rejects_digit_masked_follow_up(self):
        turns = [{"role": "user", "content": "Try a monthly calculation."}]
        validate_disjoint([{"messages": turns}], ["What about 19 payments?"])
        turns.append({"role": "user", "content": "WHAT about   20 payments?"})
        with self.assertRaisesRegex(ValueError, "holdout prompt"):
            validate_disjoint([{"messages": turns}], ["What about 19 payments?"])

    def test_mixed_tool_schemas_keep_their_own_keys(self):
        rows = [
            {"messages": [], "tools": [{"properties": {"age": {"type": "integer"}}}], "reasoning_effort": "none"},
            {"messages": [], "tools": [{"properties": {"city": {"enum": ["Delhi"]}}}], "reasoning_effort": "none"},
        ]
        self.assertEqual(list(Dataset.from_list(rows, features=ROW_FEATURES)), rows)


class LossGateTests(unittest.TestCase):
    def setUp(self):
        self.callback = SFTLossGate()
        self.state = SimpleNamespace(global_step=0)
        self.callback.on_train_begin(None, self.state, None)

    def test_nonfinite_logged_loss_stops(self):
        self.state.global_step = 3
        with self.assertRaisesRegex(RuntimeError, "Non-finite loss at step 3"):
            self.callback.on_log(None, self.state, None, {"loss": float("nan")})

    def test_step_50_loss_uses_unrounded_value(self):
        self.state.global_step = 50
        with self.assertRaisesRegex(RuntimeError, "above 0.25"):
            self.callback.on_log(None, self.state, None, {"eval_loss": 0.250001})
        self.callback.on_log(None, self.state, None, {"eval_loss": 0.25})
        self.state.global_step = 51
        self.callback.on_step_end(None, self.state, None)

    def test_missing_step_50_evaluation_stops(self):
        self.state.global_step = 51
        with self.assertRaisesRegex(RuntimeError, "Missing held-out loss at step 50"):
            self.callback.on_step_end(None, self.state, None)

    def test_full_training_cannot_finish_before_gate(self):
        with self.assertRaisesRegex(RuntimeError, "Training ended before"):
            self.callback.on_train_end(SimpleNamespace(max_steps=-1), self.state, None)
        self.callback.on_train_end(SimpleNamespace(max_steps=3), self.state, None)
