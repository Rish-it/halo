"""Check paired statistics and failure handling without private run artifacts."""

import unittest

from .peer_recompute import bootstrap, comparison, holm, mde, records


class PeerRecomputeTest(unittest.TestCase):
    def test_tat_none_pairing_is_independent_of_order(self):
        v7 = {i: i < 12 for i in range(32)}
        peer = {i: 9 <= i < 16 for i in reversed(range(32))}
        row = comparison("peer", "tatqa-none", "extracted", v7, peer, 256, "", 21)
        self.assertEqual((row["b"], row["c"]), (9, 4))
        self.assertEqual(row["p"], 0.266845703125)
        self.assertEqual(row["delta_pp"], 15.625)
        self.assertLess(row["low_pp"], 0)
        self.assertGreater(row["high_pp"], 0)
        peer.pop(1)
        with self.assertRaises(ValueError):
            comparison("peer", "tatqa-none", "extracted", v7, peer, 256, "", 21)

    def test_holm_preserves_ties_and_running_maximum(self):
        rows = [{"p": p} for p in (0.6, 0.01, 0.011, 0.01)]
        holm(rows, "adjusted")
        self.assertEqual([r["adjusted"] for r in rows], [0.6, 0.04, 0.04, 0.04])

    def test_power_and_bootstrap_boundaries(self):
        self.assertEqual(bootstrap(32, 0, 0), (0, 0))
        self.assertEqual(bootstrap(32, 32, 0), (100, 100))
        self.assertIsNone(mde(40, 9, 21))
        self.assertAlmostEqual(mde(40, 10, 21), 25 * (2 * 0.8**0.1 - 1), places=8)

    def test_truncation_overrides_saved_success_and_duplicates_fail(self):
        row = {"id": "x", "correct": True, "turns": [{"finish_reason": "length", "correct": True}]}
        report = {"items": {"bfcl": [row]}}
        self.assertFalse(records(report, "bfcl", ["x"])["x"]["correct"])
        self.assertTrue(row["correct"])
        report["items"]["bfcl"].append(row)
        with self.assertRaises(ValueError):
            records(report, "bfcl", ["x"])
