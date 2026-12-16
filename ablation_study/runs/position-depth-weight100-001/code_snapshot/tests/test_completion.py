"""Black-box acceptance checks for a completed smoke run, never a campaign launcher."""
from collections import defaultdict
import json
import os
from pathlib import Path
import unittest


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def check_curves(test, records):
    curves = defaultdict(dict)
    for row in records:
        key = tuple(row[name] for name in ("source", "root_id", "backend", "continuation", "action"))
        horizon = row["horizon"]
        test.assertNotIn(horizon, curves[key])
        test.assertLessEqual(horizon, row["remaining_steps"])
        n = row["samples"]
        test.assertGreater(n, 0)
        counts = [row[name] for name in ("deaths", "wins", "truncations")]
        test.assertGreaterEqual(min(counts), 0)
        test.assertLessEqual(sum(counts), n)
        test.assertAlmostEqual(row["risk"], row["deaths"] / n)
        curves[key][horizon] = (n, row["deaths"])

    test.assertTrue(curves)
    for curve in curves.values():
        values = [curve[h] for h in sorted(curve)]
        test.assertEqual(len({n for n, _ in values}), 1)
        test.assertEqual(values, sorted(values))
    return curves


class RiskChecks(unittest.TestCase):
    def test_invalid_prefixes_rejected(self):
        first = dict(source="ppo", root_id="a", backend="wam", continuation="uniform",
                     action=1, horizon=1, remaining_steps=5, samples=4, deaths=1,
                     wins=0, truncations=0, risk=0.25)
        last = dict(first, horizon=5, deaths=2, risk=0.5)
        check_curves(self, [first, last])
        for change in (dict(horizon=6), dict(deaths=0, risk=0), dict(samples=8, risk=0.25),
                       dict(wins=3), dict(risk=1), dict(horizon=1)):
            with self.assertRaises(AssertionError):
                check_curves(self, [first, last | change])


@unittest.skipUnless(os.getenv("ABLATION_RUN"), "set ABLATION_RUN to completed smoke output")
class Completion(unittest.TestCase):
    def setUp(self):
        self.run = Path(os.environ["ABLATION_RUN"])
        self.manifest = json.loads((self.run / "manifest.json").read_text())

    def test_provenance(self):
        self.assertEqual(self.manifest["status"], "complete")
        for field in ("schema_version", "base_commit", "source_commit", "device",
                      "seeds", "settings", "versions", "checkpoint_hashes"):
            self.assertTrue(self.manifest[field], field)
        self.assertRegex(self.manifest["checkpoint_hashes"]["ppo"], r"^[0-9a-f]{64}$")

    def test_episodes(self):
        seen = set()
        controllers = set()
        for episode in rows(self.run / "episodes.jsonl"):
            self.assertNotIn(episode["task_id"], seen)
            seen.add(episode["task_id"])
            controllers.add(episode["controller"])
            self.assertEqual(episode["execution"], "berkeley")
            self.assertIn(episode["outcome"], ("loss", "win", "truncation"))
            initial = episode["initial_food"]
            remaining = episode["remaining_food"]
            self.assertGreater(initial, 0)
            self.assertTrue(0 <= remaining <= initial)
            self.assertEqual(episode["collected_food"], initial - remaining)
            self.assertAlmostEqual(episode["food_fraction"], (initial - remaining) / initial)
            self.assertTrue(0 < episode["turns"] <= 1000)
            score = 0
            turns = 0
            for decision in rows(self.run / episode["trace_ref"]):
                self.assertEqual(decision["turn"], turns)
                mask = decision["legal_mask"]
                action = decision["action"]
                self.assertTrue(0 <= action < len(mask) and mask[action])
                score += decision["score_delta"]
                self.assertAlmostEqual(score, decision["score"])
                self.assertTrue(decision["state_ref"])
                turns += 1
            self.assertEqual(turns, episode["turns"])
            self.assertAlmostEqual(score, episode["native_score"])
            self.assertTrue(0 <= episode["active_transitions"] <= episode["allocated_transitions"])
        self.assertTrue({"ppo", "random", "mc", "shooting", "cem"} <= controllers)

    def test_matched_risk(self):
        curves = check_curves(self, rows(self.run / "risk.jsonl"))
        sources = set()
        for root in rows(self.run / "roots.jsonl"):
            if not root["matched"]:
                continue
            sources.add(root["source"])
            expected = {h for h in (1, 3, 5, 10, 15, 20, 30) if h <= root["remaining_steps"]}
            self.assertTrue(expected and root["legal_actions"])
            for action in root["legal_actions"]:
                for backend in ("wam", "berkeley"):
                    for policy in ("uniform", "stochastic", "greedy"):
                        key = (root["source"], root["root_id"], backend, policy, action)
                        self.assertEqual(set(curves[key]), expected)
        self.assertEqual(sources, {"ppo", "random"})

    def test_offline_artifacts(self):
        index = json.loads((self.run / "artifacts.json").read_text())
        for name in ("risk_horizon", "risk_calibration", "backend_error_horizon", "food_latency"):
            for field in ("table", "preview", "vector"):
                self.assertGreater((self.run / index[name][field]).stat().st_size, 0)
        self.assertTrue(index["behaviors"])
        self.assertTrue(index["clips"])
        for clip in index["clips"]:
            self.assertIn("seed", clip)
            self.assertGreater((self.run / clip["path"]).stat().st_size, 0)
