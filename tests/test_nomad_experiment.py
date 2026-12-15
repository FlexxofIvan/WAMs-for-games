import importlib.util
import unittest
from pathlib import Path

import numpy as np
import torch

from pacman_wam.envs.berkeley import BerkeleyEnv
from pacman_wam.nomad import Maze


SPEC = importlib.util.spec_from_file_location(
    "nomad_experiment", Path(__file__).resolve().parents[1] / "scripts/nomad_experiment.py"
)
experiment = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(experiment)


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_wam_planning_leaves_real_state_unchanged(self):
        env = BerkeleyEnv(max_episode_steps=5)
        state, info = env.reset(seed=20000)
        maze = Maze(state["map"][0, 0])
        planner = experiment.WAMPlanner(maze, seed=2, particles=10, horizon=2)
        snapshot = {k: v.clone() for k, v in state.items()}
        action = planner.act(state, info["action_mask"])
        self.assertTrue(info["action_mask"][0, action])
        for k, value in env.get_state().items():
            torch.testing.assert_close(value, snapshot[k], rtol=0, atol=0)
        planner.close()
        env.close()

    def test_bootstrap_uses_paired_episode_seeds(self):
        rows = []
        for controller, scores in [("nomad", [20, 30]), ("wam", [10, 20])]:
            for seed, score in enumerate(scores):
                rows.append(dict(controller=controller, seed=seed, **{"return": score},
                                 action_ms=[1, 2], win=False, death=True, truncated=False,
                                 length=2, food_fraction=0.1))
        result = experiment.summarize(rows)
        paired = result["paired_nomad_minus_wam"]
        self.assertEqual(paired["mean"], 10)
        self.assertEqual(paired["bootstrap_95_ci"], [10, 10])
        self.assertEqual(paired["better"], 2)
        self.assertEqual(result["nomad"]["mean_return"], 25)

    def test_planning_does_not_consume_berkeley_randomness(self):
        env_a, env_b = BerkeleyEnv(), BerkeleyEnv()
        state, info = env_a.reset(seed=500)
        env_b.reset(seed=500)
        maze = Maze(state["map"][0, 0])
        planner = experiment.WAMPlanner(maze, seed=2, particles=10, horizon=2)
        planner.act(state, info["action_mask"])
        action = int(info["action_mask"][0].nonzero()[0])
        after_a = env_a.step(torch.tensor([action]))[0]
        after_b = env_b.step(torch.tensor([action]))[0]
        for key in after_a:
            torch.testing.assert_close(after_a[key], after_b[key], rtol=0, atol=0)
        planner.close()
        env_a.close()
        env_b.close()


if __name__ == "__main__":
    unittest.main()
