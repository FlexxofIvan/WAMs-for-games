import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.extend(str(ROOT / p) for p in ("src", "sampling/src", "hybrid_planning/src"))
import torch
from pacman_ablation.environment import RecordedBerkeley
from pacman_ablation.backends import BerkeleyBatch
from pacman_ablation.agents import make_agent, plan
from pacman_sampling.rollout import Config


class Backends(unittest.TestCase):
    def test_exact_snapshot_and_timeout(self):
        env = RecordedBerkeley(2)
        try:
            state, info = env.reset(seed=12)
            snapshot = env.snapshot()
            action = int(info["action_mask"].float().argmax())
            first = env.step(action)
            env.restore(snapshot)
            second = env.step(action)
            for key in state:
                self.assertTrue(torch.equal(first[0][key], second[0][key]))
            self.assertEqual(first[4]["event_trace"], second[4]["event_trace"])
            env.step(int(second[4]["action_mask"].float().argmax()))
            self.assertTrue(env._terminated or env._truncated)
        finally:
            env.close()

    def test_shared_planners_and_rng(self):
        torch.set_num_threads(1)
        env = RecordedBerkeley()
        try:
            state, info = env.reset(seed=1)
            original = {k: v.clone() for k, v in state.items()}
            for method in ("mc", "shooting", "cem"):
                agent = make_agent(method, Config(horizon=2, budget=10), "berkeley")
                before = torch.get_rng_state().clone()
                try:
                    action = plan(agent, state, info["action_mask"], 1)
                    self.assertTrue(info["action_mask"][0, action])
                    self.assertTrue(torch.equal(before, torch.get_rng_state()))
                    self.assertLessEqual(agent.active_transitions, agent.allocated_transitions)
                    for key in state:
                        self.assertTrue(torch.equal(state[key], original[key]))
                finally:
                    agent.wam.close()
        finally:
            env.close()

    def test_rollout_terminal_bootstrap_and_reward_order(self):
        from pacman_sampling.rollout import rollout
        class LosingBackend:
            num_envs = 2
            device = "cpu"
            def set_state(self, state):
                self.turn = 0
                return state, {}
            def step(self, actions):
                self.turn += 1
                done = torch.tensor([self.turn >= 2, self.turn >= 5])
                reward = torch.tensor([-1., -1.])
                if self.turn == 2:
                    reward[0] -= 500
                if self.turn == 5:
                    reward[1] -= 500
                state = {"map": torch.ones(2, 3, 1, 1)}
                return state, reward, done, torch.zeros(2, dtype=torch.bool), {"action_mask": torch.ones(2, 1, dtype=torch.bool)}
        state = {"map": torch.ones(1, 3, 1, 1)}
        for gamma in (1., .99):
            result = rollout(LosingBackend(), state, torch.ones(1, 1, dtype=torch.bool),
                             Config(horizon=5, budget=2, gamma=gamma),
                             terminal_value=lambda state: (_ for _ in ()).throw(AssertionError("terminal bootstrap")))
            expected = torch.tensor([sum(-gamma**t for t in range(length))-500*gamma**(length-1)
                                     for length in (2, 5)])
            torch.testing.assert_close(result.returns, expected)
            if gamma == 1:
                self.assertGreater(float(result.returns[0]), float(result.returns[1]))

    def test_capture_capsule_and_win(self):
        env = RecordedBerkeley()
        try:
            state, _ = env.reset(seed=4)
            # Eating a capsule and capturing a collocated ghost happen in one turn.
            y, x = state["map"][0, 2].nonzero()[0].tolist()
            state["positions"][0, 0] = torch.tensor([x, y])
            state["positions"][0, 1] = torch.tensor([x, y])
            env.set_state(state)
            _, _, done, _, info = env.step(0)
            kinds = [event["kind"] for event in info["event_trace"]]
            self.assertIn("capsule", kinds)
            self.assertIn("capture", kinds)
            self.assertEqual(int(info["events"]["ghosts_eaten"][0]), kinds.count("capture"))
            self.assertFalse(bool(done[0]))
            # Put the last pellet at Pac-Man and check true win semantics.
            state, _ = env.reset(seed=4)
            x, y = state["positions"][0, 0].long().tolist()
            state["map"][0, 1] = 0
            state["map"][0, 1, y, x] = 1
            env.set_state(state)
            _, reward, done, timeout, _ = env.step(0)
            self.assertTrue(bool(done[0]))
            self.assertFalse(bool(timeout[0]))
            self.assertTrue(env._game.isWin())
            self.assertEqual(float(reward[0]), 509.)
        finally:
            env.close()
