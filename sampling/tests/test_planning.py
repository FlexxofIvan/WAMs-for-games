import unittest

import pytest
import torch
from pacman_wam.envs.berkeley import BerkeleyEnv
from pacman_wam.envs.pacman import PacmanEnv

from pacman_sampling.evaluation import run_episode
from pacman_sampling.planners import PLANNERS, best_sequence, initial_actions, update_proposal
from pacman_sampling.rollout import Config, rollout, uniform_policy, zero_value


class Interfaces(unittest.TestCase):
    def test_wam_accepts_berkeley_root(self):
        env = BerkeleyEnv()
        self.addCleanup(env.close)
        state, info = env.reset(seed=42)
        wam = PacmanEnv(num_envs=2, device="cpu")
        self.addCleanup(wam.close)
        batch, model_info = wam.set_state(state)
        for key, value in state.items():
            torch.testing.assert_close(batch[key], value.expand_as(batch[key]))
        torch.testing.assert_close(model_info["action_mask"], info["action_mask"].expand(2, -1))


class TinyWAM:
    """Row 0 terminates at step 1. Row 1 truncates at step 2."""
    num_envs = 2
    device = torch.device("cpu")

    def set_state(self, state):
        self.t = 0
        self.mask = torch.tensor([[True, False], [True, False]])
        return state, {"action_mask": self.mask}

    def step(self, actions):
        if not self.mask[torch.arange(2), actions].all():
            raise AssertionError("Illegal action")
        self.t += 1
        self.mask = torch.tensor([[True, False], [False, True]])
        state = {"positions": torch.tensor([[1], [self.t]])}
        reward = torch.tensor([2., 4.]) if self.t == 1 else torch.tensor([0., 6.])
        done = torch.tensor([True, False])
        truncated = torch.tensor([False, self.t == 2])
        return state, reward, done, truncated, {"action_mask": self.mask}


class Rollouts(unittest.TestCase):
    def test_defaults(self):
        state = {"positions": torch.zeros(2, 1)}
        mask = torch.tensor([[True, False], [True, True]])
        torch.testing.assert_close(uniform_policy(state, mask), torch.tensor([[1., 0.], [.5, .5]]))
        torch.testing.assert_close(zero_value(state), torch.zeros(2))

    def test_discount_masks_and_bootstrap(self):
        wam = TinyWAM()
        for limit, expected, active in [(None, 4 + .5 * 6 + .25 * 8, 3), (1, 4 + .5 * 8, 2)]:
            state = {"positions": torch.zeros(1, 1)}
            result = rollout(
                wam, state, torch.tensor([[True, False]]),
                Config(horizon=3, budget=2, gamma=.5),
                rollout_policy=lambda states, mask: mask.float(),
                terminal_value=lambda states: torch.full((len(states["positions"]),), 8.),
                remaining_steps=limit,
            )
            torch.testing.assert_close(result.returns, torch.tensor([2., expected]))
            self.assertEqual(result.active_transitions, active)
            self.assertEqual(result.allocated_transitions, 2 * (active - 1))
            self.assertEqual(result.actions[0].tolist(), [0, -1, -1])
            self.assertEqual(result.actions[1].tolist(), [0, 1 if limit is None else -1, -1])


class Shooting(unittest.TestCase):
    def test_mean_beats_lucky_sample(self):
        self.assertEqual(best_sequence(torch.tensor([10., -8., 4., 4.]), repeats=2), 1)


class MonteCarlo(unittest.TestCase):
    def test_balanced_legal_starts(self):
        mask = torch.tensor([[True, False, True, True, False]])
        actions = initial_actions(mask, budget=11)
        counts = torch.bincount(actions, minlength=5)
        self.assertEqual(counts.sum().item(), 11)
        self.assertEqual(counts[~mask[0]].sum().item(), 0)
        self.assertEqual(sorted(counts[mask[0]].tolist()), [3, 4, 4])


class CEM(unittest.TestCase):
    def test_smoothed_elites_ignore_padding(self):
        proposal = torch.full((3, 2), .5)
        elites = torch.tensor([[0, 1, -1], [0, -1, -1]])
        updated = update_proposal(proposal, elites, smoothing=.6)
        torch.testing.assert_close(updated, torch.tensor([[.8, .2], [.2, .8], [.5, .5]]))
        torch.testing.assert_close(updated.sum(1), torch.ones(3))


class TestIntegration:
    @pytest.mark.parametrize("method", PLANNERS)
    def test_legal_and_read_only(self, method):
        env = BerkeleyEnv()
        try:
            state, info = env.reset(seed=42)
            before = env.get_state()
            mask = info["action_mask"].clone()
            agent = PLANNERS[method](Config(horizon=1))
            action = agent.plan(state, info["action_mask"])
            assert isinstance(action, int)
            assert action in mask[0].nonzero().flatten().tolist()
            torch.testing.assert_close(state, before)
            torch.testing.assert_close(env.get_state(), before)
            torch.testing.assert_close(env.get_action_mask(), mask)
            expected = 0 if method == "random" else 12
            assert agent.allocated_transitions == agent.active_transitions == expected
        finally:
            env.close()


class TestEvaluation:
    @pytest.mark.parametrize("method", PLANNERS)
    def test_short_cpu_episode(self, method):
        row = run_episode(method, Config(horizon=1), max_steps=2)
        assert row["method"] == method
        assert row["seed"] == 42
        assert row["length"] == 2
        assert not row["win"]
        assert {"score", "planning_ms", "wall_seconds",
                "active_per_decision", "allocated_per_decision"} <= row.keys()
        assert row["allocated_per_decision"] == (0 if method == "random" else 12)
