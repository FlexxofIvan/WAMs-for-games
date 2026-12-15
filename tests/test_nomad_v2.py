import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from pacman_wam.envs.berkeley import BerkeleyEnv
from pacman_wam.nomad import Maze
from pacman_wam.nomad_v2 import DiffusionControllerV2, FEATURE_NAMES, FeatureEncoder, NoMaDPacmanV2


class V2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.env = BerkeleyEnv(max_episode_steps=5)
        cls.state, cls.info = cls.env.reset(seed=1)
        cls.maze = Maze(cls.state["map"][0, 0])

    def setUp(self):
        torch.manual_seed(9)
        self.encoder = FeatureEncoder(self.maze)
        self.features = self.encoder.observe(self.state)[None]
        self.model = NoMaDPacmanV2().eval()

    def test_features_and_legal(self):
        self.assertEqual(self.features.shape, (1, 2, 5, len(FEATURE_NAMES)))
        torch.testing.assert_close(self.features[0, -1, :, 0].bool(), self.info["action_mask"][0])
        self.assertTrue(torch.isfinite(self.features).all())
        p = self.maze.cell(self.state["positions"][0, 0])
        self.assertEqual(self.encoder.visits[p], 1)
        self.encoder.observe(self.state)
        self.assertEqual(self.encoder.visits[p], 2)

    def test_codes_have_equal_distance_including_stop(self):
        codes = F.one_hot(torch.arange(5), 5).float() * 2 - 1
        distances = torch.cdist(codes, codes).square()
        torch.testing.assert_close(distances[~torch.eye(5, dtype=torch.bool)], torch.full((20,), 8.))

    def test_goal_mask_removes_both_goal_features(self):
        changed = self.features.clone()
        changed[..., 12:14] = 1000
        with torch.no_grad():
            a = self.model.condition(self.features, torch.tensor([True]))
            b = self.model.condition(changed, torch.tensor([True]))
        for x, y in zip(a, b):
            torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_loss_and_backward(self):
        actions = torch.tensor([[1, 2, 3, 4, 1, 2, 3, 4]])
        valid = torch.ones(1, 8, dtype=torch.bool)
        loss = self.model.loss(self.features, actions, valid, torch.Generator().manual_seed(2))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(self.model.denoiser[-1].weight.grad).all())

    def test_determinism_and_legal_sample(self):
        args = (self.features,)
        a = self.model.sample(*args, samples=2, generator=torch.Generator().manual_seed(3))
        b = self.model.sample(*args, samples=2, generator=torch.Generator().manual_seed(3))
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertEqual(a.shape, (1, 2, 8, 5))
        chosen = a[0, :, 0].argmax(-1)
        self.assertTrue(self.info["action_mask"][0, chosen].all())

    def test_inference_never_calls_teacher(self):
        controller = DiffusionControllerV2(self.model, self.maze, samples=2)
        with patch.object(Maze, "teacher", side_effect=AssertionError("teacher called")):
            action = controller.act(self.state, self.info["action_mask"])
        self.assertTrue(self.info["action_mask"][0, action])

    def test_stop_only_mask_still_supported(self):
        controller = DiffusionControllerV2(self.model, self.maze, samples=2)
        self.assertEqual(controller.act(self.state, torch.tensor([[True, False, False, False, False]])), 0)


if __name__ == "__main__":
    unittest.main()
