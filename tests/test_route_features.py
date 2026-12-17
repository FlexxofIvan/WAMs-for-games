"""Risk-aware feature compatibility, gradients, and inference isolation."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from pacman_wam.envs.berkeley import BerkeleyEnv
from pacman_wam.nomad import Maze
from pacman_wam.nomad_v2 import DiffusionControllerV2, NoMaDPacmanV2
from pacman_wam.route_features import RoutedFeatureEncoder
from pacman_wam.routed_teacher import RoutedMaze


class RouteFeatureTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.env = BerkeleyEnv(max_episode_steps=10)
        self.state, self.info = self.env.reset(seed=17)
        self.maze = RoutedMaze(self.state["map"][0, 0])

    def tearDown(self):
        self.env.close()

    def test_shape_finite_history_and_no_teacher_dependency(self):
        encoder = RoutedFeatureEncoder(self.maze)
        with patch.object(RoutedMaze, "teacher", side_effect=AssertionError("teacher called")):
            first = encoder.observe(self.state)
            action = int(self.info["action_mask"][0].nonzero()[0])
            state, _, _, _, _ = self.env.step(torch.tensor([action]))
            second = encoder.observe(state)
        self.assertEqual(first.shape, (2, 5, 36))
        self.assertTrue(torch.isfinite(first).all())
        self.assertTrue(torch.isfinite(second).all())
        torch.testing.assert_close(second[0], first[1])

    def test_routed_policy_backward_and_inference(self):
        features = RoutedFeatureEncoder(self.maze).observe(self.state)[None]
        model = NoMaDPacmanV2(feature_dim=36)
        teacher = self.maze.teacher(self.state, np.zeros(len(self.maze.cells)))
        actions = torch.full((1, 8), teacher)
        valid = torch.zeros(1, 8, dtype=torch.bool)
        valid[:, 0] = True
        loss = model.loss(features, actions, valid)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(model.action_encoder[0].weight.grad).all())
        controller = DiffusionControllerV2(model, Maze(self.state["map"][0, 0]), samples=2)
        self.assertIsInstance(controller.encoder, RoutedFeatureEncoder)
        with patch.object(Maze, "teacher", side_effect=AssertionError("teacher called")), \
             patch.object(RoutedMaze, "teacher", side_effect=AssertionError("teacher called")):
            action = controller.act(self.state, self.info["action_mask"])
        self.assertTrue(self.info["action_mask"][0, action])

    def test_routed_teacher_legal_without_state_mutation(self):
        visits = np.zeros(len(self.maze.cells))
        for _ in range(10):
            before = {key: value.clone() for key, value in self.state.items()}
            action = self.maze.teacher(self.state, visits)
            self.assertTrue(self.info["action_mask"][0, action])
            for key in before:
                torch.testing.assert_close(before[key], self.state[key])
            self.state, _, done, truncated, self.info = self.env.step(torch.tensor([action]))
            visits[self.maze.cell(self.state["positions"][0, 0])] += 1
            if (done | truncated).item():
                break


if __name__ == "__main__":
    unittest.main()
