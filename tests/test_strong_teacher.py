"""Regression checks for the demonstration-only stronger teacher."""

import unittest

import numpy as np
import torch

from pacman_wam.envs.berkeley import BerkeleyEnv
from pacman_wam.nomad import Maze
from pacman_wam.strong_teacher import StrongMaze


class StrongTeacherTests(unittest.TestCase):
    def test_legal_deterministic_and_observation_unchanged(self):
        env = BerkeleyEnv(max_episode_steps=30)
        try:
            state, info = env.reset(seed=70001)
            maze = StrongMaze(state["map"][0, 0])
            visits = np.zeros(len(maze.cells))
            for _ in range(30):
                visits[maze.cell(state["positions"][0, 0])] += 1
                before = {key: value.clone() for key, value in state.items()}
                action = maze.teacher(state, visits)
                self.assertEqual(action, maze.teacher(state, visits))
                self.assertTrue(info["action_mask"][0, action])
                for key in state:
                    torch.testing.assert_close(state[key], before[key])
                state, _, done, truncated, info = env.step(torch.tensor([action]))
                if (done | truncated).item():
                    break
        finally:
            env.close()

    def test_features_use_the_same_static_maze(self):
        env = BerkeleyEnv(max_episode_steps=1)
        try:
            state, _ = env.reset(seed=1)
            original = Maze(state["map"][0, 0])
            strong = StrongMaze(state["map"][0, 0])
            np.testing.assert_array_equal(original.dist, strong.dist)
            np.testing.assert_array_equal(original.legal, strong.legal)
            self.assertEqual(original.goal(state)[2], strong.goal(state)[2])
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
