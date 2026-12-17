import unittest

import numpy as np
import torch

from pacman_wam.envs.berkeley import BerkeleyEnv
from pacman_wam.nomad import DiffusionController, MOVES, Maze, NoMaDPacman, rasterize


class NoMaDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.env = BerkeleyEnv(max_episode_steps=10)
        cls.state, cls.info = cls.env.reset(seed=123)
        cls.maze = Maze(cls.state["map"][0, 0])

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def setUp(self):
        torch.manual_seed(7)
        self.model = NoMaDPacman().eval()
        image = rasterize(self.state)
        self.images = image[:, None].repeat(1, 2, 1, 1, 1)
        self.goal, _, _ = self.maze.goal(self.state)

    def test_raster_and_paths(self):
        image = rasterize(self.state)
        self.assertEqual(image.shape[1], 8)
        self.assertEqual(float(image[:, 3].sum()), 1)
        self.assertEqual(float(image[:, 4:6].sum()), 4)
        np.testing.assert_array_equal(self.maze.dist, self.maze.dist.T)
        self.assertEqual(int(np.diag(self.maze.dist).sum()), 0)
        p = self.maze.cell(self.state["positions"][0, 0])
        np.testing.assert_array_equal(self.maze.legal[p], self.info["action_mask"][0].numpy())

    def test_mask_removes_goal_information(self):
        with torch.no_grad():
            hidden = torch.tensor([True])
            a = self.model.condition(self.images, self.goal, hidden)
            b = self.model.condition(self.images, torch.randn_like(self.goal), hidden)
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_loss_and_backward(self):
        self.model.train()
        actions = torch.tensor(MOVES[[1, 1, 3, 3, 2, 2, 4, 4]])[None]
        loss = self.model.loss(self.images, self.goal, actions, torch.ones(1, 8), torch.tensor([5.]))
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(self.model.output.weight.grad)
        self.assertTrue(torch.isfinite(self.model.output.weight.grad).all())

    def test_ddpm_final_posterior(self):
        self.assertEqual(float(self.model.posterior_variance[0]), 0)
        torch.testing.assert_close(self.model.posterior_x0[0], torch.tensor(1.))
        torch.testing.assert_close(self.model.posterior_xt[0], torch.tensor(0.))
        self.assertTrue(torch.all(self.model.abar[1:] < self.model.abar[:-1]))

    def test_sample_reproducibility_and_bounds(self):
        a = self.model.sample(self.images, self.goal, samples=2, generator=torch.Generator().manual_seed(10))
        b = self.model.sample(self.images, self.goal, samples=2, generator=torch.Generator().manual_seed(10))
        self.assertEqual(a.shape, (1, 2, 8, 2))
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertTrue((a.abs() <= 1.00001).all())

    def test_controller_legal_under_stop_only(self):
        controller = DiffusionController(self.model, self.maze, samples=2)
        legal = torch.tensor([[True, False, False, False, False]])
        self.assertEqual(controller.act(self.state, legal), 0)

    def test_round_trip_weights(self):
        other = NoMaDPacman(**self.model.config).eval()
        other.load_state_dict(self.model.state_dict(), strict=True)
        with torch.no_grad():
            a = self.model.condition(self.images, self.goal, torch.tensor([False]))
            b = other.condition(self.images, self.goal, torch.tensor([False]))
        torch.testing.assert_close(a, b, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
