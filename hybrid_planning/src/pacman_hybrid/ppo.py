"""Batched PPO callbacks for the sampling planners."""

from hashlib import sha256
from pathlib import Path

import torch
from pacman_sampling.planners import Planner
from pacman_wam.envs.berkeley import BerkeleyEnv
from pacman_wam.ppo.models import ActorCritic, prediction_horizon
from pacman_wam.ppo.obs import NUM_ACTIONS, encode_obs


class PPO:
    """Restore the checkpoint's encoder and expose legal policy/native value callbacks."""

    def __init__(self, path: Path, device='cpu'):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        args = checkpoint['args']
        self.device = device
        self.gamma = args['gamma']
        self.scale = args['reward_scale']
        self.ghost_features = args.get('ghost_features', False)

        if self.scale <= 0 or args.get('no_action_mask', False):
            raise ValueError('Expected masked PPO with positive reward scale')

        self.provenance = dict(
            path=str(path), sha256=sha256(path.read_bytes()).hexdigest(),
            args=args, global_step=checkpoint['global_step'],
        )

        env = BerkeleyEnv()
        try:
            shape = encode_obs(env.get_state(), self.ghost_features).shape[1:]
        finally:
            env.close()

        self.model = ActorCritic(
            *shape, NUM_ACTIONS, upscale=args['upscale'],
            future_horizon=prediction_horizon(args),
        )
        self.model.load_state_dict(checkpoint['model'])
        self.model.to(device).eval()

    @torch.inference_mode()
    def policy(self, states, action_mask):
        obs = encode_obs(states, self.ghost_features).to(self.device)
        distribution, _ = self.model(obs, action_mask.to(self.device).bool())
        return distribution.probs

    @torch.inference_mode()
    def greedy(self, states, action_mask):
        actions = self.policy(states, action_mask).argmax(-1)
        return torch.nn.functional.one_hot(actions, NUM_ACTIONS).float()

    @torch.inference_mode()
    def value(self, states):
        obs = encode_obs(states, self.ghost_features).to(self.device)
        _, values = self.model(obs)

        # PPO training scaled native reward before estimating discounted returns.
        return values / self.scale


class DirectPPO(Planner):
    def plan(self, state, action_mask, *, remaining_steps=None):
        return self.rollout_policy(state, action_mask).argmax(-1).item()
