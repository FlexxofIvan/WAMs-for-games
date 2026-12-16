"""Grouped Berkeley rollouts using private replica environments."""
import torch
from .environment import RecordedBerkeley as BerkeleyEnv


class BerkeleyBatch:
    def __init__(self, num_envs, device="cpu", *, seed=0, track_events=False, remaining_steps=1000):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.seed = seed
        self.calls = 0
        self.remaining_steps = remaining_steps
        self.envs = [BerkeleyEnv() for _ in range(num_envs)]

    def reset(self, seed=0):
        self.seed = seed

    def set_state(self, state):
        self.calls += 1
        for index, env in enumerate(self.envs):
            env.reset(seed=self.seed + self.calls * self.num_envs + index)
            env.set_state({key: value[index:index+1].cpu() if value.shape[0] == self.num_envs else value[:1].cpu() for key, value in state.items()})
            env.max_episode_steps = self.remaining_steps
        return self._state(), self._info()

    def _state(self):
        return {key: torch.cat([env.get_state()[key] for env in self.envs]).to(self.device)
                for key in self.envs[0].get_state()}

    def _info(self):
        return {"action_mask": torch.cat([env._info()["action_mask"] for env in self.envs]).to(self.device)}

    def step(self, actions):
        results = [env.step(int(action)) for env, action in zip(self.envs, actions.cpu())]
        return (self._state(), *[torch.cat([row[i] for row in results]).to(self.device)
                                 for i in (1, 2, 3)], dict(self._info(), events={"ghosts_eaten": torch.cat([row[4]["events"]["ghosts_eaten"] for row in results]).to(self.device)}))

    def close(self):
        for env in self.envs:
            env.close()
