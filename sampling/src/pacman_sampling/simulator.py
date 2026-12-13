"""Local WAM adapter exposing ghost-capture events for custom rewards."""

import torch
from pacman_wam.envs.pacman import PacmanEnv
from pacman_wam.world_models.pacman.dynamics import PacmanDynamics


class EventDynamics(PacmanDynamics):
    def resolve_collision(self, observation, ghost_index, active, won, reward=None):
        positions = observation["positions"]
        distance = (positions[:, 0] - positions[:, ghost_index + 1]).abs().sum(dim=-1)
        scared = observation["scared_timers"][:, ghost_index] > 0
        captured = active & scared & (distance <= self.collision_tolerance)
        self.ghosts_eaten += captured.long()
        return super().resolve_collision(observation, ghost_index, active, won, reward)


class RolloutEnv(PacmanEnv):
    """Use eager WAM transitions, optionally counting captures before respawning."""

    def __init__(self, num_envs, device="cpu", *, track_events=False):
        super().__init__(num_envs=num_envs, device=device, backend="eager")
        self.track_events = track_events
        if track_events:
            original = self.world_model.dynamics
            self.world_model.dynamics = EventDynamics(
                original.ghost_spawn_positions,
                scared_time=original.scared_time,
                collision_tolerance=original.collision_tolerance,
            ).to(self.device)

    def step(self, actions):
        if self.track_events:
            dynamics = self.world_model.dynamics
            dynamics.ghosts_eaten = torch.zeros(
                self.num_envs, dtype=torch.long, device=self.device
            )
        state, reward, terminated, truncated, info = super().step(actions)
        if self.track_events:
            info["events"] = {"ghosts_eaten": dynamics.ghosts_eaten}
        return state, reward, terminated, truncated, info
