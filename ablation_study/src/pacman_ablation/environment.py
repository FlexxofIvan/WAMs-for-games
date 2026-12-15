"""Berkeley execution with exact snapshots and events from every agent transition."""
from copy import deepcopy
import torch
from pacman_wam.envs.berkeley import BerkeleyEnv
from pacman_wam.data.pacman.action import PacmanAction


class RecordedBerkeley(BerkeleyEnv):
    def snapshot(self):
        return dict(game=self._game.deepCopy(), rng=self._rng.getstate(),
                    length=self._length, terminated=self._terminated, truncated=self._truncated)

    def restore(self, snapshot):
        self._game = snapshot["game"].deepCopy()
        self._rng.setstate(snapshot["rng"])
        self._length = snapshot["length"]
        self._terminated = snapshot["terminated"]
        self._truncated = snapshot["truncated"]
        return self.get_state(), self._info()

    def step(self, actions):
        from pacman import GameState

        action = PacmanAction(int(torch.as_tensor(actions).item())).to_berkeley()
        events = []
        previous = self._game.getScore()
        if not (self._terminated or self._truncated):
            if action not in self._game.getLegalActions(0):
                raise ValueError("illegal action")
            try:
                for agent in range(5):
                    if agent and (self._game.isWin() or self._game.isLose()):
                        break
                    if agent:
                        distribution = self._ghosts[agent-1].getDistribution(self._game)
                        action = self._rng.choices(list(distribution), weights=list(distribution.values()))[0]
                    before = self._game
                    after = before.generateSuccessor(agent, action)
                    for index in range(1, 5):
                        if after.data._eaten[index] and (agent == 0 or not before.data._eaten[index]):
                            events.append(dict(kind="capture", ghost=index, agent=agent))
                    if len(after.getCapsules()) < len(before.getCapsules()):
                        events.append(dict(kind="capsule", agent=agent))
                    if after.getNumFood() < before.getNumFood():
                        events.append(dict(kind="food", agent=agent))
                    self._game = after
            finally:
                GameState.explored.clear()
            self._length += 1
            self._terminated = self._game.isWin() or self._game.isLose()
            self._truncated = not self._terminated and self._length >= self.max_episode_steps
        info = self._info()
        info["event_trace"] = events
        info["events"] = {"ghosts_eaten": torch.tensor([sum(e["kind"] == "capture" for e in events)])}
        return (self.get_state(), torch.tensor([self._game.getScore()-previous], dtype=torch.float32),
                torch.tensor([self._terminated]), torch.tensor([self._truncated]), info)
