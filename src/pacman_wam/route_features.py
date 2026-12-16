"""Observable risk-weighted graph distances for the improved diffusion policy.

These are engineered static-path features, not simulator rollouts. They expose
safe food/capsule/edible-ghost routes to the learner without returning an action.
"""

import heapq
from collections import deque

import numpy as np
import torch

from pacman_wam.nomad_v2 import FeatureEncoder


class RoutedFeatureEncoder(FeatureEncoder):
    def __init__(self, maze):
        super().__init__(maze)
        self.route_history = deque(maxlen=2)

    def observe(self, state):
        base = super().observe(state)
        maze = self.maze
        p = maze.cell(state["positions"][0, 0])
        food, caps = maze.targets(state, 1), maze.targets(state, 2)
        ghosts = [(maze.cell(pos), float(t)) for pos, t in
                  zip(state["positions"][0, 1:], state["scared_timers"][0])]
        dangerous = [g for g, t in ghosts if t <= 3]
        danger = maze.dist[:, dangerous].min(1) if dangerous else np.full(len(maze.cells), 100)
        risk = (200 * (danger <= 1) + 40 * (danger == 2) +
                8 * (danger == 3) + 2 * (danger == 4)).astype(float)
        risk[caps] = 0
        entry = 1 + risk + 0.05 * np.minimum(self.visits, 20)
        edible = [g for g, t in ghosts if t > 1.5 * maze.dist[p, g] + 4 and g != p]
        extra = np.zeros((5, 4), dtype=np.float32)
        for column, targets in enumerate((food, caps, edible)):
            distances = np.full(len(maze.cells), np.inf)
            queue = [(0., int(t)) for t in targets]
            for t in targets:
                distances[t] = 0
            heapq.heapify(queue)
            while queue:
                cost, cell = heapq.heappop(queue)
                if cost != distances[cell]:
                    continue
                for q in maze.next[cell, 1:][maze.legal[cell, 1:]]:
                    candidate = cost + entry[cell]
                    if candidate < distances[q]:
                        distances[q] = candidate
                        heapq.heappush(queue, (candidate, int(q)))
            extra[:, column] = np.minimum(entry[maze.next[p]] + distances[maze.next[p]], 400) / 20
        extra[:, 3] = np.minimum(risk[maze.next[p]], 200) / 20
        self.route_history.append(torch.from_numpy(extra))
        while len(self.route_history) < 2:
            self.route_history.appendleft(self.route_history[0].clone())
        return torch.cat([base, torch.stack(list(self.route_history))], -1)
