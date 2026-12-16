"""Risk-weighted shortest-path demonstration teacher, not an inference override."""

import heapq

import numpy as np

from pacman_wam.nomad import Maze


class RoutedMaze(Maze):
    def teacher(self, state, visits):
        p = self.cell(state["positions"][0, 0])
        food = self.targets(state, 1)
        caps = self.targets(state, 2)
        ghosts = [(self.cell(pos), float(t)) for pos, t in
                  zip(state["positions"][0, 1:], state["scared_timers"][0])]
        dangerous = [g for g, t in ghosts if t <= 3]
        danger = self.dist[:, dangerous].min(1) if dangerous else np.full(len(self.cells), 100)
        risk = 200 * (danger <= 1) + 40 * (danger == 2) + 8 * (danger == 3) + 2 * (danger == 4)
        risk = risk.astype(float)
        risk[caps] = 0
        costs = np.full(len(self.cells), np.inf)
        first = np.zeros(len(self.cells), dtype=int)
        costs[p] = 0
        queue = [(0., p)]
        while queue:
            cost, cell = heapq.heappop(queue)
            if cost != costs[cell]:
                continue
            for action in np.flatnonzero(self.legal[cell, 1:]) + 1:
                q = self.next[cell, action]
                candidate = cost + 1 + risk[q] + 0.05 * min(visits[q], 20)
                if candidate < costs[q]:
                    costs[q] = candidate
                    first[q] = action if cell == p else first[cell]
                    heapq.heappush(queue, (candidate, int(q)))
        targets = [(f, 10.) for f in food]
        targets += [(c, 55. if danger[p] < 9 else 3.) for c in caps]
        targets += [(g, 200.) for g, t in ghosts if t > 1.5 * self.dist[p, g] + 4 and g != p]
        if targets:
            target, _ = max(targets, key=lambda item: item[1] / (costs[item[0]] + 1))
            if target != p:
                return int(first[target])
        return int(max(np.flatnonzero(self.legal[p]), key=lambda a:
                       danger[self.next[p, a]] - 0.1 * visits[self.next[p, a]] - (a == 0)))
