"""Stronger demonstration teacher; never used by learned-policy inference."""

import numpy as np

from pacman_wam.nomad import Maze


class StrongMaze(Maze):
    chase_weight = 10
    interception_margin = 1.5

    def teacher(self, state, visits):
        p = self.cell(state["positions"][0, 0])
        food = self.targets(state, 1)
        caps = self.targets(state, 2)
        ghosts = [(self.cell(pos), float(t)) for pos, t in
                  zip(state["positions"][0, 1:], state["scared_timers"][0])]
        danger_cells = [g for g, t in ghosts if t <= 3]
        danger_map = (self.dist[:, danger_cells].min(1) if danger_cells
                      else np.full(len(self.cells), 100))
        scores = np.full(5, -1e9)
        # Pursue edible ghosts only while there is enough time to intercept them.
        edible = [(g, t) for g, t in ghosts if t > self.interception_margin * self.dist[p, g] + 3]
        for a in np.flatnonzero(self.legal[p]):
            q = self.next[p, a]
            fd = min((self.dist[q, f] for f in food), default=0)
            value = -float(fd) - 0.18 * visits[q] - 1.5 * (a == 0)
            x, y = self.cells[q]
            value += 3 * float(state["map"][0, 1, y, x])
            danger = danger_map[q]
            if caps and danger < 9:
                value -= 2.5 * min(self.dist[q, c] for c in caps)
            if q in caps:
                value += 25 if danger < 7 else 1
            else:
                value -= 180 * (danger <= 1) + 60 * (danger == 2) + 18 * (danger == 3) + 5 * (danger == 4)
                # Do not enter a corridor whose far exit is controlled by a ghost.
                if danger < 8:
                    previous, current, depth = p, q, 0
                    while depth < 8:
                        onward = [int(k) for k in self.next[current, 1:][self.legal[current, 1:]] if k != previous]
                        if len(onward) != 1 or current in caps:
                            break
                        previous, current = current, onward[0]
                        depth += 1
                    if current not in caps and danger_map[current] <= depth + 2:
                        value -= 30
            if edible:
                distance = min(self.dist[q, g] for g, t in edible)
                value += 30 - self.chase_weight * distance
            scores[a] = value
        return int(scores.argmax())
