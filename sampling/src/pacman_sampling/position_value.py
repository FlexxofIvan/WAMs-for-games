"""Static movement options on a four-neighbor maze."""
import numpy as np


def trajectory_counts(walls: np.ndarray, length: int = 3) -> np.ndarray:
    """Count legal length-step walks per cell of a [row, column] wall mask.

    Walks may reverse and revisit cells. STOP is excluded. Counts distinguish
    move sequences, even when their final positions coincide. No wraparound.
    """
    free = ~walls
    counts = free.astype(np.int64)
    for _ in range(length):
        neighbors = np.pad(counts, 1)
        counts = free * (
            neighbors[:-2, 1:-1] + neighbors[2:, 1:-1]
            + neighbors[1:-1, :-2] + neighbors[1:-1, 2:]
        )
    return counts


class PositionValue:
    """Penalize restricted endpoints using a cached map of three-step walks.

    V = -penalty * max(0, (8 - count) / 8)**2. Eight is the count in
    an ordinary corridor. The callable assumes one static layout per instance.
    """

    def __init__(self, penalty: float = 10.0):
        self.penalty = penalty
        self.values = None

    def __call__(self, states):
        import torch

        if self.values is None:
            walls = states["map"][0, 0].bool().cpu().numpy()
            counts = trajectory_counts(walls)
            costs = np.maximum(0, (8 - counts) / 8) ** 2 - np.maximum(0, (counts) / 28)*0.5 
            self.values = torch.as_tensor(
                -self.penalty * costs, dtype=torch.float32,
                device=states["positions"].device,
            )
        # WAM positions are (x, y), while map indices are [y, x].
        x, y = states["positions"][:, 0].long().T
        return self.values[y, x]


class PositionAndFoodValue(PositionValue):
    """Combine positional goodness with progress toward remaining food."""

    def __init__(self, penalty: float = 10.0, food_weight: float = 0.0001):
        super().__init__(penalty)
        self.food_weight = food_weight

    def __call__(self, states):
        import torch

        position_value = super().__call__(states)
        positions = states["positions"][:, 0].long()  # [batch, (x, y)]
        food_maps = states["map"][:, 1].bool()        # [batch, height, width]

        food_values = torch.zeros_like(position_value)

        for i, (position, food_map) in enumerate(zip(positions, food_maps)):
            food_yx = food_map.nonzero(as_tuple=False)  # [number of gems, (y, x)]
            if len(food_yx) == 0:
                continue

            median_yx = food_yx.float().median(dim=0).values
            target_index = (
                food_yx.float() - median_yx
            ).abs().sum(dim=1).argmin()
            target_xy = food_yx[target_index].flip(0).to(position.device)

            distance = (position - target_xy).abs().sum()
            food_values[i] = -self.food_weight * distance ** 0.5

        return position_value + food_values

class PositionAndNearestFoodValue(PositionValue):
    """Combine positional goodness with proximity to the nearest remaining gem."""

    def __init__(self, penalty: float = 10.0, food_weight: float = 1):
        super().__init__(penalty)
        self.food_weight = food_weight

    def __call__(self, states):
        import torch

        position_value = super().__call__(states)
        positions = states["positions"][:, 0].long()  # [batch, (x, y)]
        food_maps = states["map"][:, 1].bool()       # [batch, height, width]
        food_value = torch.zeros_like(position_value)

        for i, (position, food_map) in enumerate(zip(positions, food_maps)):
            food_yx = food_map.nonzero(as_tuple=False)  # [number of gems, (y, x)]
            if len(food_yx) == 0:
                continue

            food_xy = food_yx.flip(1)
            distances = (food_xy - position).abs().sum(dim=1)
            food_value[i] = -self.food_weight * distances.min()**0.5

        return position_value + food_value