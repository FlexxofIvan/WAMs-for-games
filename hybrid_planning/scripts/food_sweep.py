"""Provisional food-based comparison on ten Berkeley development seeds."""

from pacman_hybrid import RESULTS
from pacman_hybrid.studies import run_study


# id, method, policy, value, reward, horizon, budget, repeats
SETTINGS = [
    ('ppo', 'direct', 'greedy', 'zero', 'native', 5, 32, 1),
    ('mc-native-32', 'mc', 'uniform', 'zero', 'native', 5, 32, 1),
    ('mc-native-192', 'mc', 'uniform', 'zero', 'native', 5, 192, 1),
    ('mc-exploration-192', 'mc', 'uniform', 'zero', 'exploration', 5, 192, 1),
    ('cem-exploration-192', 'cem', 'uniform', 'zero', 'exploration', 5, 192, 1),
    ('hybrid-mc-32', 'mc', 'stochastic', 'critic', 'native', 5, 32, 1),
    ('hybrid-mc-64', 'mc', 'stochastic', 'critic', 'native', 5, 64, 1),
    ('hybrid-mc-h10', 'mc', 'stochastic', 'critic', 'native', 10, 32, 1),
    ('hybrid-mc-exploration', 'mc', 'stochastic', 'zero', 'exploration', 5, 32, 1),
    ('hybrid-shooting', 'shooting', 'stochastic', 'critic', 'native', 5, 32, 2),
]



def main():
    run_study(SETTINGS, RESULTS / "food-sweep")


if __name__ == "__main__":
    main()
