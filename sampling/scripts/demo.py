import argparse
import time

import torch
from pacman_wam.envs.berkeley import BerkeleyEnv

from pacman_sampling.planners import CEM, MonteCarlo, RandomBaseline, RandomShooting
from pacman_sampling.rollout import Config, Reward, Value, zero_value
from pacman_sampling.position_value import PositionValue, PositionAndFoodValue, PositionAndNearestFoodValue
from pacman_sampling.rewards import REWARDS


METHODS = {"random": RandomBaseline, "shooting": RandomShooting, "mc": MonteCarlo, "cem": CEM}


def demo(
    method: str, config: Config, delay: float = 0.15, max_steps: int = 1000,
    reward_fn: Reward | None = None,
    terminal_value: Value = zero_value,
) -> None:
    """Render one episode, executing one planned action before replanning."""
    env = BerkeleyEnv(max_episode_steps=max_steps)
    agent = None
    try:
        agent = METHODS[method](config, reward_fn=reward_fn, terminal_value=terminal_value)
        state, info = env.reset(seed=config.seed)
        env.render()
        for step in range(max_steps):
            action = agent.plan(
                state, info["action_mask"], remaining_steps=max_steps - step
            )
            state, _, terminated, truncated, info = env.step(action)
            env.render()
            time.sleep(delay)
            if (terminated | truncated).item():
                break

        print(f"Score {info['episode_return'].item():.0f}, length {step + 1}")
        time.sleep(2)  # Leave the final frame visible before closing.
    finally:
        if isinstance(agent, (RandomShooting, MonteCarlo, CEM)):
            agent.wam.close()
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=METHODS, default="random")
    parser.add_argument("--reward", choices=REWARDS, default="native")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--budget", type=int, default=12, help="Total simulated trajectories per decision")
    parser.add_argument("--repeats", type=int, default=1, help="Realizations per candidate for shooting/CEM; ignored by mc")
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--elite-fraction", type=float, default=1 / 3)
    parser.add_argument("--smoothing", type=float, default=0.7)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--delay", type=float, default=0.15, help="Seconds between frames")
    parser.add_argument("--value", choices=["zero", "position"], default="zero")
    parser.add_argument("--position-penalty", type=float, default=10.0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = Config(
        seed=args.seed, horizon=args.horizon, budget=args.budget, repeats=args.repeats,
        iterations=args.iterations, elite_fraction=args.elite_fraction, smoothing=args.smoothing
    )
    value = PositionValue(args.position_penalty) if args.value == "position" else zero_value
    demo(args.method, config, args.delay, args.max_steps, REWARDS[args.reward], value)
