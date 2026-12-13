import argparse
import time

from pacman_wam.envs.berkeley import BerkeleyEnv

from pacman_sampling.evaluation import run_episode
from pacman_sampling.planners import PLANNERS
from pacman_sampling.rollout import Config


def random_demo(seed: int) -> None:
    """Keep the original renderer smoke test available during development."""
    env = BerkeleyEnv()
    try:
        env.reset(seed=seed)
        for _ in range(1000):
            env.render()
            _, _, terminated, truncated, _ = env.step(env.sample_actions())
            time.sleep(0.15)
            if (terminated | truncated).item():
                break
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=PLANNERS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.method is None:
        random_demo(args.seed)
    else:
        run_episode(args.method, Config(seed=args.seed), render=True)
