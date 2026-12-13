import argparse
import time

from pacman_wam.envs.berkeley import BerkeleyEnv

from pacman_sampling.evaluation import run_episode
from pacman_sampling.planners import PLANNERS, RandomBaseline
from pacman_sampling.rollout import Config


def random_demo(seed: int, delay: float = 0.15) -> None:
    """Render one Berkeley episode controlled by the random baseline."""
    env = BerkeleyEnv()
    agent = RandomBaseline(Config(seed=seed))
    try:
        state, info = env.reset(seed=seed)
        env.render()
        for step in range(env.max_episode_steps):
            action = agent.plan(state, info["action_mask"])
            state, _, terminated, truncated, info = env.step(action)
            env.render()
            time.sleep(delay)
            if (terminated | truncated).item():
                break

        print(f"Score {info['episode_return'].item():.0f}, length {step + 1}")
        time.sleep(2)  # Leave the final frame visible before closing.
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=PLANNERS, default="random")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--delay", type=float, default=0.15, help="Seconds between random-demo frames")
    args = parser.parse_args()
    if args.method == "random":
        random_demo(args.seed, args.delay)
    else:
        run_episode(args.method, Config(seed=args.seed), render=True)
