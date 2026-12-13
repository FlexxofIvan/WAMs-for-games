import time

from pacman_wam.envs.pacman import PacmanEnv
from pacman_wam.envs.berkeley import BerkeleyEnv

env = BerkeleyEnv()

#env = PacmanEnv(num_envs=1, device="cpu")
env.reset(seed=42)

try:
    for _ in range(1000):
        env.render()

        actions = env.sample_actions()
        obs, rewards, terminated, truncated, info = env.step(actions)

        time.sleep(0.15)

        if (terminated | truncated).item():
            break

finally:
    env.close()