import time

from pacman_wam.envs.berkeley import BerkeleyEnv


env = BerkeleyEnv()

try:
    obs, info = env.reset(seed=42)
    env.render()

    for _ in range(500):
        obs, reward, terminated, truncated, info = env.step(
            env.sample_actions()
        )

        env.render()
        time.sleep(0.1)

        if (terminated | truncated).item():
            break

    print(info)

    input("Press Enter to close...")

finally:
    env.close()