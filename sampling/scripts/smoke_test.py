import torch

from pacman_wam.envs.berkeley import BerkeleyEnv
from pacman_wam.envs.pacman import PacmanEnv


device = "cuda" if torch.cuda.is_available() else "cpu"

env = BerkeleyEnv()
wam = PacmanEnv(num_envs=128, device=device)

obs, info = env.reset(seed=42)
wam.set_state(obs)

print(f"Device: {device}")
print("Initial state:")

for key, value in obs.items():
    print(key, value.shape, value.dtype)


for _ in range(20):
    actions = wam.sample_actions()
    obs_wam, rewards, terminated, truncated, info = wam.step(actions)

    assert rewards.shape == (128,)
    assert torch.isfinite(rewards).all()


obs, rewards, terminated, truncated, info = env.step(
    env.sample_actions()
)

print("Berkeley: OK")
print("WAM: OK")

env.close()
wam.close()