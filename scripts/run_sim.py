from pacman_wam.envs import PacmanEnv


env = PacmanEnv(
    num_envs=1024,
    device="cuda",
    validate_actions=False,
)

env.warmup()

obs, info = env.reset(seed=42)

for _ in range(100):
    actions = env.sample_actions()

    obs, rewards, terminated, truncated, info = env.step(actions)

print(info["episode_return"].mean())
print(info["episode_length"].float().mean())

env.close()