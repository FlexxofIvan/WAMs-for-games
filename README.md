# Pac-Man WAM

A lightweight World Action Model for planning in dynamic game
environments, based on Berkeley Pac-Man.

The model combines learned ghost policies with analytical game
dynamics and supports batched rollouts on CPU and GPU.

## Features

- Pretrained world model with 2,164 parameters.
- Fully batched PyTorch simulation.
- CPU and CUDA support.
- Inductor and CUDA Graphs acceleration.
- Gymnasium-like tensor interface.
- Original Berkeley simulator for planning evaluation.
- State transfer between the original simulator and the world model.

## Installation

Python 3.12 or newer is required.

```bash
uv add "pacman-wam @ git+https://github.com/FlexxofIvan/WAMs-for-games.git"
```

The pretrained weights and Berkeley simulator are included
in the package.

No training dependencies or datasets are required for inference.

## Usage

### World model

```python
from pacman_wam.envs.pacman import PacmanEnv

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

env.close()
```

For CPU inference:

```python
env = PacmanEnv(num_envs=16, device="cpu")
```

### Original simulator

```python
from pacman_wam.envs.berkeley import BerkeleyEnv

env = BerkeleyEnv()

obs, info = env.reset(seed=42)

obs, rewards, terminated, truncated, info = env.step(
    env.sample_actions()
)

env.close()
```

### Planning

The world model can initialize multiple parallel environments
from a single state of the original simulator.

```python
from pacman_wam.envs.berkeley import BerkeleyEnv
from pacman_wam.envs.pacman import PacmanEnv

env = BerkeleyEnv()

wam = PacmanEnv(
    num_envs=4096,
    device="cuda",
    validate_actions=False,
)

wam.warmup()

obs, info = env.reset(seed=42)

wam.set_state(obs)

for _ in range(20):
    actions = wam.sample_actions()

    obs, rewards, terminated, truncated, info = wam.step(actions)

returns = info["episode_return"]

env.close()
wam.close()
```

The original environment remains unchanged during world model
rollouts.

### Environment API

| Method | Description |
|---|---|
| `reset(seed=None)` | Reset all environments |
| `step(actions)` | Advance the environments |
| `reset_done()` | Reset completed environments |
| `sample_actions()` | Sample legal actions |
| `get_action_mask()` | Get legal action masks |
| `get_state()` | Get an independent state snapshot |
| `set_state(state)` | Initialize from an existing state |
| `render(env_index=0)` | Render a single environment |
| `close()` | Close the environment |

`PacmanEnv` additionally provides `warmup()` for compilation.

Completed environments remain frozen until explicitly reset.

### Observation space

All observations are PyTorch tensors with a leading batch dimension.

| Field | Shape |
|---|---|
| `map` | `(B, 3, H, W)` |
| `positions` | `(B, 5, 2)` |
| `directions` | `(B, 5)` |
| `scared_timers` | `(B, 4)` |

Map channels represent walls, food and capsules.

Object index 0 corresponds to Pac-Man. Indices 1–4 correspond
to the ghosts.

Coordinates are represented as `(x, y)`.

### Actions

| Index | Action |
|---|---|
| 0 | Stop |
| 1 | North |
| 2 | South |
| 3 | East |
| 4 | West |

Actions have shape `(B,)` and integer dtype.

The legal action mask has shape `(B, 5)`.

### Inference backends

| Backend | Device |
|---|---|
| `eager` | CPU / CUDA |
| `compiled` | CPU / CUDA |
| `cuda_graphs` | CUDA |

The default backend is `eager` on CPU and `cuda_graphs` on CUDA.

```python
env = PacmanEnv(
    num_envs=1024,
    device="cuda",
    backend="cuda_graphs",
)
```

### Visualization

```python
import time

from pacman_wam.envs.pacman import PacmanEnv

env = PacmanEnv(device="cpu")

try:
    env.reset(seed=42)
    env.render()

    for _ in range(500):
        obs, rewards, terminated, truncated, info = env.step(
            env.sample_actions()
        )

        env.render()
        time.sleep(0.1)

        if (terminated | truncated).item():
            break
finally:
    env.close()
```

Rendering uses the original Berkeley graphics and requires Tkinter.

## Performance

Measured on an NVIDIA GeForce RTX 5060 Ti with 1,024 parallel
environments and a rollout horizon of 100 steps.

| Backend | Step latency | Throughput | Speedup |
|---|---:|---:|---:|
| Eager | 3.391 ms | 302,009 steps/s | 1.00x |
| Inductor | 0.578 ms | 1,772,373 steps/s | 5.87x |
| CUDA Graphs | 0.332 ms | 3,088,948 steps/s | 10.23x |

The benchmark uses FP32 and measures the full batched world model
transition, including action sampling and analytical dynamics.
Compilation and warmup are excluded.

Throughput includes frozen environments. These measurements were
obtained with the underlying rollout implementation, not the
public environment wrapper.

## Development

Clone the repository and install all optional dependencies:

```bash
git clone https://github.com/ORG/pacman-wam.git
cd pacman-wam

uv sync --all-extras
```

### Data collection

```bash
uv run --all-extras python scripts/collect_dataset.py \
    --config configs/collect.yaml
```

Collection parameters are defined in `configs/collect.yaml`.

### Training

```bash
uv run --all-extras python scripts/train_state_pacman.py \
    --config-name train
```

Training parameters are defined in `configs/train.yaml`.

### TensorBoard

```bash
uv run --all-extras tensorboard --logdir outputs
```

### Export pretrained weights

Place the trained Lightning checkpoint at:

```text
pacman_wam_checkpoint/nano_pacman_wam.ckpt
```

Export the inference weights:

```bash
uv run --all-extras python scripts/export_model.py
```

The exported weights are stored at:

```text
src/pacman_wam/assets/nano_pacman_wam.pt
```

### Build

```bash
uv build
```

## Acknowledgements

The original Pac-Man simulator is part of the Berkeley CS188
AI projects.

All original Berkeley licensing and attribution notices are
retained in the bundled source files.

## PPO

[Train a PPO policy and play an episode from a checkpoint](docs/ppo.md)
