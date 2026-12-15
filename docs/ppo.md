# PPO for PacmanEnv

## Results on Berkeley Pac-Man

All available policy checkpoints played the same 100 episodes in Berkeley `originalClassic` with seeds 1000–1099, greedy legal actions, no search, and a 1,000-turn limit. Return is the raw game score. SD is the sample standard deviation across episodes. All models used training seed 0. “None” means standard PPO with the actor and critic only. H=2 and H=4 add auxiliary predictions for the next two or four actions.

[Download episode returns and lengths for both environments](ppo-evaluation.csv).

### Matched training runs

These three policies used the same training budget, 11-channel input, 128 parallel games, 64 steps per rollout, and minibatches of 256. The release assets `ppo-h2.pt` and `ppo-h4.pt` correspond to the second and third rows.

| Run | Horizon | Training setup | Total training steps | Mean return | Median | SD |
|---|---|---|---:|---:|---:|---:|
| `scratch_gpu_01` | None | From scratch, 11 planes | 9,994,240 | 1,344.60 | 1,382.0 | 455.7 |
| `future_gpu_01` | 2 | From scratch, 11 planes | 9,994,240 | 1,823.05 | 1,793.0 | 319.5 |
| `future_gpu_h4_scratch_01` | 4 | From scratch, 11 planes | 9,994,240 | 1,443.31 | 1,443.5 | 270.6 |

The mean return differences relative to standard PPO were +478.45 for H=2 and +98.71 for H=4. H=2 exceeded H=4 on 90 of the matched seeds. These results describe one trained checkpoint per configuration.

### Other training checkpoints

| Run | Horizon | Training setup | Total training steps | Mean return | Median | SD |
|---|---|---|---:|---:|---:|---:|
| `pacman_ppo_1797256319` | None | From scratch, 6 planes | 2,998,272 | 961.12 | 892.0 | 327.4 |
| `pacman_ppo_1797258584` | None | Fine-tuned from the 6-plane model, 11 planes | 4,841,472 | 1,076.67 | 949.5 | 418.1 |
| `future_gpu_01_ft_2m` | 2 | Fine-tuned from H=2 | 11,993,088 | 1,760.03 | 1,768.0 | 321.3 |
| `future_gpu_01_h4_ft_2m` | 4 | Fine-tuned from H=2, partial checkpoint | 10,403,840 | 1,822.29 | 1,806.0 | 317.0 |

### Short GPU throughput benchmarks

| Run | Horizon | Training setup | Total training steps | Mean return | Median | SD |
|---|---|---|---:|---:|---:|---:|
| `bench/pacman_ppo_1797259831` | None | 128 games, minibatch 256 | 327,680 | -128.06 | -89.5 | 195.2 |
| `bench/pacman_ppo_1797260047` | None | 256 games, minibatch 512 | 327,680 | -202.64 | -268.5 | 135.8 |

### WAM evaluation

The checkpoint file for `scratch_gpu_01_ft_2m` is missing locally. Its saved evaluation covers the WAM simulator, so its score is reported here with the two other runs measured under the same WAM protocol (100 episodes, seeds 1000–1099, depth 0).

| Run | Horizon | Total training steps | Mean return | Median | SD |
|---|---|---:|---:|---:|
| `scratch_gpu_01` | None | 9,994,240 | 1,412.80 | 1,433.5 | 424.0 |
| `scratch_gpu_01_ft_2m` | None | 11,993,088 | 1,583.45 | 1,588.0 | 309.9 |
| `future_gpu_01` | 2 | 9,994,240 | 1,824.02 | 1,833.5 | 305.7 |

To reproduce a Berkeley row, substitute the run directory and export the episode scores.

```bash
OMP_NUM_THREADS=1 uv run --locked python scripts/eval_ppo_search.py outputs/ppo/scratch_gpu_01/model.pt \
  --env berkeley --depths 0 --seed 1000 --episodes 100 --csv outputs/baseline-berkeley.csv
```

## Release files

The `ppo-horizons-v1` bundle includes both checkpoints, `berkeley-returns.csv` with paired scores, `SHA256SUMS`, and the matching source archive. Extract the source archive, place the checkpoints at its repository root, and run the examples there. From the directory containing the bundle files, verify downloads with `sha256sum -c SHA256SUMS`.

## Load the policy in Python

Use the source code from the same revision as the checkpoints. The model definition lives in [models.py](../src/pacman_wam/ppo/models.py) and the board encoder in [obs.py](../src/pacman_wam/ppo/obs.py). Each checkpoint contains the PyTorch state dictionary (`model`), training configuration (`args`), and transition count (`global_step`).

Place `ppo-h4.pt` in the repository root and start Python there with `uv run --locked python`. The same example works with `ppo-h2.pt`.

```python
import torch

from pacman_wam.envs.berkeley import BerkeleyEnv
from pacman_wam.ppo.models import ActorCritic, prediction_horizon
from pacman_wam.ppo.obs import NUM_ACTIONS, encode_obs

checkpoint = torch.load("ppo-h4.pt", map_location="cpu", weights_only=True)
config = checkpoint["args"]
env = BerkeleyEnv(max_episode_steps=config["max_episode_steps"])
try:
    obs, info = env.reset(seed=1000)
    board = encode_obs(obs, config["ghost_features"])
    policy = ActorCritic(*board.shape[1:], NUM_ACTIONS, upscale=config["upscale"],
                         future_horizon=prediction_horizon(config))
    policy.load_state_dict(checkpoint["model"])
    policy.eval()
    with torch.inference_mode():
        while True:
            action, _, _ = policy.act(board, info["action_mask"], deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            if (terminated | truncated).item():
                break
            board = encode_obs(obs, config["ghost_features"])
    print(info["episode_return"].item())
finally:
    env.close()
```

To fine-tune the loaded H=4 model, start a new run with its weights. The training script restores the observation settings and prediction horizon. Adam and the learning-rate schedule restart.

```bash
uv run --locked --extra train python scripts/train_ppo.py \
  --init-from ppo-h4.pt --device cuda --seed 0 --lr 0.000025 \
  --num-envs 128 --rollout-steps 64 --mini-batch-size 256 \
  --total-timesteps 2000000 --run-name h4_release_finetune
```

## Policy architecture

```mermaid
flowchart TD
    board["11 board planes · 27 × 28"] --> zoom["Nearest-neighbor upscaling ×3"]
    zoom --> cnn["Conv + ReLU ×3<br/>32 filters 8×8 / stride 4<br/>64 filters 4×4 / stride 2<br/>64 filters 3×3 / stride 1"]
    cnn --> fc["Flatten → Linear 512 → ReLU"]
    fc --> actor["Actor · 5 action logits"]
    mask["Legal-action mask"] --> decision["Masked distribution → greedy move"]
    actor --> decision
    fc --> critic["Critic · scalar state value"]
    fc --> aux["Training only · H × 5 logits<br/>predict actions at offsets 1 through H"]
```

Both checkpoints execute one action per observation. The auxiliary head learns from future actions in the same rollout and episode. Its mean cross-entropy over valid targets has weight 0.1 in the training loss.

## Watch a checkpoint

Run these examples from the repository root. uv sets up the project environment using the versions in `uv.lock`.

```bash
uv run --locked python scripts/watch_ppo.py outputs/ppo/pacman_ppo_1797256319/model.pt
```

The command opens a Berkeley Pac-Man window using Tk and plays one episode in PacmanEnv. The actor picks the most likely legal action by default. Use `--sample` to sample from the policy, `--seed 42` to change the random seed, or `--headless` to print the result without opening a window. The script reads the action masking and input scaling settings from the checkpoint. The path above refers to a local training run. Substitute your own checkpoint from `outputs/ppo/<run-name>/model.pt`.

## Train a policy

```bash
uv run --locked --extra train python scripts/train_ppo.py --device cuda --num-envs 64 --total-timesteps 3000000
uv run --locked --extra train tensorboard --logdir outputs/ppo
```

Use `--device cpu` for CPU training. TensorBoard is optional. Each rollout collects a fixed number of steps from every parallel game. With the settings above, the last full rollout ends at 2,998,272 transitions. The checkpoint stores the actor and critic weights, run arguments, and transition count. An exact training restart would also require the optimizer and training state.

## Method

The policy learns from transitions generated by the world model inside PacmanEnv. It chooses each move with one network call. The optional search procedure described below simulates future trajectories at decision time.

The encoder rounds agent positions to grid cells and represents the board as six binary planes of 27 × 28 cells each. These planes encode walls, food, capsules, Pac-Man, active ghosts, and scared ghosts. The base encoding discards movement directions and the remaining scare time. The `--ghost-features` option adds four planes for ghost directions and a fifth marking cells where a ghost's scare timer will expire in one to five turns.

A shared CNN processes the upscaled board. The actor predicts probabilities for five actions using a legal-action mask. The critic estimates the expected discounted return. During rollout, PPO stores the chosen actions, their log probabilities, the masks, and the critic's estimates. During training, PPO reuses the masks and clips the new-to-old action probability ratio in the policy objective. The loss also includes the critic's prediction error and an entropy bonus.

Generalized advantage estimation (GAE) runs independently for each game. At a terminal state, the future value is zero. At a time limit, PPO bootstraps from the discounted value of the final observation before reset. In both cases the GAE recursion stops at the episode boundary. By default, training scales rewards by 0.01. Playback reports the sum of the original environment rewards.

## Fine-tune a checkpoint

Run this example from the repository root on a machine with CUDA.

```bash
OMP_NUM_THREADS=1 uv run --locked --extra train python scripts/train_ppo.py \
  --device cuda --init-from outputs/ppo/pacman_ppo_1797256319/model.pt \
  --ghost-features --lr 0.00005 --num-envs 64 --rollout-steps 128 \
  --mini-batch-size 128 --total-timesteps 10000000 --save-every 25
```

The actor and critic start from the saved weights. When adding ghost features, the first layer starts with zero weights for the new channels, so they initially contribute zero to the network output. Adam and the linear learning rate schedule restart. The step budget counts additional transitions in full rollouts. The TensorBoard step counter includes the original training transitions. The script creates a new directory under `outputs/ppo` and writes `model.pt` every 25 updates and at the end of this run. The playback script reads the observation encoding from the checkpoint.

## Train from scratch and compare search depths

```bash
export OMP_NUM_THREADS=1
uv run --locked --extra train python scripts/train_ppo.py --device cuda --ghost-features \
  --num-envs 128 --rollout-steps 64 --mini-batch-size 256 --lr 0.00025 \
  --total-timesteps 10000000 --save-every 25 --run-name scratch_gpu_01
uv run --locked python scripts/eval_ppo_search.py outputs/ppo/scratch_gpu_01/model.pt \
  --device cpu --seed 42 --episodes 100 --depths 0 1 3 --samples 4
```

Choose an unused run name. Each update uses 8,192 transitions, the same as collecting 128 steps from 64 games. Larger batches give the GPU more work per call. Shorter rollouts bootstrap from the critic more frequently at buffer boundaries, and larger minibatches reduce the number of Adam steps per epoch. Compare transitions per second (SPS) and average episode return at the same transition count. Use `--profile-env` to measure the fraction of rollout time spent in the environment.

At depth 0, the policy picks the most likely legal action. At greater depths, the evaluator runs independent simulations for each legal first move, sampling ghost actions and following the greedy Pac-Man policy for subsequent moves. It sums the discounted, scaled rewards and adds the critic's discounted value estimate for branches that have yet to terminate. The search horizon is capped at the number of turns left. Time limits use the same bootstrap convention as training. The agent executes the first action and repeats the search on the next turn.

The evaluator reports mean and median episode return and milliseconds per decision. All depths use the same range of episode seeds. Search draws use a separate random stream from the game. Reduce the episode count for a quick check or use `--device cuda` to compare devices. During training, PPO samples actions from the policy.

## Future-action prediction horizon

On a fresh run, `--future-actions` trains the network to predict the next two actions from the current observation. Use `--future-horizon 4` to predict actions at steps t+1 through t+4. The auxiliary loss excludes targets beyond an episode or rollout boundary. When fine-tuning with a different horizon, the model keeps the learned outputs for offsets shared with the checkpoint. During play, the actor still chooses one action per turn.
