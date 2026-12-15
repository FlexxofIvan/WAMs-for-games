# Goal: Hybrid PPO-Guided Planning

Combine `feature/sampling-planning` and `feature/PPO-planning` into a single hybrid agent for Pac-Man. Use the trained PPO actor to guide WAM rollouts and its critic to estimate the continuation value. Execute only the selected first action in Berkeley Pac-Man and replan from the resulting real state.

The main scientific question is whether short model-based search improves a strong pretrained PPO policy, and at what inference cost. Do not assume that planning improves the policy.

## 1. Integration

- Create `feature/hybrid-planning` from the common repository history and merge both feature branches without modifying the original branches. Inspect existing work and preserve its interfaces, baselines, documentation and results.
- Keep one shared rollout engine. Reuse the sampling planners and the PPO encoder/model; do not maintain a second hybrid search implementation. Retain the existing PPO search script as a reference or delegate to the shared engine after checking equivalence.
- Make `pacman-wam` and `pacman-sampling` importable in one reproducible environment. Prefer a local editable dependency over the sampling package's current pin to `main`; preserve the existing package layout unless a change is justified.
- Obtain the pretrained H=2 checkpoint (`ppo-h2.pt`, training run `future_gpu_01`) and record its source, checksum and training configuration. Checkpoint availability is a potential blocker: do not silently substitute random weights or retrain PPO. If unavailable, finish the interfaces and tests using a clearly labelled test model.
- Fix the `(x, y)` versus `[y, x]` visitation indexing and reconcile reward documentation with current code. Keep unrelated experimental changes out of the integration.

## 2. Interfaces and objective

Reuse the existing planner contracts:

```python
planner.plan(state, action_mask, *, remaining_steps=None) -> int
rollout_policy(states, action_mask) -> Tensor  # [B, A], legal probabilities
terminal_value(states) -> Tensor              # [B], native score units
```

Implement a small checkpoint-loading adapter around `ActorCritic` and `encode_obs`. Restore architecture and encoding options from the checkpoint, including ghost features, upscaling and auxiliary horizon. Support stochastic and greedy (one-hot) rollout policies. Keep actor and critic independently selectable, with uniform policy and zero value as defaults. Use batched inference, `eval()` and `torch.inference_mode()`.

For each candidate, maximize

```text
J = sum(gamma**t * r[t] for t in range(L))
    + gamma**L * V_native(s_L) * (not terminated)
```

where `L` is the actual rollout length. Use native incremental game rewards and derive `gamma` from the checkpoint (normally 0.99). Convert the critic to native score units: `V_native = V_PPO / reward_scale` (normally `reward_scale=0.01`). Bootstrap at the planning horizon or time-limit truncation, but never after genuine termination. Cap rollouts by remaining episode steps. Do not combine shaped rewards with the native-reward critic in the primary experiments.

The critic estimates the return under the trained stochastic policy; using greedy continuation or optimized action sequences with this critic is an approximation to be evaluated, not an exact policy-value identity.

## 3. Planning methods

### Priority 1: Monte Carlo Action Evaluation

- Reuse `MonteCarlo` and the existing batched rollout engine. Allocate comparable numbers of stochastic WAM realizations to every legal initial action.
- Use PPO as the continuation policy and optionally bootstrap with its critic. Select the initial action with the highest mean estimated return. Keep both greedy and stochastic continuations available.
- Preserve death diagnostics, rollout counts and real-state immutability. Do not introduce additional risk penalties in the primary comparison.
- Add direct greedy PPO execution to the common evaluation interface as the main baseline. Expose policy, value, checkpoint, horizon, budget, seed and device through the CLI; log the effective configuration.

### Priority 2: Random Shooting and CEM

Proceed after MC integration is working and the initial benchmark is recorded.

- Random Shooting: sample legal actions using the PPO actor, optionally evaluate leaves with the critic, and retain the existing repeated-realization semantics. Document that selecting the best single stochastic rollout can favor lucky trajectories; use repeats or independent reevaluation where appropriate.
- CEM: first use the existing categorical proposal with the PPO critic. Then optionally initialize the proposal from PPO-guided simulated trajectories, accounting for legal masks and terminated rows. Keep exploration support and the existing elite update. Count initialization and all iterations/repeats in the total simulation budget. Do not treat marginal future-action predictions as an autoregressive plan.
- Keep uniform/zero-value variants available. Do not introduce MCTS, PPO retraining, or a new rollout engine in this branch.

## 4. Evaluation

Use the original Berkeley environment (`originalClassic`, 1,000-turn limit) for primary evaluation; use the WAM only for planning. Keep a separate WAM evaluation if useful for diagnosing model transfer. Keep the environment and planning random streams independent.

First reproduce the greedy H=2 PPO baseline and run the following ablation at a common horizon and budget:

| Method | Rollout policy | Terminal value |
|---|---|---|
| Direct PPO | -- | -- |
| MC | Uniform | Zero |
| MC | PPO stochastic | Zero |
| MC | Uniform | PPO critic |
| MC | PPO stochastic | PPO critic |
| MC | PPO greedy | PPO critic |

Start on CPU with `H=5`, `B=32` total trajectories per decision, and the checkpoint's discount factor. Use a small pilot (e.g. 10–20 seeds). Sweep promising configurations over `H in {1, 3, 5}` and `B in {16, 32, 64}` selectively; extend to `B=192` only if justified. For `H=1`, the continuation policy has no effect after the fixed initial action. Compare at matched allocated WAM transitions when possible, and report actual wall-clock costs, including CNN inference. Avoid an unnecessarily large Cartesian sweep.

Tune only on a designated development seed set. Compare selected configurations on a disjoint held-out set of at least 100 seeds if resources allow; report the actual sample size and limitations. The existing published seeds 1000–1099 can be used to reproduce the PPO baseline, but are not a fresh held-out set. Include the strongest existing sampling baselines, and hybrid Shooting/CEM once available. Do not choose the final configuration on held-out results.

Record per-episode native score, win/loss/truncation, episode length, mean planning latency, active and allocated WAM transitions, and configuration/checkpoint provenance. Summarize mean, median, win rate, paired score differences with bootstrap confidence intervals, and score versus inference cost. Treat results from one trained checkpoint as conditional on that checkpoint. If search underperforms PPO, inspect actor/critic contributions, death diagnostics and short-horizon action ranking before increasing the budget.

Save reproducible commands, configuration files and machine-readable results; update `docs/scientific_content.md` (or the existing sampling scientific-content file) with observations, limitations and negative results. Keep large artifacts outside Git, but retain small summaries and instructions to recover raw results.

## 5. Completion criteria

- [ ] Both branches are integrated into one reproducible environment; existing baselines remain runnable.
- [ ] A real pretrained PPO checkpoint loads correctly; adapter outputs match direct model inference, legal masks are respected, and critic scaling and discount are consistent.
- [ ] Targeted tests cover terminal/truncation handling, adapter outputs, budget accounting, legal actions, and no mutation of the real environment. Existing relevant tests pass.
- [ ] Greedy PPO and hybrid MC run complete Berkeley episodes through the common evaluator, with independent actor/critic options and reproducible configuration.
- [ ] A matched pilot and a documented horizon/budget study establish whether hybrid MC is worth pursuing. The held-out comparison is completed or its resource limitation is explicitly recorded.
- [ ] Hybrid Shooting and critic-guided CEM work through the same engine; PPO-initialized CEM is an optional extension if supported by pilot results.
- [ ] README and scientific notes describe setup, checkpoint provenance, commands, results, limitations and remaining work. No performance improvement is required for completion.

Keep the implementation minimal, readable and consistent with existing repository conventions. Run focused tests after substantive changes and a final integration check, rather than after every minor edit. Coordinate changes with the other contributors and record task ownership/status according to existing project conventions.

## Updated provisional selection criterion

Per the user's instruction, compare candidate configurations primarily by
mean fraction of ordinary food pellets collected in Berkeley, with capsules
excluded. Report food counts, win rate, native score and inference cost as
secondary outcomes. Planning rewards and critic units retain their existing
definitions. The initial comparison uses development seeds 0–9 and remains
provisional. Previous score-based rankings do not establish food rankings.
