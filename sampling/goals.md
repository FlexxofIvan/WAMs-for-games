# Goal: Sampling-Based Planning

Implement and evaluate three sampling-based planning methods for Pac-Man using Ivan's WAM as the rollout simulator. Keep the implementation independent of RL training and ready for later integration with learned policies and value functions.

## 1. Scope

- Random Shooting: sample candidate action sequences, evaluate their returns, and select the first action of the best sequence.
- Monte Carlo Action Evaluation: estimate the expected return of each legal initial action using multiple rollouts under a common rollout policy; select the action with the highest mean return.
- Discrete Cross-Entropy Method (CEM): iteratively sample action sequences from a categorical distribution, select elite candidates, and update the sampling distribution using their action frequencies.

Use receding-horizon planning: execute only the selected first action in the real environment and replan from its new state. Include a uniform random legal-action policy as the baseline. Do not implement RL training, MCTS, or GPU-specific optimizations in this branch.

## 2. Interfaces

Inspect the existing repository and WAM API before implementation. Reuse existing conventions and abstractions where possible. The following interfaces specify the intended behavior, not mandatory class or file names.

```python
planner.plan(state, action_mask) -> int

rollout_policy(states, action_mask) -> Tensor  # [B, A], probabilities
terminal_value(states) -> Tensor              # [B], expected future return
```

- `state`: one current environment state, including the information required to initialize independent WAM rollouts. Use the existing state representation rather than introducing a duplicate format.
- `action_mask`: legal actions at the current state; batched masks have shape `[B, A]`.
- `B`: number of parallel rollouts; `A`: number of actions in the WAM action space.
- `plan` returns one legal action in the environment's native action indexing. Planning must not advance or modify the real environment.
- `rollout_policy` is optional and defaults to uniform sampling over legal actions. It guides action generation in Monte Carlo rollouts and policy-guided Random Shooting. Standard CEM uses its own categorical proposal; leave policy-guided CEM for future work.
- `terminal_value` is optional and defaults to zero. It estimates the remaining discounted return beyond the explicit planning horizon. It must support batched inference and return values in the same reward units as the planner.
- Both optional components must be replaceable by adapters around a trained actor, critic, or Q-network without modifying the rollout engine. Implement only the default components in this branch.

Expose the planning horizon `horizon`, rollout budget (or candidate count and evaluation repeats), discount factor `gamma`, and `device` through configuration. Expose CEM iterations, elite fraction, and distribution smoothing as additional parameters. Support reproducible seeding to the extent allowed by the simulator.

## 3. Shared rollout engine

Implement one reusable batched rollout engine for all three planners. Use PyTorch and the existing WAM operations for initialization, transitions, rewards, termination, and action masks.

- Initialize every candidate rollout from the same root state, with independent stochastic realizations where supported by the model.
- Use the WAM's native incremental game-score reward. Do not add reward shaping or clipping. Make `gamma` configurable; use `1.0` for initial pure-planning experiments. Future RL integration must use a consistent discount factor and reward scale.
- Stop accumulating rewards after episode termination. Add the discounted terminal value only for trajectories whose episode has not genuinely terminated. Handle truncation according to the agreed environment semantics; distinguish it from termination and document the choice.
- For fixed action sequences, define an explicit, consistent rule for handling actions that become illegal during simulation. Keep CEM's sampled variables and elite updates consistent with that rule. Never silently treat a repaired sequence as the original executed sequence.
- For stochastic dynamics, support repeated evaluation of a candidate sequence and selection by its mean return. Monte Carlo Action Evaluation must allocate comparable rollout counts to each legal initial action. Report when single-realization Random Shooting or CEM is used.
- Start with CPU execution. Keep tensor operations batched and device-independent; avoid Python loops over individual trajectories. A loop over the planning horizon or CEM iterations is acceptable.

For a rollout of length H without early termination, the objective is:

```text
J = sum(gamma**t * reward[t] for t in range(H))
    + gamma**H * terminal_value(final_state)
```

Use the actual rollout length for early stopping and a zero continuation value at genuine terminal states. If the WAM does not expose a required operation, document the limitation and use a minimal adapter rather than changing the upstream environment without agreement.

## 4. Evaluation

Provide a common evaluation entry point for the three planners and the random baseline. Evaluate actions in the original Berkeley environment, using WAM only for planning. Use identical initial conditions and seed sets where supported.

Record final game score, win rate, episode length, planning latency per decision, and total model transitions per decision. Count all CEM iterations and repeated candidate evaluations in the computational budget; distinguish simulated active transitions from allocated batched work if they differ.

Run a small reproducible CPU comparison and vary both the planning horizon and rollout budget. Compare methods at matched model-transition budgets where practical, and report actual wall-clock costs. Save results in a machine-readable format and provide a concise summary of the observed behavior. Include a visual demo of at least one planner playing Pac-Man using the available rendering interface.

## 5. Completion criteria

The branch is complete when:

- [x] All three planners run end-to-end through the common interface and select legal actions.
- [x] The shared batched rollout engine correctly handles rewards, discounting, action masks, early termination, and optional terminal values.
- [x] A random baseline and a common evaluation entry point are available; each planner can be run on CPU with documented commands.
- [x] Small targeted correctness checks pass: return calculation, legal actions, no mutation of the real environment, balanced initial-action evaluation in Monte Carlo, and normalized categorical probabilities in CEM. Where feasible, verify trajectory scoring against exhaustive enumeration on a tiny deterministic example.
- [x] A reproducible CPU experiment compares the baseline and all three planners, includes horizon and rollout-budget variations, and records the metrics above. No required performance ranking is assumed.
- [x] A visual demo works with the existing renderer, or any renderer limitation is documented with a reproducible alternative.
- [x] The optional policy and value interfaces work with simple test substitutes; no trained RL checkpoint is required.
- [x] A short README documents setup, execution, algorithm parameters, stochastic evaluation, results, and known limitations. Existing dependency management and upstream WAM interfaces remain intact.

GPU benchmarking and hybrid RL integration are follow-up tasks, not acceptance requirements. Keep the code minimal and readable. Run focused tests after substantial changes and a final integration check; avoid redundant testing after minor edits.

The optional exhaustive-enumeration check is deferred by the user at this stage.
Exploration rewards and visitation memory were subsequently authorized extensions.
