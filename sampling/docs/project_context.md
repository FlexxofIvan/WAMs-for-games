# Sampling planner handoff

## Scope and status

Work is confined to sampling/ on feature/sampling-planning. The original
goals.md criteria are met by the implementation, existing targeted checks,
CPU comparisons and renderer demonstration. Exhaustive deterministic
enumeration is deferred by the user. No new tests are requested.

## Implementation

- rollout.py resets batched WAM rows from a Berkeley root, samples legal
  actions, masks finished trajectories, discounts returns and counts work.
  Uniform legal-action sampling and zero terminal value are defaults.
  Bootstrapping applies at truncation and horizon, never genuine termination.
- planners.py provides random, shooting, mc and cem. Planning executes no real
  environment steps. MC balances initial-action counts within one trajectory
  and forces repeats=1. Shooting averages repeated candidate returns.
- CEM splits the total trajectory budget across iterations and repeats.
  Each decision starts from a uniform proposal. Elite action counts ignore
  padding. Smoothing weights elite frequencies. The best evaluated candidate
  across iterations supplies the first action.
- simulator.py optionally counts ghost captures before respawning. Upstream
  WAM code is unchanged.
- evaluation.py supports one method with one or multiple seeds, JSON summaries
  and a new CSV. The unfinished --comparison option was removed.
  Records include reward preset names and JSON reward_parameters, including
  nested visitation base coefficients. Reported scores are always native.
- scripts/demo.py renders all four methods using Berkeley graphics.
  The original-renderer seed-14 GIF reproduced score 2636 over 334 turns.
  Local export helpers and GIFs live under ignored job_runners/ and results/.

## Rewards

Native scoring is the default. exploration_reward exposes all coefficients
as keyword arguments. Current defaults are food=20, ghost=400, win=500,
inactivity=2, turn=1, and loss cost=50+1000/dt. dt starts at one at every
planning root. half_turn_cost uses 0.5. reversal_only charges only 180° turns.

VisitationReward adds a real-position visit cost to a configurable base_reward.
The default base disables turn costs. Each planner copies its reward and
records the real root once per decision, including stationary turns.
Counts decay before adding the current visit. Simulations only read counts.
The visitation presets use decay=1 and penalties 1 and 0.5. Custom functions
receive states, actions, next states, events, termination, truncation and dt.
Inputs are read-only. Direct custom rollouts require event tracking.

## Assumptions and limitations

Assume valid shapes, parameters, positive legal probability mass and nonzero
effective horizons. Shooting budgets are divisible by repeats. CEM budgets
are divisible by iterations × repeats, with smoothing strictly between zero
and one. MC budgets cover all legal initial actions.
Repeated candidates share actions guided by the first surviving replica.
Active repeats must have identical legal masks. With state-dependent policies,
this is a representative-state approximation.
WAM randomness uses the global PyTorch RNG. Seed once per episode. Interleaved
planners share this randomness. Evaluation uses one CPU thread.
Custom reward metadata records keyword defaults and partial keyword overrides.
Additional custom state or closure parameters must be saved separately.
Risk-based action selection is discussed but unimplemented.

## Evidence and artifacts

All 14 existing tests passed after reward consolidation. Checks cover return
calculation, legal masks, discounting, termination, truncation, terminal values,
balanced MC starts, CEM normalization, root preservation and short evaluation.
Original reward presets matched the refactor exactly on seeded batches.

The native sweep completed 33 configurations × 100 seeds. Later reward
comparisons used 20 seeds. Scientific interpretations and provenance are in
scientific_content.md, with agent findings marked provisional.
results/ and scripts/job_runners/ are local ignored artifacts. Preserve them.
notebooks/score_histograms.ipynb reads the native sweep CSV when available.
The user has local notebook edits. Do not overwrite them.

The MC turn-cost sweep completed all 160 episodes at horizons 5 and 10,
budget 192, seeds 0–19 and costs 0, 0.5, 1, 2. Results and provisional
interpretations are recorded in scientific_content.md. No experiment is running.

MC diagnostics are opt-in through evaluation --diagnostics DIRECTORY.
rollout optionally exposes death_steps (zero for no observed death), recording
active termination with food remaining, separate from wins and truncation.
MC groups these by initial action alongside returns and sample counts.
Evaluation retains the last 15 decisions and writes a per-seed JSON with the
outcome, selected actions, real root position, food and dangerous-ghost
Manhattan distance (walls ignored). Conditional mean death time excludes
survivors. No extra rollouts or random draws are used. Other planners do not
yet support per-action diagnostics. All 14 existing tests passed.

position_value.trajectory_counts computes exact cardinal-walk counts by dynamic
programming on a static [row,column] wall mask, excluding STOP but allowing
reversals/revisits. scripts/plot_position_value.py exports NPZ and PNG,
preserving Berkeley's x/y orientation (origin lower). Default length is 3.
Controlled corridor, open interior and blocked-map checks passed. Counts on
the default layout range from 3 to 26. This is a walls-only geometric proxy,
including ghost-house floor. It has not been integrated into planning.

PositionValue is now available through --value position --position-penalty 10
in evaluation and demo. It caches the static wall-based map on first call and
returns -penalty * max(0,(8-C3)/8)^2. Existing rollout bootstrapping applies it
once at horizon/truncation, never after termination. Position indexing is
(x,y) into map[y,x], verified against Berkeley walls. One layout per instance.
Evaluation records terminal_value and position_penalty. Existing 14 tests,
controlled endpoint values and three-step MC evaluation passed.

The MC death/ghost coefficient sweep completed all 280 episodes. Results and
provisional findings are in scientific_content.md. It used zero terminal value.

## Manual WAM simulator

Manual simulator branch: feature/wam-manual-simulator.
`scripts/play_wam.py` runs one CPU eager WAM instance through
`pacman_sampling.manual`. Arrow keys map to NORTH/SOUTH/EAST/WEST and Space
to STOP. Only a legal new keypress calls step; there is no transition timer.
Tk key-release deferral filters X11 autorepeat. Illegal inputs and completed
episodes stay frozen. Existing Berkeley graphics render WAM state only.
Validation: real WAM checks passed for invalid/blocked inputs preserving state
and RNG, STOP transitions, and truncation freeze. An actual Tk event integration
check passed for rendering, held-key/release-press autorepeat filtering, separate
keypresses and idle freeze. GUI validation required access outside the sandbox.
