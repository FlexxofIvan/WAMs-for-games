# Sampling planner handoff

The specification is in `goals.md`. The shared rollout engine and default policy/value are implemented.
The random baseline samples uniformly over the root mask with a persistent
seeded generator and reports zero model transitions. Its existing Berkeley
integration check passes. Random Shooting now reuses a WAM of Config.budget
rows and a persistent action generator. It averages contiguous groups of
Config.repeats scores, selects the best candidate's first action, and exposes
both transition counters. Assume budget is divisible by repeats and the
effective horizon is positive. Ties select the first candidate.
Construction seeds the WAM's global PyTorch RNG once; interleaved planners
share simulator randomness.
Monte Carlo now cycles legal initial actions in native order, giving counts
differing by at most one, then selects the highest mean return under independent
policy continuations. Assume budget covers every legal action. Any Config.repeats
setting is replaced with 1 for MC. Ties select the lowest native action index.
It reuses the WAM and generator and exposes both transition counters.
CEM is implemented. Its total budget is split equally across iterations,
with budget divisible by iterations * repeats. Each decision starts uniform.
Elite selection uses mean candidate returns and ceil(elite_fraction * candidates),
at least one elite. Elite actions are recovered from surviving replicas so an
early death of one replica does not discard actions executed by another.
Updates ignore -1 padding and keep previous probabilities at empty timesteps.
Smoothing weights elite frequencies, with 0 < smoothing < 1 assumed to retain
legal support. The best evaluated first action across iterations is returned.
The final distribution is available as agent.proposal. All iteration/repeat
work is included in counters. The optional rollout policy is ignored by CEM.
All 14 existing tests passed. Repeated-candidate CEM CLI and demo smoke runs
passed with short episodes. Demo rendering was patched out. No tests added.
The comparison runner remains unimplemented.
Single-episode evaluation now works for all four methods, using remaining
real steps to cap planning. It records config, outcome, length, mean planning
latency in milliseconds, total and mean active/allocated transitions, and
wall seconds including construction and cleanup. Win means genuine termination
with no remaining food in the Berkeley observation. CLI uses one CPU thread,
prints JSON, and optionally writes a new CSV via --output. No overwrites.
The three existing implemented-method evaluation checks passed, alongside a
three-step MC CLI smoke run. No tests added.
Existing balanced-allocation and MC integration checks passed (2 tests), as did
a three-step MC demo smoke run with rendering and sleep disabled. No tests added.

Random Shooting validation used the existing mean-ranking and Berkeley
integration checks (2 passed) and a three-decision CPU smoke run with horizon 5,
12 trajectories and 3 repeats. Each decision used 60 active/allocated
transitions and preserved the real state. No tests were added. The evaluation
entry point now passes its existing checks for all methods.
The demo supports random, shooting, mc and cem with a common rendered episode loop,
remaining-step limits, and WAM cleanup. It defaults to CPU with one PyTorch
thread and exposes seed, horizon, budget, repeats, max-steps and frame delay.
CLI help and two-step episodes for both methods passed with rendering and
sleep patched out. Graphical rendering has not been verified in this session. No planner comparison results exist yet.

Validation completed with the existing Rollouts and Interfaces checks (3 passed)
and actual CPU WAM smoke runs using 12 rows, horizon 5, repeats 3, with both
uniform policy and categorical proposal. Both used 60 active/allocated
transitions and preserved the Berkeley state. No tests were added.

Rollout assumes valid parameters, shapes, devices and legal probability mass.
The active-repeat legal-mask invariant remains checked because differing masks
would invalidate shared-sequence scoring. Existing focused checks still pass.
Rollout batch size comes from wam.num_envs; planners allocate Config.budget.
Pass a persistent torch.Generator for action draws across decisions/iterations.
Without one, each call seeds its action generator from Config.seed. Seed
PyTorch's global RNG once per evaluation run for stochastic WAM transitions.
Repeated candidates share actions from the first surviving replica's policy,
with matching active legal masks required. For state-dependent policies this
is a representative-state approximation; repeated policy-guided candidate
estimates are not independent fixed-sequence evaluations.

Use one reusable PacmanEnv per planner. set_state resets its clock, so supply
remaining_steps from Berkeley. Keep [B, H] action histories padded with -1 even
when the real time limit shortens the search. Count actual batched rows stepped
separately from active rows. Keep baseline sampling independent of Berkeley's RNG.

Pilot defaults are seeds 42–44, (horizon, total trajectories) = (5,12), (10,12),
(10,24), plus one baseline per seed. Use one CPU thread, 1000 real steps maximum,
and Config defaults otherwise. Single-realization candidate scores are noisy.
Record provisional scientific observations only after evaluation.

Optional reward_fn is shared by rollout, all model-based planners and
run_episode. See README for the batched Python interface. Native score is the
default and Berkeley supplies the reported score. All 14 existing tests passed.
A one-step CPU check with a STOP-only objective changed the real score from
+9 to −1 for each model-based planner (seed 42, budget 24), confirming separation
of the planning objective from game scoring.
