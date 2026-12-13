# Sampling planner handoff

The specification is in `goals.md`. The shared rollout engine and default policy/value are implemented.
The random baseline samples uniformly over the root mask with a persistent
seeded generator and reports zero model transitions. Its existing Berkeley
integration check passes. The three planning algorithms and evaluation remain
stubs. Next implement Random Shooting.
The demo defaults to RandomBaseline, renders every state including the final
frame, and accepts --seed and --delay. CLI help was checked; graphical
rendering has not been verified in this session. No planner comparison results exist yet.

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
