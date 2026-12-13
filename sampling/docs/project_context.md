# Sampling planner handoff

The specification is in `goals.md`. Only the interfaces and completion tests are
scaffolded. Start with Rollouts using the README stage commands. The upstream
CPU state transfer test passes. No planner results exist yet.

Use one reusable PacmanEnv per planner. set_state resets its clock, so supply
remaining_steps from Berkeley. Keep [B, H] action histories padded with -1 even
when the real time limit shortens the search. Count actual batched rows stepped
separately from active rows. Keep baseline sampling independent of Berkeley's RNG.

Pilot defaults are seeds 42–44, (horizon, total trajectories) = (5,12), (10,12),
(10,24), plus one baseline per seed. Use one CPU thread, 1000 real steps maximum,
and Config defaults otherwise. Single-realization candidate scores are noisy.
Record provisional scientific observations only after evaluation.
