# Scientific observations

## Provisional — short-horizon losses and seed sensitivity

CPU, one thread, originalClassic, horizon 10, budget 24, gamma 1, repeats 1.
Scores (episode lengths) from scripts/evaluate.py via run_episode, seeds 42–44
in order. Seed 42 reproduced results/{mc,shooting}_seed42.csv. Other runs
were in-memory diagnostics.

| Method | 42 | 43 | 44 |
|---|---|---|---|
| Random | −392 (42) | −424 (44) | −476 (86) |
| MC | −177 (57) | 440 (140) | 190 (120) |
| Shooting | 880 (160) | −308 (48) | 858 (232) |

Seed 42, Shooting decision 160. Inspecting rollout returns grouped by first
action gave maxima STOP −501, NORTH −501, SOUTH −502. All 24 trajectories
ended within five steps. The selected NORTH collided immediately. Replaying
the first 159 actions in Berkeley with seed 42 and changing only the last
action gave SOUTH −1 (alive), NORTH and STOP −501 (dead). The time penalty
can favor earlier death when all sampled continuations lose with equal food.
This does not establish a longer escape path. MC decision 57 selected STOP
with one return of 0 and seven of −501, then lost. Small samples and uniform
continuations may misrepresent escape opportunities. Three seeds cannot
establish a ranking or isolate WAM prediction error.
