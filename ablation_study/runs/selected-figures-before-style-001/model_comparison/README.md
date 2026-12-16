Controller performance and recorded decision cost

score_step_time uses all unique seeds per configuration, with sample counts in row labels. score_step_time_matched restricts every configuration to the same ten seeds (10–19). Each figure contains native score, ordinary food collected, and mean decision time.

Latency is calculated per episode as total action-selection/planning time divided by turns, then averaged equally over seeds. Disk writes, state saving, and environment stepping are excluded. Horizontal intervals are pointwise 95% bootstrap intervals over episodes (5,000 replicates, seed 4141). Timing records span historical runs and varying load, so timing intervals do not capture all hardware/system uncertainty. No latency-based causal claim or statistically established Pareto frontier is made.

All planners shown use WAM, B=16 and H=5 unless H=20 is indicated. Direct greedy PPO performs no rollout planning. Reward variants are all evaluated with native environment score. Critic checkpoint gamma is 0.99 while planner gamma is 1. Position-depth variants are excluded from this selected overview. The off baseline reuses the largest completed sample without rerunning it.

Episodes were deduplicated by configuration and seed, with overlapping outcomes verified equal. Each retained trace passed decision-count, legality, score-sum, and latency-sum checks. Source files and hashes are in audit.json. Partial food-attraction extensions are excluded until their result.json reports completion.
