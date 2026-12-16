Selected experiment figures

Actor–critic summary uses 28 matched seeds (10–37) across five groups. The four planner groups reuse their completed extension, and 20 missing direct greedy PPO episodes were added. Planner gamma=1 versus critic training gamma=0.99 remains a methodological limitation.

Food attraction uses 100 paired seeds/model (10–109). Both performance and paired-effect figures and the three-model KDE use all 300 episodes. The Gaussian KDE uses a shared normal-reference bandwidth per metric, 1.06 times pooled sample standard deviation times 100^(-1/5). Gaussian tails can extend beyond physical bounds. Input records and bandwidth metadata are under runs/food-attraction-extension60-001/combined/food_attraction.

Reward components use the completed extension002 pooled figures.

PPO risk by horizon includes uniform random and stochastic PPO continuation policies, with 30 PPO-source roots and 50 continuations per action. The full panel averages all roots. The second panel conditions separately at each horizon on at least one sampled death. Support counts are displayed, and its conditional estimates cannot be interpreted as unconditional risk. Stochastic PPO was selected by user preference. These data do not establish superiority over greedy PPO. Filtered numeric statistics match the original three-policy analysis exactly.

Model comparison contains score_step_time (all unique available seeds, n shown per row) and score_step_time_matched (ten identical seeds, 10–19, for every configuration). Across 24 configurations it uses 1,042 episodes after removing 118 overlapping copies. Three aligned panels show native score, ordinary food collected, and recorded mean decision time in milliseconds. Each episode has equal weight. Pointwise 95% bootstrap intervals describe sampling variation. CPU latency comes from historical runs with varying system load and excludes environment stepping and file writes. Data, audit, and the standalone plotting script are under runs/model-cost-comparison-001.

Position depth was removed from this selection at the user’s request following their assessment that the effect is absent or negative. Original research outputs remain in their experiment directories. Its off baseline supplies additional baseline seeds to the model comparison.

Source paths are in sources.json. Previous selected copies are preserved under runs/selected-figures-before-update-001. The actor–critic and food-attraction updates completed successfully in runs/selected-extensions-001.
