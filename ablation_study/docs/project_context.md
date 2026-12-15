# Ablation study implementation plan

Branch `feature/ablation-study` starts at `feature/hybrid-planning` commit
`c4f6b8442219611a4feeffe437ce5558131a9847`. The two existing untracked inputs
were AGENTS.md and goals.md. Follow goals.md for scope and acceptance.
Status is interface scaffolding only. No scientific runs or results yet.

## Build order and release gates

1. **Storage and execution (P0).** Put a thin CLI in scripts/study.py and
   modules in src/pacman_ablation. Expand explicit smoke, pilot and final
   profiles into a dependency list. Inspect dependencies, checkpoint hashes,
   device, seed overlap and work before allocating models. Record effective
   settings, software, git status and hardware in each run manifest.
   Use new output directories only. Hash canonical scientific settings,
   schema, model hashes, seeds and root content for task IDs. Keep hardware
   in attempt metadata. Write each attempt separately, publish a completion
   marker exclusively after checks, retain interruptions, reject conflicting
   manifests and deduplicate shard merges by ID and checksum. Test interruption,
   duplicate writers and moving pending work to another device.
2. **Berkeley state bank (P0).** Collect greedy PPO and legal uniform episodes
   on originalClassic with 1,000 turns. Stream lossless observations and
   decision/event arrays with JSONL metadata, bypassing sampling/evaluation.py's
   15-decision window. Verify ordinary pellet counts from the initial map.
   Always retain score, food, turns and win/loss/timeout. Separate execution,
   controller, simulator and continuation fields. Save full snapshots and RNG
   for replay where needed. Select unique roots by source and food stage with
   an episode cap. Report missing stages and isolate targeted roots.
3. **Shared rollout engine (P0).** Inject a backend factory into existing
   sampling rollouts, keeping eager RolloutEnv as default. Reuse hybrid PPO.
   Implement reset from root, legal mask, grouped step with all events and close.
   BerkeleyEnv.set_state reconstructs a nonterminal game. Carry remaining time
   separately and sum score deltas. Test against uninterrupted Berkeley steps,
   including heading, timers, immediate respawn, capsules, win, loss, last turn
   and immutable roots. Derive separate stable streams for execution ghosts,
   proposals, rollout ghosts, diagnostics, selection and bootstrap. Test that
   diagnostics leave real actions unchanged and replicas have independent RNG.
4. **Risk and backend comparison (P0).** For every legal action and uniform,
   stochastic PPO and greedy PPO continuation, retain individual first loss
   times and prefix returns/food through turn 30. Use horizons 1,3,5,10,15,20,30
   on common roots with enough time left. Test monotonicity and censoring.
   Compare WAM with independent Berkeley samples on a fixed subset. Report
   finite binomial intervals, calibration counts, signed bias, absolute error,
   return/food differences and action agreement. Average roots within episode,
   bootstrap episodes by source and propagate replica uncertainty on both sides.
   Export risk panels, action heatmap and calibration before costly episode runs.
5. **Frozen contrasts (P1).** Use paired Berkeley seeds and primary mean
   ordinary food fraction, alongside score, length, outcome, sample size and
   measured latency. Compare both backends for selected MC, Shooting and CEM.
   Use H=5,10,20 and B=128 plus matched work (5,256),(10,128),(20,64).
   MC uses independent continuations with R=1. Shooting uses R=1,2,4,8
   and K=B/R. For CEM divide B by iterations and R, validate elite counts.
   Preserve surviving representative groups across chunks. CEM updates its own
   proposal. Save selected sequences and independently rescore with fresh RNG,
   reporting unsupported actions explicitly. Repeat planning seeds for stability.
   Avoid crossing all factors.
6. **Mechanisms (P1).** Hold continuation and zero tail fixed for native
   versus exploration at short/long H. Remove one nonzero reward term at a
   time, including ghost bonus and turn cost. Visitation decay currently equals
   one. Check losses at turns 2 and 5 with no gains (-502 versus -505 at
   gamma=1), recompute at 0.99 and test no true-terminal bootstrap. Independently
   resample all-sampled-loss roots on both backends. Report denominators and
   counterexamples. Measure streaks, loops, STOP, reversal and maze clearance.
   For food targets fix the positional term and equalize square-root Manhattan
   weights on development data (median currently 0.0001, nearest 1). Track
   dispersion, region balance, switching and pickup intervals at matched stages.
   Preserve legacy depth-three value p*(count/56 - max(0,1-count/8)^2).
   Compare off and normalized log walk counts log(1+count)/log(1+4^L)
   at L=3,4,5 with a fixed coefficient. Test cached maps against enumeration
   allowing reversals and revisits, excluding STOP. Cross H and L for one planner.
7. **Offline outputs and P2.** Export tidy tables, PDF/SVG, PNG and indexed
   saved replays. Detect no-progress, target jumps, escapes and capsule proximity,
   waiting, approach, consumption and capture windows. Stream annotated MP4
   with GIF fallback, include timestamps and seeds, and record absent examples.
   Review candidates before interpretation. Add native MC uniform/stochastic PPO
   by zero/checkpoint critic plus greedy PPO, holding H,B,gamma fixed.
   Test plotting and replay with simulation disabled.

## Validation and cost

Smoke with 1–2 episodes and tiny roots, then a bounded pilot with real
checkpoints. Proposed development seeds 0–9, final 2000–2049 pending provenance
audit including prior 0–99 and 1000–1099. Freeze contrasts, coefficients,
root selection and hashes before final. Never select on final results.

At 40 pilot roots, 3 legal actions on average, 3 continuations and 128 samples,
allow 1,382,400 allocated transitions per backend through H=30 before early
stops. A 50-episode configuration at H=10,B=128 costs up to 64 million
allocated transitions. Estimate hours per configuration from pilot mean turns
times seconds per decision times episodes / 3600, adding startup and offline work.
No wall-time measurements yet. Benchmark fixed roots and an episode on CPU
and available CUDA, logging active work, inference throughput, peak memory,
warmup and synchronized latency. Keep Berkeley on CPU, one Torch thread per
worker, one GPU owner, grouped inference under eval and inference_mode.
Check chunk sensitivity statistically. Explicit CUDA must fail if unavailable.

## Proposed CLI contract

Run from ablation_study. Inspection reports the draft profile and nominal risk work. Campaign execution remains a template.
The campaign stage must require a frozen profile, run collection, bank selection,
risk, evaluation, summary, mining and replay in order and support resume.
Use one device example per campaign.

```bash
../.venv/bin/python scripts/study.py inspect --profile final
../.venv/bin/python scripts/study.py campaign --profile final --device cpu --workers 4 --threads 1 --output runs/final-cpu
../.venv/bin/python scripts/study.py campaign --profile final --device cuda --workers 1 --batch-size 512 --output runs/final-cuda
```

Expose individual stages, --resume, --shard i/n, merge, --backend,
--root-chunk and --replica-chunk. Validate all commands in smoke before release.

## Interface and test handoff

The CLI reads configs/{smoke,pilot,final}.json. Profiles are drafts with empty
planner lists and unset checkpoint paths. Inspection does not verify dependencies
or seed freshness yet. Stage functions in src/pacman_ablation/pipeline.py raise
NotImplementedError until implemented. Implement manifest compatibility checks
before allowing any resume writes.

Use contracts.py for in-memory records. The smoke acceptance interface expects
manifest.json, episodes.jsonl (Episode.record), zero-based Decision JSONL traces
with binary state references, roots.jsonl with matched subset flags, cumulative
risk.jsonl rows and artifacts.json with run-relative paths. See tests/test_completion.py
for field names. Full smoke includes both backends and all three planners.

```bash
../.venv/bin/python -B -m unittest discover -s tests -v
# After a complete smoke run, enable the read-only output checks
ABLATION_RUN=runs/smoke ../.venv/bin/python -B -m unittest discover -s tests -v
```

These general checks do not replace backend fixtures, RNG isolation tests,
resume/shard integration, statistical validation or visual review.

## Partial implementation

Storage now provides hardware-independent IDs, exclusive JSON publication and
manifest compatibility checks. Collection supports one CPU worker, greedy PPO
and random Berkeley episodes, full saved tensor observations and flushed decision
JSONL. Interrupted attempts stay in separate directories. Source collection
requires an explicit PPO checkpoint. State-bank selection balances food stages
within per-episode caps and reports available support. Offline summary exports
completed episodes to CSV exclusively.

Risk, planner evaluation, event instrumentation, replay and benchmarks remain
templates. Collection currently labels missing capture instrumentation, so its
records are development data and cannot satisfy full completion criteria.
Parallel writers are not supported. Observation-only roots cannot reproduce
historical RNG and are unsuitable for exact replay. CPU/CUDA scientific checks
and full smoke output acceptance remain unexecuted.
Validation executed 6 fast tests successfully with 4 artifact checks skipped.

## Current execution limitations

All stage entry points now contain executable code. This does not constitute
completion against goals.md. Risk is serial per replica, with loss-time prefixes
and private Berkeley RNG. Evaluation reuses the existing WAM-only evaluator and
does not save full planner decision traces. The Berkeley grouped adapter has
passed a two-replica step shape check only. Event mining currently flags native
turn-cost streaks and reports ghost hunting unverified. Replay renders at most
120 saved states from two source episodes as schematic GIFs. Summary curves
are explicitly exploratory root/action means, without episode bootstrap.
Merge checks manifest identity and byte collisions before copying. Benchmark
currently times only a bounded Berkeley batch.

Still required for scientific completion are capture instrumentation, reward and
value ablations, Berkeley planner integration, independent candidate reevaluation,
full provenance, task locking/atomic completion, GPU batching, calibrated intervals,
episode bootstrap, MP4/event overlays, substantive acceptance fixtures and pilot.
No full campaign or PPO collection has been run in this implementation pass.

## Foundation integration update

RecordedBerkeley now saves/restores exact game/RNG/time snapshots and records
food, capsule and capture events at agent-transition boundaries. BerkeleyBatch
provides independent replica environments and remaining-time limits. agents.py
binds existing MC/Shooting/CEM implementations to either backend without copying
algorithm code. Planner execution isolates global Torch RNG. Evaluation now
retains full decisions, observations, events and measured work for both backends.
JSON publication uses fsync plus exclusive atomic linking.

Executed nine unit tests successfully, including exact snapshot replay, remaining
time, shared Berkeley planners, root immutability, RNG preservation and a two-loss
discount/bootstrap fixture. Four scientific artifact checks remain skipped.
A three-turn Berkeley campaign with real ppo-h2 checkpoint completed every stage
after installing missing matplotlib/Pillow. Output is /tmp/ablation-integration-001.
This bounded wiring check is not a scientific pilot. Parallel simulation and
batched diagnostic risk remain unfinished, so milestone 2 is partial.
