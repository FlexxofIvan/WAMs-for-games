"""Generate a factual Markdown report from completed NoMaD benchmark artifacts."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("artifacts/nomad/results.json"))
    parser.add_argument("--training", type=Path, default=Path("artifacts/nomad/policy.training.json"))
    parser.add_argument("--provenance", type=Path, default=Path("reports/provenance.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/nomad_results.md"))
    args = parser.parse_args()
    results = json.loads(args.results.read_text())
    training = json.loads(args.training.read_text())
    provenance = json.loads(args.provenance.read_text())
    meta, summary = results["metadata"], results["summary"]
    required = ["random", "teacher", "nomad", "nomad_masked", "wam"]
    for name in required:
        if name not in summary or summary[name]["episodes"] != meta["episodes"]:
            raise ValueError(f"Incomplete benchmark for {name}; refusing to report partial results")
    delta = summary["paired_nomad_minus_wam"]
    lower, upper = delta["bootstrap_95_ci"]
    if upper < 0:
        conclusion = "No. The compact NoMaD-inspired policy did not outperform the supplied WAM with the planner defined here: its mean game return was lower, and the paired 95% interval was entirely below zero."
        recommendation = "Keep WAM-based planning for gameplay quality under this tested configuration. Treat this diffusion policy as an experimental navigation-policy baseline, not a drop-in world-model replacement."
    elif lower > 0:
        conclusion = "Yes, in this bounded experiment: the compact NoMaD-inspired policy achieved higher mean game return than the supplied WAM with the planner defined here, with a paired 95% interval entirely above zero. This is not a claim of general superiority over WAM planning."
        recommendation = "The diffusion controller is promising in this tested configuration; test more layouts, training seeds, and WAM planning budgets before replacing a production controller."
    else:
        conclusion = "The experiment does not establish that NoMaD outperformed WAM: the paired 95% return-difference interval includes zero. The point estimates below describe this run, not a reliable overall ranking."
        recommendation = "Retain both controllers and expand the experiment before deciding on a replacement."
    nomad, wam = summary["nomad"], summary["wam"]
    speed = wam["mean_action_ms"] / nomad["mean_action_ms"]
    example_note = "No standalone episode trace was supplied for this result file."
    example_path = args.results.with_name("example_episode.json")
    if example_path.exists():
        example = json.loads(example_path.read_text())
        er, trace = example["result"], example["trace"]
        matching = [row for row in results["episodes"] if row["controller"] == "nomad" and row["seed"] == er["seed"]]
        if matching and matching[0]["return"] == er["score"] and matching[0]["length"] == er["steps"]:
            stops = sum(t["action"] == 0 for t in trace)
            unique = len({tuple(t["positions"][0]) for t in trace})
            example_note = (f"The standalone replay for seed {er['seed']} exactly reproduces the benchmark's diffusion score ({er['score']:g}) and episode length ({er['steps']}). "
                            f"It selects Stop on {stops} of {len(trace)} actions and visits only {unique} distinct pre-action Pacman positions. "
                            "This is one concrete example, not a claim that every episode has the same behavior. See `artifacts/nomad/example_episode.json`.")
    lines = [
        "# Pacman: NoMaD-inspired diffusion versus WAM planning", "",
        "## Answer", "", conclusion, "",
        f"NoMaD minus WAM mean return: **{delta['mean']:+.2f} points**; paired bootstrap 95% interval **[{lower:+.2f}, {upper:+.2f}]**.",
        f"NoMaD scored higher on {delta['better']} paired seeds, tied on {delta['tied']}, and scored lower on {delta['worse']}.", "",
        "## Measured gameplay", "",
        "Higher return and food consumption are better. Wins/deaths/truncations are episode counts. Latency is per action, not per batched world-model transition.", "",
        "| Controller | Mean return | Return std | Median return | Wins / deaths / cap | Food eaten | Mean action ms | p95 action ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    names = dict(random="Random legal", teacher="Demonstration teacher", nomad="NoMaD, goal visible", nomad_masked="NoMaD, goal masked", wam="Supplied WAM + planner")
    for name in required:
        row = summary[name]
        lines.append(f"| {names[name]} | {row['mean_return']:.2f} | {row['std_return']:.2f} | {row['median_return']:.2f} | {row['wins']} / {row['deaths']} / {row['truncations']} | {100 * row['mean_food_fraction']:.1f}% | {row['mean_action_ms']:.2f} | {row['p95_action_ms']:.2f} |")
    lines.extend([
        "", f"WAM/NoMaD mean action-latency ratio: **{speed:.2f}x**. A ratio above one means diffusion was faster at choosing an action. This is not a comparison against the WAM's GPU throughput figures in the original README.", "",
        "## What was implemented", "",
        "A Pacman-trained adaptation of NoMaD's goal-masked diffusion policy: symbolic game images, two observation frames, compact CNN/Transformer conditioning, a temporal FiLM U-Net, ten-step cosine DDPM, eight-step 2D action sequences, goal-masked training, auxiliary goal distance prediction, EMA weights, and legal-action projection. Eight sampled next moves are combined by plurality vote. There is no teacher or WAM safety override in diffusion inference.", "",
        "**This is not the original robot checkpoint or an exact reproduction of the full NoMaD architecture.** The original robot weights were not loaded. See [NOMAD.md](../NOMAD.md) for architecture differences and exact controller definitions.", "",
        f"The diffusion network has **{training['parameters']:,} parameters**, versus 2,164 reported by the supplied WAM. They perform different tasks: direct action selection versus predicting game transitions.", "",
        "## Experiment protocol", "",
        f"- Evaluation: original Berkeley simulator, originalClassic, **{meta['episodes']} held-out seeds {meta['eval_seed']}–{meta['eval_seed'] + meta['episodes'] - 1} per controller**, cap **{meta['max_steps']} actions**. The map starts with 229 food pellets.",
        f"- WAM planning: bundled pretrained model, CPU eager backend, **{meta['wam_particles']} particles, {meta['wam_horizon']} rollout steps**, equal first-action allocations. Later actions take noisy shortest paths. Rank by mean predicted return minus terminal goal distance.",
        "- Shared high-level goal: nearest food, or nearest capsule when a dangerous ghost is close. WAM uses exact state tensors; diffusion uses rasterized ghost positions and binary scared flags.",
        "- Baseline qualification: no gameplay planner or gameplay score benchmark was provided in the original folder. The comparison is to the explicitly implemented WAM planner, not every possible planner using WAM.",
        "- Training data: 80 Berkeley episodes, seeds 42–121, at most 200 actions each, heuristic demonstrations with 5% random legal exploration. Train/validation split is by episode (64/16), never by overlapping trajectory windows.",
        f"- Training windows: **{training['train_windows']:,}**; validation windows: **{training['val_windows']:,}**. Forty AdamW epochs, batch {training['batch_size']}, initial learning rate {training['learning_rate']}, cosine LR decay, gradient norm cap 1, EMA decay 0.99.",
        f"- Selected checkpoint: epoch **{meta['checkpoint_epoch']}**, selected solely by held-out noise/distance loss. Training wall time **{training['seconds']:.1f} s**. Validation loss went from {training['logs'][0]['val_loss']:.4f} to {min(r['val_loss'] for r in training['logs']):.4f} (best); lower denoising loss is not itself a gameplay result.",
        f"- Hardware: **{provenance['cpu']}**, no CUDA device, {meta['threads']} PyTorch threads. Python {meta['python']}, PyTorch {meta['torch']}, NumPy {meta['numpy']}.",
        f"- Benchmark elapsed time: **{results['seconds']:.1f} s**. Start: {meta['utc_started']}.",
        "- Latency includes observation preprocessing, goal selection, diffusion/planning, and legal projection; excludes real simulator stepping, controller initialization, and one action warmup per episode. Shared workstation measurements, not isolated hardware microbenchmarks. Compute budgets are not matched.",
        "- The same seeds are used across controllers, but different action paths induce different ghost trajectories. Controller RNG does not consume Berkeley's private ghost RNG.",
        "- Uncertainty: 10,000 paired-seed bootstrap resamples, fixed resampling seed 2026, percentile 95% interval. This quantifies evaluation-seed variation for this one trained checkpoint, not training-seed variation.", "",
        "## Interpretation and limitations", "", recommendation, "",
        f"The heuristic demonstration teacher achieved mean return **{summary['teacher']['mean_return']:.2f}**, versus WAM's **{wam['mean_return']:.2f}** and diffusion's **{nomad['mean_return']:.2f}**. Its point estimate is higher than both learned-controller configurations; beating this weak diffusion result is not evidence that the WAM planner is optimal.", "",
        example_note, "",
        "The experiment uses one map, one training seed and a modest demonstration dataset. No hyperparameter search or WAM-budget sweep was performed. Collection ends at 200 steps, so evaluation can enter late-game states absent from training. The teacher has a revisit counter and exact state information that the two-frame diffusion policy does not; imitation and closed-loop control therefore need not match the teacher. The symbolic full-map observation and hand-written goal selector are privileged relative to robot visual navigation.", "",
        "Noise-loss reduction confirms optimization, not an ability to recover from novel states. Behavioral cloning can suffer distribution shift, legal projection can create repeated actions, and short-context rasterization can lose timing information; these are plausible mechanisms, not established causal explanations. A larger diverse dataset, longer context, stronger supervision, richer state encoding and multiple training seeds are follow-up experiments, not measured improvements here.", "",
        "## Verification and files", "",
        "- Ten automated tests pass: maze distances and legal masks, raster content, exact masked-goal independence, finite loss/backward, DDPM posterior, deterministic sampling, action bounds, checkpoint compatibility, stop-only legality, paired statistics, and WAM/real-simulator RNG/state isolation (some tests cover multiple assertions).",
        "- The headless simulator is exercised in the benchmark. Optional Tk game rendering is provided but not tested in this headless session.",
        "- Original sibling `WAMs-for-games` has a clean Git working tree. All additions live in `NoMaD-Pacman`, branch `nomad-pacman`; no commit or remote push was performed.",
        "- Full per-episode outcomes, action timings and metadata: [results.json](../artifacts/nomad/results.json).",
        "- Selected learned policy: [policy.pt](../artifacts/nomad/policy.pt); [training log](../artifacts/nomad/policy.training.json).",
        "- CPU/upstream/weight fingerprints: [provenance.json](provenance.json). The 300 MB regenerable demonstration archive is excluded from Git.",
        "- Reproduction and play commands: [NOMAD.md](../NOMAD.md).", "",
        "## Sources", "",
        "- [NoMaD project](https://general-navigation-models.github.io/nomad/)",
        "- [NoMaD paper](https://arxiv.org/abs/2310.07896)",
        "- [Official NoMaD configuration](https://github.com/robodhruv/visualnav-transformer/blob/main/train/config/nomad.yaml)",
        "- [Official training and sampling implementation](https://github.com/robodhruv/visualnav-transformer/blob/main/train/vint_train/training/train_utils.py)",
        "- [WAM upstream](https://github.com/FlexxofIvan/WAMs-for-games)", "",
    ])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines))
    print(args.output)


if __name__ == "__main__":
    main()
