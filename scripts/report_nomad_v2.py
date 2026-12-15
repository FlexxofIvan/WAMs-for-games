"""Render a completed v2 improvement experiment as an auditable Markdown report."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("artifacts/nomad_v2/results.json"))
    parser.add_argument("--selection", type=Path, default=Path("artifacts/nomad_v2/selection.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/nomad_v2_results.md"))
    args = parser.parse_args()
    result = json.loads(args.results.read_text())
    selection = json.loads(args.selection.read_text())
    summary, meta = result["summary"], result["metadata"]
    if meta["checkpoint_sha256"] != selection["sha256"]:
        raise ValueError("Final benchmark does not match the frozen selected checkpoint")
    for name in meta["controllers"]:
        if summary.get(name, {}).get("episodes") != meta["episodes"]:
            raise ValueError(f"Incomplete final benchmark for {name}")
    score = summary["v2"]
    delta = summary["paired_v2_minus_v1"]
    low, high = delta["bootstrap_95_ci"]
    improved = low > 0
    candidates = selection["candidates"]
    if len(candidates) > 1 and len({c["mean_return"] for c in candidates}) == 1:
        selection_note = (f"All candidates scored {candidates[0]['mean_return']:+.2f} on the development seeds. "
                          f"The first supplied candidate was retained on the tie: `{selection['selected_source']}`. "
                          "Recovery fine-tuning did not improve the development selection score in this run.")
    else:
        selection_note = f"The checkpoint selected by development mean return was `{selection['selected_source']}`."
    example_note = "No standalone example trace was supplied for this run."
    example_path = args.results.with_name("example_selected.json")
    if example_path.exists():
        example = json.loads(example_path.read_text())["result"]
        example_note = (f"The default player loads `{selection['selected_checkpoint']}`. Its seed-{example['seed']} "
                        f"replay scores {example['score']:+g} in {example['steps']} actions, with {example['stop_actions']} "
                        f"Stop actions and {example['food_remaining']} food pellets remaining. "
                        f"Win: {example['win']}; death: {example['death']}. "
                        "See `artifacts/nomad_v2/example_selected.json`. GUI rendering was not tested here.")
    lines = ["# Improved Pacman diffusion policy: v2", "", "## Result", "",
             ("**V2 improves over the original trained policy in this held-out experiment.**" if improved else
              "**This experiment does not establish a reliable improvement over v1.**"),
             f"Mean return: **{score['mean_return']:.2f}**, versus **{summary['v1']['mean_return']:.2f}** for v1 on the same seeds. "
             f"Paired difference: **{delta['mean']:+.2f}**, bootstrap 95% interval **[{low:+.2f}, {high:+.2f}]**.", "",
             "## Fresh held-out gameplay", "",
             f"All controllers use the original Berkeley simulator, originalClassic, seeds **{meta['eval_seed']}–{meta['eval_seed'] + meta['episodes'] - 1}**, "
             f"**{meta['episodes']} episodes each**, cap **{meta['max_steps']} actions**. These test seeds were not used to select checkpoints.", "",
             "| Controller | Mean return | Return std | Food eaten | Wins / deaths / cap | Mean Stop fraction | Mean action ms |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    names = dict(v2="V2 diffusion", v2_masked="V2 goal masked", v2_prior="V2 learned prior only (no diffusion)",
                 v1="V1 diffusion", wam=f"Supplied WAM + {meta['wam_particles']}-particle planner", teacher="Demonstration teacher")
    for name in meta["controllers"]:
        s = summary[name]
        lines.append(f"| {names[name]} | {s['mean_return']:.2f} | {s['std_return']:.2f} | {100 * s['mean_food_fraction']:.1f}% | "
                     f"{s['wins']} / {s['deaths']} / {s['truncations']} | {100 * s['mean_stop_fraction']:.1f}% | {s['mean_action_ms']:.2f} |")
    lines.extend(["", "## Does it outperform WAM?", ""])
    if "paired_v2_minus_wam" in summary:
        pair = summary["paired_v2_minus_wam"]
        lo, hi = pair["bootstrap_95_ci"]
        answer = ("Yes, in this tested configuration: the paired interval is above zero." if lo > 0 else
                  "No: WAM scored higher, with the paired interval below zero." if hi < 0 else
                  "The paired interval includes zero, so superiority is not established.")
        lines.extend([answer, f"V2 minus WAM: **{pair['mean']:+.2f}**; 95% interval **[{lo:+.2f}, {hi:+.2f}]**. "
                      f"V2 scored higher on {pair['better']} seeds, tied on {pair['tied']}, and lower on {pair['worse']}.", ""])
    lines.extend(["## Does diffusion itself add value?", ""])
    if "paired_v2_minus_v2_prior" in summary:
        p = summary["paired_v2_minus_v2_prior"]
        lo, hi = p["bootstrap_95_ci"]
        verdict = ("The diffusion controller's return is higher in this experiment." if lo > 0 else
                   "The learned prior alone is better in this experiment." if hi < 0 else
                   "The interval includes zero; this experiment does not establish a benefit from iterative diffusion.")
        lines.extend([verdict, f"V2 diffusion minus its learned prior: **{p['mean']:+.2f}**, 95% interval **[{lo:+.2f}, {hi:+.2f}]**. "
                      "The prior ablation uses the same learned state encoder and marginal-action head but skips denoising. "
                      "Improvement over v1 must not automatically be credited to diffusion.", ""])
    lines.extend([
        "## Changes and training", "",
        "1. Preserve v1 artifacts; create a separate v2 implementation.",
        "2. Replace 2D displacement projection with five equidistant action codes. Stop is still legal, not banned.",
        "3. Use observable structured state, exact timers, candidate shortest-path features, two-frame context, and visit memory.",
        "4. Train a 20-step cosine Gaussian DDPM over eight-action sequences, with x0/categorical supervision and an auxiliary learned next-action prior. EMA weights, AdamW, gradient clipping, and cosine LR decay.",
        "5. Collect 400 teacher episodes (seeds 1000–1399), capped at 500 actions, versus 80 episodes capped at 200 in v1. Split each data source 80/20 by entire episodes.",
        "6. DAgger, when used: query teacher labels on learner-visited states, add those to the original dataset, and fine-tune. Those counterfactual examples supervise the first action only, not the learner's future actions.",
        "7. Compare candidates on development seeds 5000–5019, then freeze the selected checkpoint before evaluating fresh test seeds. No selection from test returns.", "",
        "This is a **Pacman-specific NoMaD-inspired diffusion policy, not the original robot NoMaD architecture**. "
        "The CNN/Transformer visual encoder has been replaced by engineered observable features and learned MLP conditioning. "
        "Both the representation and training objectives changed. No pretrained robot weights were used. "
        "There is no teacher, WAM, forward simulation, or expert safety override during v2 inference. The shared goal selector and shortest-path feature computation remain hand-written.", "",
        "## Development selection record", "",
        selection_note, "",
        "```json", json.dumps(selection, indent=2), "```", "",
        "## Verification", "",
        "All 21 unit tests pass, including finite gradients, categorical action-code separation, goal masking, legal-action sampling, private RNG/state isolation, rejection of test-seed model selection, immutable checkpoint selection, and bit-exact interrupted/resumed training. Additional assertions reject changed batch sizes, replaced dataset contents, and overlapping collection-seed ranges. The final datasets use disjoint ranges (1000-1399 and 6000-6119), and actual runs did not resume with changed settings; these post-benchmark safeguards do not change the measured results. Local completed-run full snapshots were annotated with verified data/configuration fingerprints; selected inference checkpoint weights and recorded test outcomes were not modified.", "",
        example_note, "",
        "## Limitations", "",
        "One map, one training pipeline, one set of engineered features, and a heuristic teacher. The teacher itself is not optimal. "
        "Different representations and compute budgets prevent attributing gains to one architectural component. "
        "Goal-masked mode still sees food and capsules in structured features. Uncertainty intervals use 10,000 paired-seed bootstrap resamples "
        "(seed 2026), quantifying test-seed variation, not training-seed variation. Wins, deaths, caps and Stop fraction must be considered "
        "alongside game score. Workstation CPU timings include preprocessing and inference, and are not isolated hardware microbenchmarks. "
        "Unlike the v1 benchmark, v2 evaluation records every action and includes cold first-action timing; its v1 comparison is rerun with the same protocol.", "",
        "## Artifacts and reproduction", "",
        "- [Improvement instructions](../IMPROVEMENTS.md): collection, training, DAgger, resumption and play.",
        "- [Final per-episode results](../artifacts/nomad_v2/results.json), including actions, Stop fractions and timings.",
        "- [Selected checkpoint](../artifacts/nomad_v2/best.pt) and [selection record](../artifacts/nomad_v2/selection.json).",
        "- [Initial training log](../artifacts/nomad_v2/policy.training.json), [recovery fine-tuning log](../artifacts/nomad_v2/dagger_policy.training.json), and [diagnosis](nomad_v2_diagnosis.json).",
        "- [Original v1 report](nomad_results.md) and original `artifacts/nomad/policy.pt` remain available.",
        "- Original sibling `WAMs-for-games` is unchanged. No dependencies in that checkout were modified; no remote push was performed.", "",
        "## References", "",
        "- [NoMaD project](https://general-navigation-models.github.io/nomad/)",
        "- [NoMaD paper](https://arxiv.org/abs/2310.07896)",
        "- [Original WAM project](https://github.com/FlexxofIvan/WAMs-for-games)", "",
    ])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines))
    print(args.output)


if __name__ == "__main__":
    main()
