"""Add PPO-source trajectories to the WAM death-risk plot."""
import csv
import json
import shutil
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.extend(str(ROOT.parent / folder) for folder in ("src", "sampling/src", "hybrid_planning/src"))
from pacman_ablation.environment import RecordedBerkeley
from pacman_ablation.experiments import risk
from pacman_ablation.pipeline import Run
from pacman_ablation.storage import identity, publish


def collect_roots(profile, output, count, first_seed):
    import torch
    from pacman_hybrid.ppo import PPO

    torch.set_num_threads(1)
    ppo = PPO(Path(profile["ppo_checkpoint"]), "cpu")
    roots = []
    episodes = []
    (output / "states").mkdir(parents=True, exist_ok=True)
    for offset in range(count):
        seed = first_seed + offset
        env = RecordedBerkeley(profile["turn_limit"])
        episode_dir = output / "source_trajectories" / str(seed)
        episode_dir.mkdir(parents=True)
        trace_path = episode_dir / "trajectory.jsonl"
        candidates = {}
        score = 0.
        try:
            state, info = env.reset(seed=seed)
            initial_food = int(state["map"][:, 1].sum())
            with trace_path.open("x") as stream:
                for turn in range(profile["turn_limit"]):
                    food = int(state["map"][:, 1].sum())
                    stage = min(3, int(4 * (1 - food / initial_food)))
                    mask = info["action_mask"]
                    action = int(ppo.greedy(state, mask).argmax(-1))
                    if turn > 0 and stage not in candidates:
                        candidates[stage] = (state, mask[0].tolist(), action, turn)
                    next_state, reward, terminated, truncated, info = env.step(action)
                    score += float(reward[0])
                    stream.write(json.dumps(dict(turn=turn, action=action, legal_mask=mask[0].tolist(),
                                                 score_delta=float(reward[0]), score=score,
                                                 food_remaining=int(next_state["map"][:, 1].sum()),
                                                 events=info["event_trace"])) + "\n")
                    state = next_state
                    if bool(terminated[0]) or bool(truncated[0]):
                        break
            target_stage = offset % 4
            selected_stage = target_stage if target_stage in candidates else min(candidates, key=lambda x: abs(x-target_stage))
            root_state, legal_mask, action, root_turn = candidates[selected_stage]
            root_id = identity(["ppo-extension", seed, ppo.provenance["sha256"], selected_stage, root_turn])
            state_ref = Path("states") / f"{root_id}.pt"
            torch.save(root_state, output / state_ref)
            roots.append(dict(root_id=root_id, episode_id=identity(["ppo-source", seed, ppo.provenance["sha256"]]),
                              source="ppo", state_ref=str(state_ref), turn=root_turn,
                              remaining_steps=profile["turn_limit"]-root_turn,
                              legal_actions=[i for i, legal in enumerate(legal_mask) if legal],
                              chosen_action=action, food_stage=selected_stage, matched=True,
                              source_seed=seed))
            remaining = int(state["map"][:, 1].sum())
            episodes.append(dict(seed=seed, source="ppo", turns=turn+1, initial_food=initial_food,
                                  remaining_food=remaining, food_fraction=(initial_food-remaining)/initial_food,
                                  native_score=score, outcome="win" if env._game.isWin() else
                                  "loss" if env._game.isLose() else "truncation",
                                  root_id=root_id, target_food_stage=target_stage, selected_food_stage=selected_stage,
                                  trace_ref=str(trace_path.relative_to(output))))
        finally:
            env.close()
    return roots, episodes, ppo.provenance


def load_chosen_rows(data):
    roots = json.loads((data / "state_bank.json").read_text())["roots"]
    chosen = {(root["root_id"], root["chosen_action"]) for root in roots}
    tasks = [json.loads(path.read_text()) for path in sorted((data / "risk_tasks").glob("*.json"))]
    rows = [row for task in tasks for row in task["rows"]
            if (row["root_id"], row["action"]) in chosen]
    return roots, rows


def write_plot(old_data, new_data, output, old_output, profile, samples):
    old_roots, old_rows = load_chosen_rows(old_data)
    new_roots, new_rows = load_chosen_rows(new_data)
    roots = old_roots + new_roots
    rows = old_rows + new_rows
    expected = len(roots) * len(profile["horizons"]) * 3
    assert len(rows) == expected, (len(rows), expected)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(4141)
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True)
    stats = []
    fig, ax = plt.subplots(figsize=(7.5, 5))
    colors = {"uniform": "#2878b5", "stochastic": "#e68a2e", "greedy": "#38834a"}
    for policy, color in colors.items():
        by_root = {root["root_id"]: {} for root in roots}
        for row in rows:
            if row["continuation"] == policy:
                by_root[row["root_id"]][row["horizon"]] = row["risk"]
        curves = np.array([[by_root[root["root_id"]][h] for h in profile["horizons"]] for root in roots])
        mean = curves.mean(axis=0)
        draws = rng.integers(len(curves), size=(5000, len(curves)))
        low, high = np.quantile(curves[draws].mean(axis=1), [.025, .975], axis=0)
        ax.plot(profile["horizons"], mean, marker="o", color=color, label=policy)
        ax.fill_between(profile["horizons"], low, high, color=color, alpha=.16)
        for horizon, estimate, lo, hi in zip(profile["horizons"], mean, low, high):
            stats.append(dict(backend="wam", continuation=policy, horizon=horizon,
                              death_probability=estimate, episode_bootstrap_low=lo,
                              episode_bootstrap_high=hi, roots=len(roots), samples_per_action=samples))
    ax.set(xlabel="Planning horizon (turns)", ylabel="Estimated death probability",
           ylim=(-.02, 1.02), title="PPO source roots · WAM · pooled 30 trajectories")
    ax.grid(alpha=.2)
    ax.legend(title="Continuation policy")
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(figure_dir / f"risk_horizon_ppo_wam_30.{suffix}", bbox_inches="tight")
    plt.close(fig)
    with (figure_dir / "risk_horizon_statistics.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=stats[0].keys())
        writer.writeheader()
        writer.writerows(stats)
    with (figure_dir / "risk_rows.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (figure_dir / "roots.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(root.keys() for root in roots))))
        writer.writeheader()
        writer.writerows(roots)
    publish(output / "provenance.json", dict(status="complete", prior_run=str(old_output),
                                               prior_roots=len(old_roots), added_roots=len(new_roots),
                                               total_roots=len(roots), samples_per_action=samples,
                                               backend="wam", source_controller="ppo",
                                               action="PPO source-selected action",
                                               continuation_policies=list(colors),
                                               intervals="95% episode-bootstrap over distinct source trajectories",
                                               zeros_included=True))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--source-profile", type=Path, required=True,
                        help="Profile with the original layout, limit and PPO checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=70)
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--reuse-sources", type=Path,
                        help="Reuse already-collected PPO source trajectories and saved roots")
    args = parser.parse_args()
    previous = args.previous.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    base_profile = json.loads(args.source_profile.read_text())
    profile = dict(base_profile, name="risk_ppo_wam_extension", seed_start=args.seed_start,
                   episodes_per_controller=args.count, ordinary_roots=args.count,
                   replicas_per_action=args.samples, backend="wam", job_kind="risk")
    data = output / "data"
    data.mkdir(parents=True)
    (output / "previous_run").symlink_to(previous, target_is_directory=True)
    publish(output / "profile.json", profile)
    publish(output / "started.json", dict(status="running", new_trajectories=args.count,
                                            seeds=list(range(args.seed_start, args.seed_start+args.count)),
                                            backend="wam", samples_per_action=args.samples))
    shutil.copyfile(__file__, output / Path(__file__).name)
    try:
        if args.reuse_sources:
            reused = args.reuse_sources.resolve() / "data"
            source_roots = json.loads((reused / "state_bank.json").read_text())["roots"]
            source_episodes = json.loads((reused / "source_episodes.json").read_text())
            roots = []
            for original in source_roots:
                target = Path("states") / Path(original["state_ref"]).name
                (data / target).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(reused / original["state_ref"], data / target)
                roots.append(dict(original, state_ref=str(target),
                                  legal_actions=[original["chosen_action"]]))
            episodes = source_episodes["episodes"]
            checkpoint = source_episodes["checkpoint"]
            if len(roots) != args.count or len(episodes) != args.count:
                raise ValueError("reused source trajectory count does not match --count")
        else:
            roots, episodes, checkpoint = collect_roots(profile, data, args.count, args.seed_start)
        publish(data / "state_bank.json", dict(roots=roots, requested=len(roots), available=len(roots)))
        publish(data / "source_episodes.json", dict(episodes=episodes, checkpoint=checkpoint))
        risk(Run(profile, data, "cpu", threads=1, backend="wam"))
        write_plot(previous / "data", data, output, previous.parent, profile, args.samples)
    except BaseException:
        publish(output / "failure.json", dict(status="failed", traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
