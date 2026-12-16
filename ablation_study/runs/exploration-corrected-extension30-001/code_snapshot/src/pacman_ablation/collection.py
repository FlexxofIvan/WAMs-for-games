"""Incremental Berkeley source collection with separate action and ghost RNG."""
import json
import time

from .storage import identity, prepare, publish


def collect(run):
    import torch
    from .environment import RecordedBerkeley as BerkeleyEnv
    from pacman_hybrid.ppo import PPO
    from .experiments import device
    from pathlib import Path

    if run.workers != 1:
        raise ValueError("collection currently supports one CPU worker")
    torch.set_num_threads(run.threads)
    checkpoint = run.profile["ppo_checkpoint"]
    if not checkpoint:
        raise ValueError("set ppo_checkpoint before collecting PPO source episodes")
    ppo = PPO(Path(checkpoint), device=device(run))
    settings = prepare(run)
    for source in run.profile.get("source_controllers", ("ppo", "random")):
        for offset in range(run.profile["episodes_per_controller"]):
            seed = run.profile["seed_start"] + offset
            task = dict(settings=settings, checkpoint=ppo.provenance["sha256"],
                        source=source, seed=seed)
            task_id = identity(task)
            if int(task_id, 16) % run.shard[1] != run.shard[0]:
                continue
            directory = run.output / "tasks" / task_id
            if (directory / "episode.json").exists():
                continue
            # Interrupted attempts are preserved, never appended to.
            directory.mkdir(parents=True, exist_ok=True)
            attempt = 0
            while (directory / str(attempt)).exists():
                attempt += 1
            trace_dir = directory / str(attempt)
            trace_dir.mkdir()
            env = BerkeleyEnv(max_episode_steps=run.profile["turn_limit"])
            generator = torch.Generator().manual_seed(int(identity([task_id, "actions"])[:15], 16))
            try:
                state, info = env.reset(seed=seed)
                initial = int(state["map"][:, 1].sum())
                score = 0.
                latency = 0.
                with (trace_dir / "decisions.jsonl").open("x") as stream:
                    for turn in range(run.profile["turn_limit"]):
                        torch.save(state, trace_dir / f"{turn}.pt")
                        # Full snapshots use pickle and must only be loaded from trusted runs.
                        import pickle
                        with (trace_dir / f"{turn}.snapshot").open("xb") as snapshot_file:
                            pickle.dump(env.snapshot(), snapshot_file)
                        mask = info["action_mask"]
                        start = time.perf_counter()
                        if source == "ppo":
                            action = int(ppo.greedy(state, mask).argmax(-1))
                        else:
                            action = int(torch.multinomial(mask.float(), 1, generator=generator))
                        elapsed = time.perf_counter() - start
                        next_state, reward, terminated, truncated, info = env.step(action)
                        score += float(reward)
                        latency += elapsed
                        record = dict(turn=turn, state_ref=str((trace_dir / f"{turn}.pt").relative_to(run.output)),
                                      legal_mask=mask[0].tolist(), action=action,
                                      score_delta=float(reward), score=score,
                                      latency_s=elapsed, events=info["event_trace"], active_transitions=0,
                                      allocated_transitions=0)
                        stream.write(json.dumps(record) + "\n")
                        stream.flush()
                        state = next_state
                        if bool(terminated) or bool(truncated):
                            break
                torch.save(state, trace_dir / "terminal.pt")
                remaining = int(state["map"][:, 1].sum())
                publish(directory / "episode.json", dict(
                    task_id=task_id, seed=seed, controller=source, execution="berkeley",
                    initial_food=initial, remaining_food=remaining, collected_food=initial-remaining,
                    food_fraction=(initial-remaining)/initial, native_score=score,
                    turns=turn+1, outcome="win" if env._game.isWin() else
                    "loss" if env._game.isLose() else "truncation",
                    latency_s=latency, active_transitions=0, allocated_transitions=0,
                    trace_ref=str((trace_dir / "decisions.jsonl").relative_to(run.output)),
                    checkpoint=ppo.provenance, limitations=[]))
            finally:
                env.close()


def summarize(run):
    """Export completed source records without loading simulation dependencies."""
    import csv
    records = [json.loads(path.read_text()) for path in
               sorted((run.output / "tasks").glob("*/episode.json"))]
    if not records:
        raise ValueError("no completed episodes")
    output = run.output / "summaries"
    output.mkdir(exist_ok=True)
    fields = ("task_id", "controller", "seed", "food_fraction", "native_score", "turns", "outcome")
    with (output / "episodes.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def bank(run):
    """Select bounded roots, balanced across source episodes and food stages."""
    import torch

    episodes = [json.loads(path.read_text()) for path in
                sorted((run.output / "tasks").glob("*/episode.json"))]
    if not episodes:
        raise ValueError("collect episodes before selecting roots")
    selected = []
    quota = run.profile["ordinary_roots"] // 2
    for source in ("ppo", "random"):
        groups = []
        for episode in episodes:
            if episode["controller"] != source:
                continue
            candidates = {}
            seen = set()
            for decision in map(json.loads, (run.output / episode["trace_ref"]).read_text().splitlines()):
                if decision["turn"] == 0:
                    continue
                state = torch.load(run.output / decision["state_ref"], weights_only=True)
                # Same observation at multiple turns contributes only one root.
                signature = identity({key: value.tolist() for key, value in state.items()})
                if signature in seen:
                    continue
                seen.add(signature)
                food = int(state["map"][:, 1].sum())
                stage = min(3, int(4 * (1 - food / episode["initial_food"])))
                decision = dict(decision, food_stage=stage)
                candidates.setdefault(stage, []).append((decision, signature))
            for stage in candidates:
                candidates[stage].sort(key=lambda item: identity([episode["task_id"], item[1]]))
            ordered = []
            # Rotate stage priority across source episodes to avoid selecting only
            # early roots when the per-episode cap is one. Hash order within each
            # stage is fixed independently of observed risks.
            stages = sorted(candidates)
            offset = len(groups) % max(1, len(stages))
            stages = stages[offset:] + stages[:offset]
            while any(candidates.values()):
                for stage in stages:
                    if candidates[stage]:
                        ordered.append(candidates[stage].pop(0))
            groups.append((episode, ordered))
        count = 0
        cap = max(1, (quota + len(groups) - 1) // max(1, len(groups)))
        for episode, candidates in groups:
            for decision, signature in candidates[:min(cap, quota-count)]:
                selected.append(dict(root_id=identity([episode["task_id"], signature]),
                                     episode_id=episode["task_id"], source=source,
                                     state_ref=decision["state_ref"], turn=decision["turn"],
                                     remaining_steps=run.profile["turn_limit"]-decision["turn"],
                                     legal_actions=[i for i, legal in enumerate(decision["legal_mask"]) if legal],
                                     chosen_action=decision["action"], food_stage=decision["food_stage"], matched=True))
                count += 1
    if (run.output / "state_bank.json").exists():
        return
    publish(run.output / "state_bank.json", dict(roots=selected, requested=run.profile["ordinary_roots"],
                                                available=len(selected)))
