"""Bounded risk sampling and shared planner evaluation."""
import json
from pathlib import Path
import torch

from .backends import BerkeleyBatch
from .storage import identity, publish


def device(run):
    if run.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    return "cuda" if run.device == "auto" and torch.cuda.is_available() else (
        "cpu" if run.device == "auto" else run.device)


def risk(run):
    from pacman_sampling.simulator import RolloutEnv
    from pacman_hybrid.ppo import PPO

    target = device(run)
    torch.set_num_threads(run.threads)
    ppo = PPO(Path(run.profile["ppo_checkpoint"]), target)
    bank = json.loads((run.output / "state_bank.json").read_text())["roots"]
    backends = ("wam", "berkeley") if run.backend == "both" else (run.backend,)
    for root in bank:
        supported = [h for h in run.profile["horizons"] if h <= root["remaining_steps"]]
        if not supported:
            continue
        for backend in backends:
            for policy in ("uniform", "stochastic", "greedy"):
                for action in root["legal_actions"]:
                    settings = dict(root=root, backend=backend, continuation=policy, action=action,
                                    profile=run.profile, checkpoint=ppo.provenance["sha256"])
                    task_id = identity(settings)
                    if int(task_id, 16) % run.shard[1] != run.shard[0]:
                        continue
                    path = run.output / "risk_tasks" / (task_id + ".json")
                    if path.exists():
                        continue
                    import time
                    started = time.perf_counter()
                    samples = []
                    for replica in range(run.profile["replicas_per_action"]):
                        seed = int(identity([task_id, replica])[:8], 16)
                        torch.manual_seed(seed)
                        if target == "cuda":
                            torch.cuda.manual_seed_all(seed)
                        env = BerkeleyBatch(1, target, seed=seed) if backend == "berkeley" else RolloutEnv(1, target)
                        try:
                            env.reset(seed=seed)
                            state, info = env.set_state(torch.load(run.output / root["state_ref"], weights_only=True))
                            initial = int(state["map"][:, 1].sum())
                            score = 0.
                            prefixes = []
                            outcome = "horizon"
                            death = None
                            generator = torch.Generator(device=target).manual_seed(seed ^ 0x123456)
                            for step in range(1, max(supported)+1):
                                if step == 1:
                                    actions = torch.tensor([action], device=target)
                                else:
                                    mask = info["action_mask"].to(target)
                                    probabilities = mask.float() if policy == "uniform" else (
                                        ppo.greedy(state, mask) if policy == "greedy" else ppo.policy(state, mask))
                                    actions = torch.multinomial(probabilities, 1, generator=generator).flatten()
                                state, reward, terminated, truncated, info = env.step(actions)
                                score += float(reward[0])
                                food = initial - int(state["map"][:, 1].sum())
                                lost = bool(terminated[0]) and bool(state["map"][:, 1].any())
                                if lost:
                                    death = step
                                if bool(terminated[0]):
                                    outcome = "loss" if lost else "win"
                                elif bool(truncated[0]):
                                    outcome = "truncation"
                                prefixes.append(dict(native_score=score, collected_food=food))
                                if outcome != "horizon":
                                    break
                            samples.append(dict(replica=replica, seed=seed, turns=step, outcome=outcome,
                                                death_step=death, prefixes=prefixes))
                        finally:
                            env.close()
                    rows = []
                    for horizon in supported:
                        # Absorbing terminal outcomes remain observed, timeouts are censored.
                        observed = [s for s in samples if s["turns"] >= horizon or s["outcome"] in ("loss", "win")]
                        deaths = sum(s["death_step"] is not None and s["death_step"] <= horizon for s in observed)
                        n = len(observed)
                        if n:
                            rows.append(dict(source=root["source"], root_id=root["root_id"], backend=backend,
                                             continuation=policy, action=action, horizon=horizon,
                                             remaining_steps=root["remaining_steps"], samples=n,
                                             deaths=deaths, wins=sum(s["outcome"] == "win" and s["turns"] <= horizon for s in observed),
                                             truncations=0, risk=deaths/n))
                    publish(path, dict(settings=settings, samples=samples, rows=rows,
                                       wall_seconds=time.perf_counter()-started,
                                       active_transitions=sum(s["turns"] for s in samples)))


def evaluate(run):
    from pacman_hybrid.ppo import PPO
    from pacman_sampling.rollout import Config, uniform_policy, zero_value
    from .objectives import reward as make_reward, value as make_value
    from .agents import make_agent, plan
    from .environment import RecordedBerkeley
    import time

    target = device(run)
    torch.set_num_threads(run.threads)
    ppo = PPO(Path(run.profile["ppo_checkpoint"]), target)
    backends = ("wam", "berkeley") if run.backend == "both" else (run.backend,)
    for settings in run.profile["planner_configs"]:
        selected_backends = (settings["backend"],) if "backend" in settings else backends
        for backend in selected_backends:
            for offset in range(run.profile["episodes_per_controller"]):
                seed = run.profile["seed_start"] + offset
                task_id = identity([run.profile, settings, backend, seed, ppo.provenance["sha256"]])
                if int(task_id, 16) % run.shard[1] != run.shard[0]:
                    continue
                path = run.output / "evaluations" / (task_id + ".json")
                if path.exists():
                    continue
                wall_start = time.perf_counter()
                config = Config(device=target, seed=seed+100000, **settings.get("config", {}))
                policy = {"uniform": uniform_policy, "stochastic": ppo.policy, "greedy": ppo.greedy}[settings.get("policy", "uniform")]
                value = make_value(settings, ppo)
                reward_name = settings.get("reward", "native")
                if value == ppo.value and reward_name != "native":
                    raise ValueError("native critic requires native planning reward")
                agent = make_agent(settings["method"], config, backend, policy=policy,
                                   value=value, reward=make_reward(settings))
                env = RecordedBerkeley(run.profile["turn_limit"])
                directory = run.output / "evaluation_traces" / task_id
                directory.mkdir(parents=True, exist_ok=True)
                attempt = 0
                while (directory / str(attempt)).exists():
                    attempt += 1
                directory = directory / str(attempt)
                directory.mkdir()
                try:
                    state, info = env.reset(seed=seed)
                    initial = int(state["map"][:, 1].sum())
                    score = latency = 0.
                    active = allocated = captures = capsules = 0
                    with (directory / "decisions.jsonl").open("x") as stream:
                        for turn in range(run.profile["turn_limit"]):
                            torch.save(state, directory / f"{turn}.pt")
                            start = time.perf_counter()
                            action = plan(agent, state, info["action_mask"], run.profile["turn_limit"]-turn)
                            if target == "cuda":
                                torch.cuda.synchronize()
                            elapsed = time.perf_counter()-start
                            mask = info["action_mask"][0].tolist()
                            state, reward, done, timeout, info = env.step(action)
                            score += float(reward[0])
                            latency += elapsed
                            active += agent.active_transitions
                            allocated += agent.allocated_transitions
                            captures += sum(e["kind"] == "capture" for e in info["event_trace"])
                            capsules += sum(e["kind"] == "capsule" for e in info["event_trace"])
                            stream.write(json.dumps(dict(turn=turn, action=action, legal_mask=mask,
                                state_ref=str((directory / f"{turn}.pt").relative_to(run.output)),
                                score_delta=float(reward[0]), score=score, events=info["event_trace"],
                                latency_s=elapsed, active_transitions=agent.active_transitions,
                                allocated_transitions=agent.allocated_transitions))+"\n")
                            stream.flush()
                            if bool(done[0]) or bool(timeout[0]):
                                break
                    remaining = int(state["map"][:, 1].sum())
                    publish(path, dict(task_id=task_id, settings=settings, backend=backend,
                        wall_seconds=time.perf_counter()-wall_start,
                        episode=dict(controller=settings["method"], execution="berkeley", seed=seed,
                        initial_food=initial, remaining_food=remaining, collected_food=initial-remaining,
                        food_fraction=(initial-remaining)/initial, native_score=score, turns=turn+1,
                        outcome="win" if env._game.isWin() else "loss" if env._game.isLose() else "truncation",
                        capsules=capsules, captures=captures, latency_s=latency,
                        active_transitions=active, allocated_transitions=allocated,
                        trace_ref=str((directory / "decisions.jsonl").relative_to(run.output)))))
                finally:
                    agent.wam.close()
                    env.close()
