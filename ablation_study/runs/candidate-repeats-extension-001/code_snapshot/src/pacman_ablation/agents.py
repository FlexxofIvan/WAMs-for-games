"""Bind the existing planning algorithms to a selected rollout backend."""
from dataclasses import replace
import torch
from pacman_sampling.planners import PLANNERS, Planner
from pacman_sampling.rollout import uniform_policy, zero_value
from pacman_sampling.simulator import RolloutEnv
from .backends import BerkeleyBatch


def make_agent(method, config, backend, *, policy=uniform_policy, value=zero_value, reward=None):
    if config.budget < 5 or config.repeats < 1:
        raise ValueError("budget must cover legal first actions")
    rows = config.budget // config.iterations if method == "cem" else config.budget
    if config.budget % (config.iterations if method == "cem" else 1) or rows % config.repeats:
        raise ValueError("budget must preserve complete candidate/repeat groups")
    if method == "mc":
        config = replace(config, repeats=1)
    agent = PLANNERS[method].__new__(PLANNERS[method])
    Planner.__init__(agent, config, policy, value, reward)
    if backend == "berkeley":
        agent.wam = BerkeleyBatch(rows, config.device, seed=config.seed)
    elif backend == "wam":
        agent.wam = RolloutEnv(rows, config.device, track_events=reward is not None)
    else:
        raise ValueError(backend)
    agent.wam.reset(seed=config.seed)
    return agent


def plan(agent, state, mask, remaining_steps):
    """Keep global simulator RNG separate from execution and unrelated Torch calls."""
    if isinstance(agent.wam, BerkeleyBatch):
        agent.wam.remaining_steps = remaining_steps
    devices = [torch.device(agent.config.device).index or 0] if torch.device(agent.config.device).type == "cuda" else []
    if not hasattr(agent, "_rng_state"):
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(agent.config.seed)
            agent._rng_state = torch.get_rng_state()
            agent._cuda_state = torch.cuda.get_rng_state() if devices else None
    with torch.random.fork_rng(devices=devices):
        torch.set_rng_state(agent._rng_state)
        if devices:
            torch.cuda.set_rng_state(agent._cuda_state)
        action = agent.plan(state, mask, remaining_steps=remaining_steps)
        agent._rng_state = torch.get_rng_state()
        if devices:
            agent._cuda_state = torch.cuda.get_rng_state()
    return action
