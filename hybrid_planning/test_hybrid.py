"""Synthetic checkpoints exercise integration only, never performance."""

import pytest
import torch
from pacman_sampling.rewards import VisitationReward
from pacman_sampling.rollout import Config
from pacman_wam.envs.berkeley import BerkeleyEnv
from pacman_wam.ppo.models import ActorCritic
from pacman_wam.ppo.obs import encode_obs

from evaluate import PILOT, evaluate
from hybrid import PPO


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    env = BerkeleyEnv()
    try:
        state, info = env.reset(seed=42)
        other, *_ = env.step(info["action_mask"].long().argmax(-1))
        batch = {key: torch.cat([state[key], other[key]]) for key in state}
    finally:
        env.close()

    model = ActorCritic(*encode_obs(batch, True).shape[1:], 5, upscale=2, future_horizon=2)
    args = dict(ghost_features=True, upscale=2, future_actions=True, gamma=.93, reward_scale=.02)
    path = tmp_path_factory.mktemp("ppo") / "untrained.pt"
    torch.save(dict(model=model.state_dict(), args=args, global_step=0), path)
    return PPO(path), model.eval(), batch


def test_inference(example):
    ppo, model, batch = example
    mask = torch.tensor([[True, False, True, False, False], [False, True, True, True, False]])
    with torch.inference_mode():
        dist, values = model(encode_obs(batch, True), mask)
    assert ppo.gamma == .93 and not ppo.model.training
    torch.testing.assert_close(ppo.policy(batch, mask), dist.probs)
    torch.testing.assert_close(ppo.value(batch), values / .02)
    torch.testing.assert_close(ppo.greedy(batch, mask),
                               torch.nn.functional.one_hot(dist.probs.argmax(-1), 5).float())


def test_berkeley_budget(example):
    ppo, _, _ = example
    config = Config(seed=123, horizon=5, budget=8, gamma=ppo.gamma)
    for method, policy, value in PILOT:
        row = evaluate(config, 42, method, policy, value, ppo, max_steps=2)
        assert row["truncated"] and not row["loss"]
        assert row["active_transitions"] == row["allocated_transitions"] == (
            0 if method == "direct" else 8 * (2 + 1)
        )


def test_visits():
    reward = VisitationReward()
    reward.observe({"map": torch.zeros(1, 3, 2, 4), "positions": torch.tensor([[[3, 1]]])})
    assert reward.visit_counts[1, 3] == 1


@pytest.mark.parametrize("method,policy", [("shooting", "stochastic"), ("cem", "uniform")])
def test_repeated_search(example, method, policy):
    ppo, _, _ = example
    config = Config(seed=123, horizon=3, budget=8, repeats=2, gamma=ppo.gamma)
    row = evaluate(config, 42, method, policy, "critic", ppo, max_steps=3)
    assert row["allocated_transitions"] == 8 * (3 + 2 + 1)


def test_one_step_actor_unused(example):
    ppo, _, _ = example
    config = Config(seed=123, horizon=1, budget=8, gamma=ppo.gamma)
    rows = [evaluate(config, 42, "mc", policy, "critic", ppo, max_steps=8)
            for policy in ("uniform", "stochastic")]
    assert rows[0]["score"] == rows[1]["score"]
    assert all(row["allocated_transitions"] == 64 for row in rows)


def test_release_episode():
    from pathlib import Path

    path = Path(__file__).with_name("ppo-h2.pt")
    if not path.exists():
        pytest.skip("Missing release asset ppo-h2.pt")
    torch.set_num_threads(1)
    ppo = PPO(path)
    assert ppo.model.future_horizon == 2 and ppo.ghost_features
    assert ppo.provenance["global_step"] == 9994240
    env = BerkeleyEnv()
    try:
        state, info = env.reset(seed=42)
    finally:
        env.close()
    batch = {key: tensor.expand(3, *tensor.shape[1:]) for key, tensor in state.items()}
    mask = info["action_mask"].expand(3, -1)
    with torch.inference_mode():
        distribution, values = ppo.model(encode_obs(batch, True), mask)
    torch.testing.assert_close(ppo.policy(batch, mask), distribution.probs)
    torch.testing.assert_close(ppo.value(batch), values / .01)
    assert not ppo.policy(batch, mask)[~mask].any()
    config = Config(seed=101000, gamma=ppo.gamma)
    row = evaluate(config, 1000, "direct", "greedy", "zero", ppo)
    # docs/ppo-evaluation.csv, Berkeley future_gpu_01, seed 1000.
    assert (row["score"], row["length"]) == (2804, 296)
