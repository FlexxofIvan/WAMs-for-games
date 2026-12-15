"""Check relocated analysis and study outputs against existing experiments."""

import json

import pytest

from pacman_hybrid import CHECKPOINT, RESULTS
from pacman_hybrid.analysis import summarize_food, summarize_scores
from pacman_hybrid.studies import read_records, run_study


def test_saved_summaries_are_unchanged():
    food = RESULTS / 'food-sweep'
    scores = RESULTS / 'trained-pilot.jsonl'
    if not food.exists() or not scores.exists():
        pytest.skip('Local experiment records are unavailable')

    saved_food = json.loads((food / 'summary.json').read_text())
    assert summarize_food(read_records(food / 'episodes.jsonl')) == saved_food

    saved_scores = read_records(RESULTS / 'pilot-summary.jsonl')
    actual = json.loads(json.dumps(summarize_scores(scores)))
    assert actual == saved_scores


def test_study_outputs_and_overwrite_protection(tmp_path):
    if not CHECKPOINT.exists():
        pytest.skip('Missing release checkpoint')

    settings = [
        ('ppo', 'direct', 'greedy', 'zero', 'native', 5, 8, 1),
        ('shooting', 'shooting', 'stochastic', 'critic', 'native', 5, 8, 2),
    ]
    output = tmp_path / 'study'
    run_study(settings, output, seeds=[42], max_steps=2)

    rows = read_records(output / 'episodes.jsonl')
    assert [row['environment_seed'] for row in rows] == [42, 42]
    assert rows[1]['allocated_transitions'] == 24
    assert json.loads((output / 'status.json').read_text()) == dict(success=True, completed=2)

    before = (output / 'episodes.jsonl').read_bytes()
    with pytest.raises(FileExistsError):
        run_study(settings, output, seeds=[42], max_steps=2)
    assert (output / 'episodes.jsonl').read_bytes() == before
