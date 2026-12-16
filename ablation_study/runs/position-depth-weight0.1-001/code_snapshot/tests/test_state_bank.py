"""Check representative root allocation without depending on planner outcomes."""
import json
from pathlib import Path
import tempfile
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import unittest

import torch
from pacman_ablation.collection import bank
from pacman_ablation.pipeline import Run


class StateBank(unittest.TestCase):
    def test_rotated_stages_and_source_support(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for source in ("ppo", "random"):
                for episode in range(2):
                    task = f"{source}{episode}"
                    path = output / "tasks" / task
                    path.mkdir(parents=True)
                    decisions = []
                    remaining = (4, 3, 2, 1) if source == "ppo" else (4, 4)
                    for turn, count in enumerate(remaining, 1):
                        maps = torch.zeros(1, 3, 2, 2)
                        maps[0, 1].view(-1)[:count] = 1
                        state = dict(map=maps, positions=torch.tensor([[[turn, 0]]]))
                        ref = path / f"{turn}.pt"
                        torch.save(state, ref)
                        decisions.append(dict(turn=turn, state_ref=str(ref.relative_to(output)),
                                              action=0, legal_mask=[True]))
                    trace = path / "trace.jsonl"
                    trace.write_text("".join(json.dumps(row)+"\n" for row in decisions))
                    (path / "episode.json").write_text(json.dumps(dict(
                        task_id=task, controller=source, initial_food=4,
                        trace_ref=str(trace.relative_to(output)))))
            run = Run(dict(ordinary_roots=4, turn_limit=1000), output, "cpu")
            bank(run)
            records = json.loads((output / "state_bank.json").read_text())["roots"]
            self.assertEqual(len(records), 4)
            self.assertEqual([r["food_stage"] for r in records if r["source"] == "ppo"], [0, 1])
            self.assertEqual({r["food_stage"] for r in records if r["source"] == "random"}, {0})
