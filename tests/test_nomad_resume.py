import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    SPEC = importlib.util.spec_from_file_location("improve_nomad_test_module", SCRIPTS / "improve_nomad.py")
    experiment = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(experiment)


class ResumeTests(unittest.TestCase):
    def test_interrupted_resume_matches_uninterrupted_training(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory(prefix="nomad-resume-test-") as directory:
            root = Path(directory)
            features = torch.zeros(25, 2, 5, 32)
            features[..., 0] = 1
            data = dict(features=features, actions=torch.ones(25, 8, dtype=torch.long),
                        valid=torch.ones(25, 8, dtype=torch.bool), episode_ids=torch.arange(5).repeat_interleave(5),
                        metadata=dict(seed=8000, episodes=5, horizon=8))
            path = root / "data.pt"
            torch.save(data, path)
            args = SimpleNamespace(seed=19, data=path, extra_data=[], initialize=None,
                                   diffusion_steps=20, epochs=2, batch_size=8, learning_rate=0.001,
                                   resume=None, checkpoint=root / "full.pt")
            experiment.train(args)
            full = torch.load(root / "full.last.pt", weights_only=True)
            args.checkpoint = root / "resumed.pt"
            real_save = torch.save

            class Interrupted(Exception):
                pass

            def save_then_interrupt(obj, target, *positional, **keywords):
                real_save(obj, target, *positional, **keywords)
                if str(target).endswith("resumed.last.pt") and obj["epoch"] == 1:
                    raise Interrupted()

            with patch.object(experiment.torch, "save", side_effect=save_then_interrupt):
                with self.assertRaises(Interrupted):
                    experiment.train(args)
            args.resume = root / "resumed.last.pt"
            experiment.train(args)
            resumed = torch.load(root / "resumed.last.pt", weights_only=True)
            self.assertEqual(resumed["epoch"], 2)
            self.assertEqual(full["logs"], resumed["logs"])
            for category in ("model", "raw_model"):
                for key in full[category]:
                    torch.testing.assert_close(full[category][key], resumed[category][key], rtol=0, atol=0)
            torch.testing.assert_close(full["generator_state"], resumed["generator_state"], rtol=0, atol=0)
            args.batch_size = 4
            with self.assertRaisesRegex(ValueError, "Resume data, batch size"):
                experiment.train(args)
            args.batch_size = 8
            data["features"][0, 0, 0, 2] = 1
            torch.save(data, path)
            with self.assertRaisesRegex(ValueError, "Resume data, batch size"):
                experiment.train(args)
            args.extra_data = [path]
            with self.assertRaisesRegex(ValueError, "overlapping episode seeds"):
                experiment.train(args)


if __name__ == "__main__":
    unittest.main()
