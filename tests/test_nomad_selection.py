import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/select_nomad_v2.py"
SPEC = importlib.util.spec_from_file_location("select_nomad_v2", SCRIPT)
selector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(selector)


class SelectionTests(unittest.TestCase):
    def make_result(self, root, name, score, seed=5000):
        checkpoint = root / (name + ".pt")
        checkpoint.write_bytes(name.encode())
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        result = dict(metadata=dict(eval_seed=seed, episodes=20, max_steps=500, samples=8,
                                    checkpoint=str(checkpoint), checkpoint_sha256=digest),
                      episodes=[dict(controller="v2", seed=seed+i, **{"return": score}) for i in range(20)],
                      summary=dict(v2=dict(episodes=20, mean_return=score)))
        path = root / (name + ".json")
        path.write_text(json.dumps(result))
        return path

    def test_selection_uses_development_returns_and_freezes_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            low, high = self.make_result(root, "low", 10), self.make_result(root, "high", 20)
            args = [str(SCRIPT), str(low), str(high), "--checkpoint", str(root/"best.pt"), "--selection", str(root/"selection.json")]
            with patch.object(sys, "argv", args):
                selector.main()
            self.assertEqual((root/"best.pt").read_bytes(), b"high")
            selected = json.loads((root/"selection.json").read_text())
            self.assertFalse(selected["test_outcomes_used_for_selection"])
            with patch.object(sys, "argv", args):
                with self.assertRaisesRegex(ValueError, "already exist"):
                    selector.main()

    def test_test_seeds_cannot_select_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            final = self.make_result(root, "test", 1000, seed=30000)
            args = [str(SCRIPT), str(final), "--checkpoint", str(root/"best.pt"), "--selection", str(root/"selection.json")]
            with patch.object(sys, "argv", args):
                with self.assertRaisesRegex(ValueError, "development seeds"):
                    selector.main()
            self.assertFalse((root/"best.pt").exists())

    def test_changed_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = self.make_result(root, "candidate", 20)
            (root/"candidate.pt").write_bytes(b"changed after validation")
            args = [str(SCRIPT), str(result), "--checkpoint", str(root/"best.pt"), "--selection", str(root/"selection.json")]
            with patch.object(sys, "argv", args):
                with self.assertRaisesRegex(ValueError, "changed after evaluation"):
                    selector.main()


if __name__ == "__main__":
    unittest.main()
