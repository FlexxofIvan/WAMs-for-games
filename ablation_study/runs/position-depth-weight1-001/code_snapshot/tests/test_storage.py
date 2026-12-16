import json
from pathlib import Path
import tempfile
import unittest

from pacman_ablation.pipeline import Run
from pacman_ablation.storage import identity, prepare, publish


class Storage(unittest.TestCase):
    def test_identity_and_resume(self):
        self.assertEqual(identity(dict(a=1, b=2)), identity(dict(b=2, a=1)))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            prepare(Run({"name": "smoke"}, output, "cpu"))
            prepare(Run({"name": "smoke"}, output, "cuda", resume=True))
            before = (output / "manifest.json").read_bytes()
            with self.assertRaises(ValueError):
                prepare(Run({"name": "different"}, output, "cpu", resume=True))
            self.assertEqual(before, (output / "manifest.json").read_bytes())

    def test_publication_preserves_completed_data(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "task.json"
            publish(path, {"score": 1})
            with self.assertRaises(FileExistsError):
                publish(path, {"score": 2})
            self.assertEqual(json.loads(path.read_text()), {"score": 1})
