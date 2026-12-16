import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pacman_ablation import pipeline


def cli(*args):
    return subprocess.run([sys.executable, ROOT / "scripts/study.py", *args],
                          capture_output=True, text=True)


class Interfaces(unittest.TestCase):
    def test_inspection(self):
        for name, count in (("smoke", 2), ("pilot", 10), ("final", 50)):
            result = cli("inspect", "--profile", name, "--backend", "wam")
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            profile = report["profile"]
            self.assertEqual(profile["episodes_per_controller"], count)
            self.assertEqual(report["stages"], ["collect", "bank", "risk", "evaluate",
                                                 "summarize", "mine", "replay"])
            self.assertEqual(report["risk_steps_per_action_upper_bound"],
                             profile["ordinary_roots"] * profile["replicas_per_action"] * 90)

    def test_guards_before_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new"
            args = ["campaign", "--output", output]
            for device in ("cpu", "cuda"):
                result = cli(*args, "--device", device, "--profile", "final")
                self.assertIn("requires provenance review", result.stderr)
            result = cli(*args, "--profile", "smoke", "--shard", "2/2")
            self.assertIn("zero-based", result.stderr)
            self.assertFalse(output.exists())

            output.mkdir()
            marker = output / "prior"
            marker.write_bytes(b"untouched")
            with self.assertRaises(FileExistsError):
                pipeline.campaign(pipeline.Run({"name": "smoke"}, output, "cpu"))
            self.assertEqual(marker.read_bytes(), b"untouched")

    def test_failure_stops_downstream_stages(self):
        calls = []

        def fail(run):
            raise RuntimeError("interrupted")

        with tempfile.TemporaryDirectory() as directory:
            run = pipeline.Run({"name": "smoke"}, Path(directory) / "run", "cpu")
            with patch.object(pipeline, "STAGES", (calls.append, fail, calls.append)):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    pipeline.campaign(run)
            self.assertEqual(calls, [run])
