"""PPO adapters and evaluation for the shared sampling planners."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
CHECKPOINT = ROOT / "checkpoints" / "ppo-h2.pt"
