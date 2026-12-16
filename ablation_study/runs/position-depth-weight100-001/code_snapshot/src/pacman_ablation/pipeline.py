"""Stage templates. Each stage reads completed inputs from the run directory."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Run:
    profile: dict
    output: Path
    device: str
    workers: int = 1
    threads: int = 1
    batch_size: int = 128
    root_chunk: int = 1
    replica_chunk: int = 128
    backend: str = "both"
    resume: bool = False
    shard: tuple[int, int] = (0, 1)


def collect(run: Run) -> None:
    """Stream PPO/random Berkeley episodes and full decision records."""
    from .collection import collect as execute
    execute(run)


def bank(run: Run) -> None:
    """Select unique ordinary roots by episode and food stage, separately by source."""
    from .collection import bank as execute
    execute(run)


def risk(run: Run) -> None:
    """Run each RiskTask once to its largest supported horizon, saving Samples."""
    from .experiments import risk as execute
    execute(run)


def evaluate(run: Run) -> None:
    """Evaluate frozen planner contrasts and independently rescore selected candidates."""
    from .experiments import evaluate as execute
    execute(run)


def summarize(run: Run) -> None:
    """Compute paired episode contrasts and risk panels offline from completed tasks."""
    from .artifacts import summarize as execute
    execute(run)


def mine(run: Run) -> None:
    """Index event windows, thresholds and explicit absences from saved decisions."""
    from .artifacts import mine as execute
    execute(run)


def replay(run: Run) -> None:
    """Stream annotated saved states to an encoder and publish the artifact index."""
    from .artifacts import replay as execute
    execute(run)


STAGES = (collect, bank, risk, evaluate, summarize, mine, replay)


def campaign(run: Run) -> None:
    if run.profile["name"] == "final" and not run.profile["frozen"]:
        raise ValueError("final profile requires provenance review and freeze")
    if run.output.exists() and not run.resume:
        raise FileExistsError(run.output)
    if run.shard != (0, 1):
        raise ValueError("shard individual simulation stages and merge before analysis")
    for stage in STAGES:
        stage(run)


def merge(run: Run, inputs: list[Path]) -> None:
    """Validate compatible manifests and reject conflicting task checksums."""
    from .operations import merge as execute
    execute(run, inputs)


def benchmark(run: Run) -> None:
    """Measure warmup, steady-state throughput, memory and episode latency."""
    from .operations import benchmark as execute
    execute(run)
