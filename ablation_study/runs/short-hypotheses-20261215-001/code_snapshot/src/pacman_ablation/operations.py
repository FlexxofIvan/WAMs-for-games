"""Non-destructive task merging and bounded backend timing."""
import json
import shutil
import time
from .storage import publish


def merge(run, inputs):
    manifests = [json.loads((path / "manifest.json").read_text()) for path in inputs]
    if not manifests or len({m["identity"] for m in manifests}) != 1:
        raise ValueError("incompatible input manifests")
    if run.output.exists():
        raise FileExistsError(run.output)
    # Check all collisions before creating output.
    files = {}
    for source in inputs:
        for folder in ("tasks", "risk_tasks", "evaluations"):
            for path in (source / folder).rglob("*"):
                if not path.is_file():
                    continue
                relative = path.relative_to(source)
                if relative in files and files[relative].read_bytes() != path.read_bytes():
                    raise ValueError(f"conflicting shard file {relative}")
                files[relative] = path
    publish(run.output / "manifest.json", manifests[0])
    for relative, source in files.items():
        destination = run.output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)


def benchmark(run):
    import torch
    from .backends import BerkeleyBatch
    from .experiments import device

    target = device(run)
    env = BerkeleyBatch(1, target)
    try:
        state, _ = env.envs[0].reset(seed=123)
        env.set_state(state)
        start = time.perf_counter()
        count = 0
        for _ in range(20):
            action = env._info()["action_mask"].float().argmax(-1)
            _, _, done, timeout, _ = env.step(action)
            count += 1
            if bool(done[0]) or bool(timeout[0]):
                break
        if target == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        publish(run.output / "benchmark.json", dict(backend="berkeley", device=target,
                transitions=count, seconds=elapsed, transitions_per_second=count/elapsed))
    finally:
        env.close()
