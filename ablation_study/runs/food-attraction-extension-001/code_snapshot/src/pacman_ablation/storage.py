"""Immutable task files and identities independent of execution hardware."""
import hashlib
import json
import os
import tempfile
from pathlib import Path


def identity(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def publish(path, record):
    """Exclusive publication prevents silently replacing previous evidence."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".partial-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(record, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        # Linking is atomic and refuses to replace an existing completed task.
        os.link(temporary, path)
    finally:
        os.unlink(temporary)



def prepare(run):
    settings = dict(schema_version=1, profile=run.profile, backend=run.backend)
    path = run.output / "manifest.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if not run.resume or saved["identity"] != identity(settings):
            raise ValueError("existing run requires compatible --resume")
    else:
        if run.output.exists() and any(run.output.iterdir()):
            raise ValueError("refusing a nonempty output without a manifest")
        publish(path, dict(identity=identity(settings), settings=settings, status="partial"))
    return settings
