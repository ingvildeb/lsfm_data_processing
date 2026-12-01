"""Small operation markers and staged artifact-set publication, not lineage."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Callable, Iterator

from .artifacts import ArtifactInspection, ArtifactSet


def write_record(path: Path, payload: dict) -> None:
    """Publish a complete JSON operation record using a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def mark_in_progress(artifact: ArtifactSet) -> None:
    write_record(artifact.completion_marker, {
        "stage": artifact.stage,
        "files": [path.name for path in artifact.paths],
    })


@contextmanager
def stage_artifact(artifact: ArtifactSet) -> Iterator[ArtifactSet]:
    parent = artifact.paths[0].parent
    if any(path.parent != parent for path in artifact.paths):
        raise ValueError("a staged artifact set must share one directory")
    parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".cell_objects_", dir=parent))
    try:
        yield ArtifactSet(artifact.stage, tuple(temporary / p.name for p in artifact.paths))
    finally:
        # Only the temporary directory created above is removed, never inputs.
        shutil.rmtree(temporary)


def publish_artifact(
    staged: ArtifactSet,
    destination: ArtifactSet,
    *,
    validator: Callable[[ArtifactSet], ArtifactInspection],
    affected: tuple[ArtifactSet, ...] = (),
    before_publish: Callable[[], None] | None = None,
    after_publish: Callable[[], None] | None = None,
) -> None:
    """Validate first, mark affected stages, publish sidecar last, then validate."""
    def require_valid(artifact: ArtifactSet) -> None:
        inspection = validator(artifact)
        if not inspection.reusable:
            raise RuntimeError(
                f"post-write validation failed for {artifact.stage}: "
                + "; ".join(inspection.reasons)
            )

    require_valid(staged)
    if before_publish is not None:
        before_publish()
    for artifact in (destination, *affected):
        mark_in_progress(artifact)
    # The marker is authoritative even when an old sidecar remains present.
    order = [0] if len(staged.paths) == 1 else [0, *range(2, len(staged.paths)), 1]
    for index in order:
        os.replace(staged.paths[index], destination.paths[index])
    require_valid(destination)
    if after_publish is not None:
        after_publish()
    destination.completion_marker.unlink()
