"""Known downstream dependency protection and recoverable, explicit archives."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import os
from pathlib import Path
from uuid import uuid4

from .paths import CanonicalLayout, canonical_subject_stem
from .publication import write_record


class DownstreamOutputPolicy(str, Enum):
    ERROR = "error"
    ARCHIVE = "archive"


@dataclass(frozen=True)
class DownstreamPlan:
    analysis_root: Path
    journal: Path
    destinations: tuple[tuple[Path, Path], ...] = ()
    conflicts: tuple[Path, ...] = ()
    resuming: bool = False

    @property
    def can_apply(self) -> bool:
        return not self.conflicts


def downstream_files(
    layout: CanonicalLayout, subject_id: str, populations: tuple[tuple[str, str], ...],
    *, scope: str = "objects",
) -> tuple[Path, ...]:
    """Resolve existing files, including partial sets, for these populations only."""
    stem = canonical_subject_stem(subject_id) + "_"
    files: set[Path] = set()
    for population, lane in populations:
        directories = (
            layout.raw_quantification_dir(population, lane).parent,
            layout.voxel_map_dir(population, lane),
            layout.colocalization_dir(population, lane),
        )
        if scope == "quantification":
            directories = (layout.raw_quantification_dir(population, lane).parent / "qc_screened",)
        elif scope != "objects":
            raise ValueError(f"unknown downstream scope: {scope}")
        for directory in directories:
            if directory.is_dir():
                for path in directory.rglob("*"):
                    if path.is_file() and any(
                        part.startswith((stem, "." + stem)) for part in path.relative_to(directory).parts
                    ):
                        _relative(layout.analysis_root, path)
                        files.add(path)
    return tuple(sorted(files))


def _relative(root: Path, path: Path) -> Path:
    # Resolve before moving: neither a journal nor a symlink may escape the root.
    return path.resolve().relative_to(root.resolve())


def plan_downstream(
    *, analysis_root: Path, subject_id: str, channel_id: str, lane: str,
    dependent_populations: tuple[tuple[str, str], ...],
    changing: bool, policy: DownstreamOutputPolicy,
    scope: str = "objects",
) -> DownstreamPlan:
    layout = CanonicalLayout(analysis_root)
    journal = layout.channel_dir(channel_id, lane) / (
        f".{canonical_subject_stem(subject_id)}_downstream_archive.json"
    )
    if scope == "quantification":
        journal = layout.raw_quantification_dir(channel_id, lane) / journal.name
    elif scope != "objects":
        raise ValueError(f"unknown downstream scope: {scope}")
    populations = ((channel_id, lane), *dependent_populations)
    existing = downstream_files(layout, subject_id, populations, scope=scope) if changing else ()
    if not changing:
        if journal.exists():
            return DownstreamPlan(analysis_root, journal, conflicts=(journal,))
        return DownstreamPlan(analysis_root, journal)
    if policy is DownstreamOutputPolicy.ERROR:
        conflicts = (*existing, *((journal,) if journal.exists() else ()))
        return DownstreamPlan(analysis_root, journal, conflicts=conflicts)
    if journal.exists():
        payload = json.loads(journal.read_text(encoding="utf-8"))
        pairs = tuple(
            (analysis_root / entry["source"], analysis_root / entry["destination"])
            for entry in payload["files"]
        )
        # Recovered inventories must still be confined to this operation's scope.
        allowed = (
            *(layout.raw_quantification_dir(p, l).parent for p, l in populations),
            *(layout.voxel_map_dir(p, l) for p, l in populations),
            *(layout.colocalization_dir(p, l) for p, l in populations),
        )
        if scope == "quantification":
            allowed = tuple(layout.raw_quantification_dir(p, l).parent / "qc_screened" for p, l in populations)
        for source, destination in pairs:
            relative = _relative(analysis_root, source)
            archive_relative = _relative(analysis_root, destination)
            if (
                not any(source.resolve().is_relative_to(root.resolve()) for root in allowed)
                or len(archive_relative.parts) < 3
                or archive_relative.parts[0] != "archived_runs"
                or Path(*archive_relative.parts[2:]) != relative
                or not any(part.startswith((canonical_subject_stem(subject_id) + "_", "." + canonical_subject_stem(subject_id) + "_"))
                           for part in relative.parts)
            ):
                raise ValueError("archive inventory is outside the affected downstream scope")
        if not pairs or len({s for s, _ in pairs}) != len(pairs) or len({d for _, d in pairs}) != len(pairs):
            raise ValueError("archive inventory is empty or contains duplicate paths")
        archives = {_relative(analysis_root, d).parts[1] for _, d in pairs}
        if len(archives) != 1:
            raise ValueError("archive inventory spans multiple archives")
        unexpected = set(existing).difference(source for source, _ in pairs)
        if unexpected:
            raise ValueError(f"new downstream files appeared during archive recovery: {sorted(unexpected)}")
        return DownstreamPlan(analysis_root, journal, pairs, resuming=True)
    prefix = "cell_quantification" if scope == "quantification" else "cell_objects"
    archive = analysis_root / "archived_runs" / f"{prefix}_{uuid4().hex}"
    pairs = tuple((path, archive / _relative(analysis_root, path)) for path in existing)
    return DownstreamPlan(analysis_root, journal, pairs)


def apply_downstream_archive(plan: DownstreamPlan) -> None:
    if not plan.can_apply:
        raise RuntimeError("downstream outputs block upstream changes")
    if not plan.destinations:
        return
    if not plan.resuming:
        if plan.journal.exists():
            raise RuntimeError("an archive operation appeared after planning; plan again")
        if any(destination.exists() for _, destination in plan.destinations):
            raise RuntimeError("archive destinations already exist; refusing to overwrite")
        first_relative = _relative(plan.analysis_root, plan.destinations[0][1])
        archive_root = plan.analysis_root / "archived_runs" / first_relative.parts[1]
        if archive_root.exists():
            raise RuntimeError("archive directory already exists; refusing to overwrite")
        payload = {"files": [
            {"source": str(_relative(plan.analysis_root, source)),
             "destination": str(_relative(plan.analysis_root, destination))}
            for source, destination in plan.destinations
        ]}
        write_record(plan.journal, payload)
    else:
        payload = json.loads(plan.journal.read_text(encoding="utf-8"))
    archive_relative = _relative(plan.analysis_root, plan.destinations[0][1])
    receipt = plan.analysis_root / "archived_runs" / archive_relative.parts[1] / "archive_inventory.json"
    if receipt.exists():
        if not plan.resuming or json.loads(receipt.read_text(encoding="utf-8")) != payload:
            raise RuntimeError("archive inventory already exists or disagrees; refusing to overwrite")
    else:
        write_record(receipt, payload)
    for source, destination in plan.destinations:
        _relative(plan.analysis_root, source)
        _relative(plan.analysis_root, destination)
        if source.exists() and not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, destination)
        elif not source.exists() and destination.is_file() and plan.resuming:
            continue
        else:
            raise RuntimeError(f"archive source/destination state is ambiguous: {source} -> {destination}")
    if not all(not source.exists() and destination.is_file()
               for source, destination in plan.destinations):
        raise RuntimeError("archive verification failed")
