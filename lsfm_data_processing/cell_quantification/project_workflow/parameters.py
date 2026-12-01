"""Scientific-parameter checks; optional formal lineage is not required."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .artifacts import ArtifactInspection, ArtifactSet, ArtifactState


def scientific_parameters(parameters: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize scientific settings without writing historical file signatures."""
    if "direct_input_signatures" in parameters:
        raise ValueError("direct_input_signatures is historical metadata, not a scientific parameter")
    return json.loads(json.dumps(dict(parameters), sort_keys=True))


def validate_scientific_parameters(
    artifact: ArtifactSet,
    recorded: Mapping[str, Any] | None,
    expected: Mapping[str, Any],
) -> ArtifactInspection:
    """Check available settings; absent optional settings remain compatible.

    Old custom timestamp signatures are deliberately ignored, not migrated or
    re-signed. These checks do not establish historical artifact ancestry.
    """
    recorded = dict(recorded or {})
    for key, expected_value in scientific_parameters(expected).items():
        if key in recorded and json.loads(json.dumps(recorded[key])) != expected_value:
            return ArtifactInspection(
                artifact, ArtifactState.STALE, (f"scientific parameter {key!r} differs",),
            )
    return ArtifactInspection(artifact, ArtifactState.NO_LINEAGE,
                              ("formal input lineage is not established",))


def validate_spatial_sidecar_parameters(
    artifact: ArtifactSet, sidecar: Path, expected: Mapping[str, Any],
) -> ArtifactInspection:
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("sidecar root must be an object")
        processing = payload.get("processing")
        if processing is not None and not isinstance(processing, dict):
            raise ValueError("processing must be an object")
        parameters = None if processing is None else processing.get("parameters")
        if parameters is not None and not isinstance(parameters, dict):
            raise ValueError("processing.parameters must be an object")
    except (OSError, ValueError) as exc:
        return ArtifactInspection(artifact, ArtifactState.INVALID, (f"invalid sidecar: {exc}",))
    return validate_scientific_parameters(artifact, parameters, expected)
