"""Stable fingerprints for experiment protocol metadata."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


def _canonical(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value.as_posix())
    if isinstance(value, Mapping):
        return {str(key): _canonical(value[key]) for key in sorted(value)}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, set):
        return [_canonical(item) for item in sorted(value)]
    return value


def canonical_json(config: Mapping[str, Any]) -> str:
    """Return a deterministic JSON representation for protocol metadata."""
    return json.dumps(
        _canonical(config),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def fingerprint_config(config: Mapping[str, Any]) -> str:
    """Return a SHA-256 fingerprint for a protocol metadata mapping."""
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()


def attach_fingerprints(
    protocol_config: Mapping[str, Any],
    *,
    run_id: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Build stored protocol fields for a result JSON or checkpoint."""
    protocol = dict(_canonical(protocol_config))
    payload: dict[str, Any] = {
        "protocol_config": protocol,
        "protocol_fingerprint": fingerprint_config(protocol),
    }
    if run_id is not None or seed is not None:
        run_config = dict(protocol)
        if run_id is not None:
            run_config["run_id"] = run_id
        if seed is not None:
            run_config["seed"] = seed
        payload["run_fingerprint"] = fingerprint_config(run_config)
    return payload


def require_matching_protocol(
    existing: Mapping[str, Any],
    expected_fingerprint: str,
    *,
    context: str,
) -> None:
    """Reject a resume/skip operation when the stored protocol differs."""
    actual = existing.get("protocol_fingerprint")
    if actual is None:
        raise ValueError(
            f"{context} has no protocol_fingerprint; rerun without --resume "
            "or regenerate this artifact with the current trainer."
        )
    if actual != expected_fingerprint:
        raise ValueError(
            f"{context} protocol mismatch: expected {expected_fingerprint}, got {actual}. "
            "Use a clean save directory or rerun with matching arguments."
        )
