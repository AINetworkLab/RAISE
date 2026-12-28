"""Deterministic client participation and simulated resource traces.

Trace entries override one round only. Round keys are one-based and client
IDs are zero-based. A failed client still requests experts and trains, but
the server receives none of its updates. No training or sleeping happens here.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .config import Config, nonnegative, positive_int


@dataclass
class RoundPlan:
    resources: dict[int, tuple[float, float, float]]
    epochs: dict[int, int]
    delays: dict[int, float]
    failed: set[int]
    profiles_after: Optional[list[dict]] = None


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate trace key {key!r}")
        result[key] = value
    return result


def _triple(row) -> tuple[float, float, float]:
    if not isinstance(row, (list, tuple)) or len(row) != 3:
        raise ValueError("Resources must be [compute, bandwidth, memory]")
    for value in row:
        nonnegative(value, "resource")
    return tuple(map(float, row))


def _ids(values, clients: int, field: str) -> list[int]:
    if not isinstance(values, list) or any(
        type(c) is not int or c < 0 or c >= clients for c in values
    ):
        raise ValueError(f"{field} must be a list of valid client IDs")
    if len(set(values)) != len(values):
        raise ValueError(f"Duplicate client in {field}")
    return sorted(values)


def _round(cfg, base, number, entry) -> RoundPlan:
    keys = {"resources", "epochs", "delays", "failed", "participants", "profiles_after"}
    if not isinstance(entry, dict) or set(entry) - keys:
        raise ValueError(f"Invalid round entry or unknown trace fields in round {number}")

    if "participants" in entry:
        active = _ids(entry["participants"], cfg.clients, "participants")
    elif cfg.participants is None:
        active = list(range(cfg.clients))
    else:
        # A round-specific RNG lets an earlier override leave later draws intact.
        rng = random.Random(f"participants-{cfg.seed}-{number}")
        active = sorted(rng.sample(range(cfg.clients), cfg.participants))
    if not active:
        raise ValueError("Each round requires at least one participant")
    failed = set(_ids(entry.get("failed", []), cfg.clients, "failed"))
    if not failed.issubset(active):
        raise ValueError("Only participants can fail to upload")

    # Traces can include measurements for the entire fleet. The server sees
    # only participating clients when computing the resource maxima in Eq. (5).
    valid_keys = {str(c) for c in range(cfg.clients)}
    resources = {c: base[c] for c in active}
    epochs = {c: cfg.local_epochs for c in active}
    delays = {c: 0.0 for c in active}
    for key, target in (("resources", resources), ("epochs", epochs), ("delays", delays)):
        overrides = entry.get(key, {})
        if not isinstance(overrides, dict) or set(overrides) - valid_keys:
            raise ValueError(f"{key} must map valid client IDs to values")
        for client, value in overrides.items():
            if key == "resources":
                value = _triple(value)
            elif key == "epochs":
                positive_int(value, "epochs")
            else:
                nonnegative(value, "delay in seconds")
                value = float(value)
            if int(client) in target:
                target[int(client)] = value
    if any(max(column) <= 0 for column in zip(*resources.values())):
        raise ValueError("Participating resources must have positive maxima in every dimension")

    profiles = entry.get("profiles_after")
    if "profiles_after" in entry and (
        not isinstance(profiles, list) or len(profiles) != cfg.experts
        or not all(isinstance(profile, dict) for profile in profiles)
    ):
        raise ValueError("profiles_after must contain one object per global expert")
    return RoundPlan(resources, epochs, delays, failed, profiles)


def build_schedule(cfg: Config) -> list[RoundPlan]:
    """Build one plan per round with optional per-round JSON overrides.

    Without measured resources, client i has the illustrative vector
    (i+1, i+1, i+1). Delays default to zero. Participant draws are uniform
    without replacement. A trace may extend past the current run horizon.
    """
    if cfg.resources is None:
        base = [(float(c + 1),) * 3 for c in range(cfg.clients)]
    else:
        if not isinstance(cfg.resources, (list, tuple)) or len(cfg.resources) != cfg.clients:
            raise ValueError("resources must contain one triple per client")
        base = [_triple(row) for row in cfg.resources]
    trace = {}
    if cfg.trace is not None:
        raw = Path(cfg.trace).read_text(encoding="utf-8-sig")
        trace = json.loads(raw, object_pairs_hook=_unique_keys)
        if not isinstance(trace, dict):
            raise ValueError("Expected a JSON object keyed by one-based round number")
        for key in trace:
            if not key.isascii() or not key.isdecimal() or key.startswith("0"):
                raise ValueError(f"Invalid trace round {key!r}. Rounds start at 1.")
            if int(key) > cfg.rounds:
                _round(cfg, base, int(key), trace[key])  # Validate sparse future entries.
    return [_round(cfg, base, t, trace.get(str(t), {})) for t in range(1, cfg.rounds + 1)]
