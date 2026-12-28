"""Server metadata and synchronous, immutable ranking inputs (Algorithm 1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from algorithms import allocate, eligible_experts, popularity, select, update_counts
from utils.config import Config, nonnegative, positive_int, read_mapping


def generalize(raw: dict) -> tuple:
    """Reference metadata map: a domain tag, head size and an accuracy decile.

    No private validation data is used to manufacture public accuracies. An
    optional metadata trace can supply public measurements for all M heads.
    """
    if set(raw) - {"domain", "size", "accuracy"}:
        raise ValueError("Metadata supports domain, size and optional accuracy only")
    size = raw["size"]
    positive_int(size, "profile size")
    domain = raw.get("domain", "image")
    if not isinstance(domain, str):
        raise ValueError("Expected a domain tag string")
    acc = raw.get("accuracy")
    if acc is not None:
        nonnegative(acc, "profile accuracy")
        if acc > 1:
            raise ValueError("Public accuracy must be a fraction in [0, 1]")
    return (domain, size, None if acc is None else min(9, int(acc * 10)))


def profiles_for(rows, experts: int, size: int) -> list[tuple]:
    if rows is None:
        rows = [{} for _ in range(experts)]
    if not isinstance(rows, list) or len(rows) != experts or not all(isinstance(r, dict) for r in rows):
        raise ValueError("Metadata refresh must cover every expert, including withheld ones")
    return [generalize({"size": size, **row}) for row in rows]


@dataclass(frozen=True)
class Snapshot:
    # Tuple positions are stable pseudonymous expert IDs, also gate column IDs.
    eligible: tuple[int, ...]
    shares: tuple[float, ...]
    profiles: tuple[tuple, ...]

    def choose(self, affinities: Sequence[float], budget: int, lambda_s: float) -> list[int]:
        return select(affinities, self.shares, self.eligible, budget, lambda_s)


class Registry:
    """Keep assignment counters separate from updates and distinct contributors."""

    def __init__(self, cfg: Config, head_size: int):
        self.cfg, self.head_size = cfg, head_size
        self.counts = [0] * cfg.experts
        initial = read_mapping(Path(cfg.metadata)) if cfg.metadata else {}
        if set(initial) - {"profiles", "eligible"}:
            raise ValueError("Initial metadata must contain profiles and/or eligible")
        self.profiles = profiles_for(initial.get("profiles"), cfg.experts, head_size)
        ids = initial.get("eligible", list(range(cfg.experts)))
        if not ids or any(type(i) is not int or not 0 <= i < cfg.experts for i in ids):
            raise ValueError("Initial metadata requires nonempty valid eligible IDs")
        self.eligible = sorted(set(ids))
        released = {self.profiles[i] for i in self.eligible}
        if any(p in released and i not in self.eligible for i, p in enumerate(self.profiles)):
            raise ValueError("Initial metadata must release whole profile classes")

    def prepare(self, resources):
        cfg = self.cfg
        if not self.eligible:
            raise RuntimeError("No eligible profile class. Algorithm 1 cannot start another round.")
        scores, budgets = allocate(resources, cfg.omega, cfg.k_min, cfg.k_max,
                                   len(self.eligible), cfg.epsilon)
        # Normalize before masking. No hidden expert is selectable or disclosed.
        all_shares = popularity(self.counts)
        active = set(self.eligible)
        broadcast = Snapshot(
            tuple(self.eligible),
            tuple(p if m in active else 0.0 for m, p in enumerate(all_shares)),
            tuple(self.profiles[m] for m in self.eligible),
        )
        return broadcast, scores, budgets

    def finish(self, requests, contributors, profiles_after: Optional[list[dict]]):
        # Absent external metadata changes, head sizes and tags stay fixed.
        refreshed = (list(self.profiles) if profiles_after is None else
                     profiles_for(profiles_after, self.cfg.experts, self.head_size))
        new_pool = eligible_experts(refreshed, contributors, self.cfg.anonymity_k)
        self.counts = update_counts(self.counts, requests)
        self.profiles, self.eligible = refreshed, new_pool

    def state(self):
        return {"counts": list(self.counts), "eligible": list(self.eligible),
                "profiles": list(self.profiles)}

    def restore(self, state):
        self.counts = list(state["counts"])
        self.eligible = list(state["eligible"])
        self.profiles = [tuple(x) for x in state["profiles"]]
