"""Client rankings and server assignment counts, Eqs. (8)–(13)."""

from math import isfinite
from typing import Iterable, Mapping, Sequence


def _check_counts(counts: Sequence[int]) -> None:
    if not len(counts) or any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("Expected a nonempty vector of nonnegative integer counts")


def _expert_ids(ids: Iterable[int], size: int) -> set[int]:
    experts = set(ids)
    if any(type(m) is not int or not 0 <= m < size for m in experts):
        raise ValueError("Expert ID outside the global pool")
    return experts


def popularity(counts: Sequence[int]) -> list[float]:
    """Compute the pre-round shares over all M experts, including withheld ones."""
    _check_counts(counts)
    total = sum(counts)
    if total == 0:
        return [0.0] * len(counts)
    return [n / total for n in counts]


def update_counts(
    counts: Sequence[int], requests: Mapping[int, Iterable[int]]
) -> list[int]:
    """Return new counts, adding one per client–expert request, even on upload failure.

    Supply the entire round of requests after ranking all clients with the same
    snapshot. Input counts remain unchanged.
    """
    _check_counts(counts)
    updated = list(counts)
    for request in requests.values():
        for m in _expert_ids(request, len(counts)):
            updated[m] += 1
    return updated


def selection_scores(
    affinities: Sequence[float], shares: Sequence[float], lambda_s: float
) -> list[float]:
    """Apply Eq. (11) to the client's dataset means of raw gate logits (Eqs. 8–9).

    These are selection scores, distinct from the per-sample mixture weights.
    Using Eq. (11) directly also covers lambda_s = 0, where Eq. (12) is undefined.
    """
    if not 0 <= lambda_s <= 1:
        raise ValueError("lambda_s must be in [0, 1]")
    if not len(affinities) or len(affinities) != len(shares):
        raise ValueError("Expected one mean logit and one share per global expert")
    if any(not isfinite(a) for a in affinities) or any(not 0 <= p <= 1 for p in shares):
        raise ValueError("Mean logits must be finite and shares must lie in [0, 1]")
    return [lambda_s * a - (1 - lambda_s) * p for a, p in zip(affinities, shares)]


def select(
    affinities: Sequence[float],
    shares: Sequence[float],
    eligible: Iterable[int],
    budget: int,
    lambda_s: float,
) -> list[int]:
    """Return the best eligible global IDs, resolving ties by smaller ID."""
    scores = selection_scores(affinities, shares, lambda_s)
    candidates = _expert_ids(eligible, len(scores))
    if not candidates:
        raise ValueError("A round requires a nonempty eligible pool")
    if type(budget) is not int or not 0 <= budget <= len(candidates):
        raise ValueError("Expected a feasible integer budget after applying Eq. (6)")
    return sorted(candidates, key=lambda m: (-scores[m], m))[:budget]
