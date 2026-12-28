"""Resource-adaptive allocation, Eqs. (4)–(7)."""

from fractions import Fraction
from math import floor, isfinite
from typing import Mapping, Sequence


def _triple(values: Sequence[float]) -> tuple[Fraction, ...]:
    if len(values) != 3 or any(not isfinite(x) or x < 0 for x in values):
        raise ValueError("Expected three nonnegative finite values: compute, bandwidth, memory")
    # Preserve decimal measurements through the floor in Eq. (6). For example,
    # binary rounding of (0.6 - 0.2) / (1 - 0.2) can give a value below 0.5.
    return tuple(Fraction(str(x)) for x in values)


def allocate(
    resources: Mapping[int, Sequence[float]],
    weights: Sequence[float],
    k_min: int,
    k_max: int,
    eligible_count: int,
    epsilon: float,
) -> tuple[dict[int, float], dict[int, int]]:
    """Return capability scores and integer global expert budgets for a round.

    Resources and weights follow the order (compute, bandwidth, memory).
    The maxima and score range use only this round's participating clients.
    The local expert does not consume a slot in the returned budgets.
    """
    if not resources:
        raise ValueError("A round requires at least one participating client")
    if any(type(x) is not int for x in (k_min, k_max, eligible_count)):
        raise ValueError("Budget limits and eligible_count must be integers")
    if not 0 <= k_min <= k_max:
        raise ValueError("Expected 0 <= k_min <= k_max")
    if eligible_count <= 0:
        raise ValueError("A round requires at least one eligible global expert")
    if not isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")

    coefficients = _triple(weights)
    vectors = {client: _triple(row) for client, row in resources.items()}
    maxima = tuple(max(column) for column in zip(*vectors.values()))
    if any(value == 0 for value in maxima):
        raise ValueError("Each resource dimension needs a positive maximum")

    # Eq. (5) uses the supplied weights directly, without rescaling their sum.
    scores = {
        client: sum(w * x / top for w, x, top in zip(coefficients, row, maxima))
        for client, row in vectors.items()
    }
    low = min(scores.values())
    denominator = max(max(scores.values()) - low, Fraction(str(epsilon)))
    budgets = {}
    for client, score in scores.items():
        allocation = k_min + (k_max - k_min) * (score - low) / denominator
        budgets[client] = min(eligible_count, floor(allocation))
    return {client: float(score) for client, score in scores.items()}, budgets
