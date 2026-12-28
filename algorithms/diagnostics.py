"""Optional analytical checks. The latency coefficients must be supplied explicitly."""

from heapq import merge
from itertools import islice
from math import fsum, isclose, isfinite, log1p

from .selection import popularity, update_counts


def reference_objective(weights, distributions, local_losses) -> float:
    """Eq. (1), evaluated at one fixed model state with finite support.

    Supply w[i], pi[i][frozenset(global_ids)] and the corresponding regularized
    loss L[i][frozenset(global_ids)]. No empirical ranking frequencies are
    substituted for the fixed reference distribution.
    """
    def check_probabilities(mapping):
        if (any(not isfinite(p) or p < 0 for p in mapping.values()) or
                not isclose(fsum(mapping.values()), 1.0, abs_tol=1e-10)):
            raise ValueError("Probabilities must be nonnegative and sum to one")

    if weights.keys() != distributions.keys() or weights.keys() != local_losses.keys():
        raise ValueError("Provide distributions and losses for the same clients")
    check_probabilities(weights)
    terms = []
    for i, pi in distributions.items():
        check_probabilities(pi)
        for subset, prob in pi.items():
            if not isinstance(subset, frozenset) or any(type(m) is not int or m < 0 for m in subset):
                raise ValueError("Use a frozenset of global expert IDs per subset")
            if prob == 0 or weights[i] == 0:
                continue
            if subset not in local_losses[i] or not isfinite(local_losses[i][subset]):
                raise ValueError("Missing or invalid local loss on the reference support")
            terms.append(weights[i] * prob * local_losses[i][subset])
    return fsum(terms)


def assignment_dynamics(prior_counts, requests) -> dict:
    """Compute the share change in Eqs. (31)-(32) before masking eligibility."""
    current = update_counts(prior_counts, requests)
    increments = [n - old for n, old in zip(current, prior_counts)]
    budget, total = sum(increments), sum(current)
    change = [(e - budget * p) / total if total else 0.0
              for e, p in zip(increments, popularity(prior_counts))]
    shares = popularity(current)
    return {"round_counts": increments, "round_assignments": budget,
            "total_assignments": total, "share_change": change,
            "selection_shares": shares, "concentration": fsum(p*p for p in shares)}


def _validate(base, alpha, beta, k):
    if not all(isfinite(x) for x in (base, alpha, beta, k)):
        raise ValueError("Latency arguments must be finite")
    if base < 0 or alpha <= 0 or beta < 0 or k < 0:
        raise ValueError("Expected base, beta and k >= 0 and alpha > 0")


def latency(base: float, alpha: float, beta: float, k: float) -> float:
    """Model completion time at a nonnegative budget (Eq. 20)."""
    _validate(base, alpha, beta, k)
    return base + alpha * k + beta * log1p(k)


def latency_derivatives(base: float, alpha: float, beta: float, k: float) -> tuple[float, float]:
    """Return first and second derivatives of the continuous extension (Eq. 21)."""
    _validate(base, alpha, beta, k)
    return alpha + beta / (1 + k), -beta / (1 + k) ** 2


def marginal_latency(base: float, alpha: float, beta: float, k: int) -> float:
    """Increment for one additional expert, avoiding subtraction of large bases (Eq. 22)."""
    _validate(base, alpha, beta, k)
    if type(k) is not int:
        raise ValueError("Expected an integer budget")
    return alpha + beta * log1p(1 / (1 + k))


def latency_savings(base: float, alpha: float, beta: float, k: int, reduced_k: int) -> tuple[float, float]:
    """Return the modeled fractional saving and its upper bound (Eq. 23)."""
    if type(k) is not int or type(reduced_k) is not int or not (k > 0 and 0 <= reduced_k <= k):
        raise ValueError("Expected integers k > 0 and 0 <= reduced_k <= k")
    initial = latency(base, alpha, beta, k)
    saving = (initial - latency(base, alpha, beta, reduced_k)) / initial
    return saving, (1 - reduced_k / k) * (1 - base / initial)


def latency_comparison(
    coefficients: dict[int, tuple[float, float, float]],
    budgets: dict[int, int],
    k_min: int,
    k_max: int,
) -> dict:
    """Compare a synchronous allocation to the optimum with the same total (Eqs. 24–28).

    Each coefficient tuple is (base, alpha, beta). The returned gap bound is
    the first upper bound in Eq. (28), which only requires integer budgets.
    """
    if not coefficients or coefficients.keys() != budgets.keys():
        raise ValueError("Expected one coefficient triple per participating client")
    if any(len(c) != 3 for c in coefficients.values()):
        raise ValueError("Expected (base, alpha, beta) for each client")
    if type(k_min) is not int or type(k_max) is not int or not 0 <= k_min <= k_max:
        raise ValueError("Expected integer limits 0 <= k_min <= k_max")
    if any(type(k) is not int or not k_min <= k <= k_max for k in budgets.values()):
        raise ValueError("Budgets must be integers within the limits")
    assigned = max(latency(*coefficients[i], k) for i, k in budgets.items())
    tau0 = max(latency(*c, k_min) for c in coefficients.values())
    tau_plus = min(
        (latency(*coefficients[i], k + 1) for i, k in budgets.items() if k < k_max),
        default=None,
    )

    # At T_i(j), client i gains one unit of capacity. Merge the sorted
    # thresholds to find the first deadline for K slots, counting ties.
    def thresholds(c):
        for j in range(k_min + 1, k_max + 1):
            yield latency(*c, j)

    extra = sum(budgets.values()) - len(budgets) * k_min
    optimum = tau0
    if tau_plus is None:  # The all-at-cap allocation is the only feasible one.
        optimum = assigned
    elif extra:
        events = merge(*(thresholds(c) for c in coefficients.values()))
        optimum = max(tau0, next(islice(events, extra - 1, extra)))
    bound = 0.0 if tau_plus is None else max(0.0, assigned - max(tau0, tau_plus))
    return {
        "assigned_latency": assigned,
        "optimal_latency": optimum,
        "gap": assigned - optimum,
        "gap_bound": bound,
        "tau0": tau0,
        "tau_plus": tau_plus,
    }


def concentration_comparison(
    prior_counts: list[int], requests: dict[int, list[int]], affinity_only: dict[int, list[int]]
) -> dict:
    """Compare two rankings at identical client budgets and history (Eqs. 42–43).

    Supply requests from the same eligible pool and affinities. Positive delta
    means lower concentration with popularity-aware ranking. The history and
    overlap terms are in the raw units of N_t squared times delta.
    """
    if requests.keys() != affinity_only.keys():
        raise ValueError("Both rankings must involve the same clients")
    current = update_counts(prior_counts, requests)
    baseline = update_counts(prior_counts, affinity_only)
    for client, chosen in requests.items():
        plain = affinity_only[client]
        if len(chosen) != len(plain) or len(set(chosen)) != len(chosen) or len(set(plain)) != len(plain):
            raise ValueError("Both rankings must select distinct experts at equal client budgets")
        if sum(prior_counts[m] for m in chosen) > sum(prior_counts[m] for m in plain):
            raise ValueError("Subsets violate the historical-share condition of Eq. (13)")
    total = sum(current)
    budget = total - sum(prior_counts)
    if not sum(prior_counts) or not budget:
        raise ValueError("Both prior assignments and current requests must be nonempty")
    history = 2 * sum(n * (b - a) for n, b, a in zip(prior_counts, baseline, current))
    overlap = sum((b - n) ** 2 - (a - n) ** 2 for n, b, a in zip(prior_counts, baseline, current))
    m = len(prior_counts)
    return {
        "concentration": sum(a * a for a in current) / total**2,
        "affinity_only_concentration": sum(b * b for b in baseline) / total**2,
        "delta": (history + overlap) / total**2,
        "history_term": history,
        "overlap_term": overlap,
        "excess_bound": budget * (m * len(requests) - budget) / (m * total**2),
    }
