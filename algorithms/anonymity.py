"""Eligibility of generalized profile classes under Eq. (19)."""

from typing import Hashable, Iterable, Mapping, Sequence


def eligible_experts(
    profiles: Sequence[Hashable],
    contributors: Mapping[int, Iterable[int]],
    threshold: int,
) -> list[int]:
    """Recompute the next eligible pool from all refreshed generalized profiles.

    Each profile is one equivalence class key. Only successful contributors in
    this round count. A previously withheld expert can rejoin through peers
    with its refreshed key. An empty result means the next round cannot start.
    """
    if type(threshold) is not int or threshold < 1:
        raise ValueError("The anonymity threshold must be a positive integer")
    by_profile: dict[Hashable, set[int]] = {}
    for m, clients in contributors.items():
        if type(m) is not int or not 0 <= m < len(profiles):
            raise ValueError("Contributor list references an unknown expert")
        by_profile.setdefault(profiles[m], set()).update(clients)
    return [
        m for m, key in enumerate(profiles)
        if len(by_profile.get(key, ())) >= threshold
    ]
