"""Client-local train/test splits and portable, explicit index maps.

The paper specifies two levels of data heterogeneity. The optional Dirichlet
sampler here is an implementation choice. Load an explicit map to replay a
known split, independent of the sampler or random seed.
"""

from __future__ import annotations

import json
import math
import operator
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable


ClientMap = dict[int, list[int]]


def _group(labels: Iterable[int]) -> dict[int, list[int]]:
    if hasattr(labels, "tolist"):
        labels = labels.tolist()
    groups = defaultdict(list)
    for index, label in enumerate(labels):
        groups[operator.index(label)].append(index)
    return groups


def _dirichlet(clients: int, alpha: float, rng: random.Random) -> list[float]:
    """Sample symmetric Dirichlet proportions using independent Gamma draws."""
    if alpha >= 1e32:
        # Relative fluctuations (1 / sqrt(alpha)) fall below double precision.
        return [1.0 / clients] * clients
    if alpha < 1:
        # Gamma(a) = Gamma(a+1) * U**(1/a). Rescaling the uniform factors
        # before exponentiation keeps at least one positive for very small a.
        logs = [math.log1p(-rng.random()) for _ in range(clients)]
        largest = max(logs)
        weights = [
            rng.gammavariate(alpha + 1.0, 1.0) * math.exp((x - largest) / alpha)
            for x in logs
        ]
    else:
        weights = [rng.gammavariate(alpha, 1.0) for _ in range(clients)]
    total = math.fsum(weights)
    return [w / total for w in weights]


def _assign(indices, fractions, tie_order, result, rng):
    """Round class quotas by largest remainder, preserving the class total."""
    rng.shuffle(indices)
    quotas = [p * len(indices) for p in fractions]
    sizes = [math.floor(q) for q in quotas]
    order = sorted(tie_order, key=lambda c: quotas[c] - sizes[c], reverse=True)
    for c in order[: len(indices) - sum(sizes)]:
        sizes[c] += 1

    start = 0
    for c, size in enumerate(sizes):
        result[c].extend(indices[start : start + size])
        start += size


def _finish(parts: ClientMap, rng: random.Random) -> None:
    # Concentrated draws and integer rounding may leave clients empty. Move
    # exactly one sample per empty client from the current largest client.
    for samples in parts.values():
        if not samples:
            donor = max(parts.values(), key=len)
            samples.append(donor.pop(rng.randrange(len(donor))))
    for samples in parts.values():
        rng.shuffle(samples)


def partition(train_labels, test_labels, clients: int, strategy: str, alpha: float,
              seed: int) -> tuple[ClientMap, ClientMap]:
    """Return a partition of each dataset indexed by client IDs 0,...,N-1.

    For each label, both splits share a single client proportion vector and
    tie order. Realized ratios may differ after integer rounding and nonempty
    repair. IID uses equal per-class quotas. Dirichlet uses concentration
    alpha for every client. Each input index is assigned exactly once.
    """
    if type(clients) is not int or clients < 1:
        raise ValueError("clients must be a positive integer")
    if strategy not in ("iid", "dirichlet"):
        raise ValueError("strategy must be 'iid' or 'dirichlet'")
    if strategy == "dirichlet" and (not math.isfinite(alpha) or alpha <= 0):
        raise ValueError("Dirichlet alpha must be finite and positive")

    train, test = _group(train_labels), _group(test_labels)
    if any(sum(map(len, groups.values())) < clients for groups in (train, test)):
        raise ValueError("Each split must have at least one sample per client")
    train_parts = {c: [] for c in range(clients)}
    test_parts = {c: [] for c in range(clients)}
    # Independent RNGs keep a change in test set size from changing training.
    rng = random.Random(seed)
    train_rng = random.Random(rng.getrandbits(64))
    test_rng = random.Random(rng.getrandbits(64))
    repair_seed = rng.getrandbits(64)
    for label in sorted(train) + sorted(set(test) - set(train)):
        fractions = (
            [1.0 / clients] * clients
            if strategy == "iid" else _dirichlet(clients, alpha, rng)
        )
        tie_order = list(range(clients))
        rng.shuffle(tie_order)
        _assign(train.get(label, []), fractions, tie_order, train_parts, train_rng)
        _assign(test.get(label, []), fractions, tie_order, test_parts, test_rng)
    # Matched repair draws keep class counts identical for equally sized
    # class splits, even when assigning one sample to a previously empty node.
    _finish(train_parts, random.Random(repair_seed))
    _finish(test_parts, random.Random(repair_seed))
    return train_parts, test_parts


def _validate(parts: ClientMap, size: int, clients: int, split: str) -> None:
    if type(clients) is not int or clients < 1 or set(parts) != set(range(clients)):
        raise ValueError(f"{split} requires one entry per client, numbered from 0")
    if type(size) is not int or size < clients:
        raise ValueError(f"Invalid {split} dataset size")
    seen = bytearray(size)
    for client, indices in parts.items():
        if type(client) is not int or not isinstance(indices, list) or not indices:
            raise ValueError(f"Expected a nonempty list for {split} client {client}")
        for idx in indices:
            if type(idx) is not int or not 0 <= idx < size or seen[idx]:
                raise ValueError(f"Invalid or duplicate {split} index {idx!r}")
            seen[idx] = 1
    if 0 in seen:
        raise ValueError(f"Partition does not cover the full {split} dataset")


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate partition key {key!r}")
        result[key] = value
    return result


def load_partition(path, train_size: int, test_size: int, clients: int) -> tuple[ClientMap, ClientMap]:
    """Read and validate JSON with 'train' and 'test' objects keyed by client ID."""
    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_keys)
    if not isinstance(doc, dict) or set(doc) != {"train", "test"}:
        raise ValueError("Expected one 'train' and one 'test' partition")

    def read(split, size):
        mapping = doc[split]
        if not isinstance(mapping, dict) or set(mapping) != {str(i) for i in range(clients)}:
            raise ValueError(f"Invalid {split} client IDs")
        parts = {i: mapping[str(i)] for i in range(clients)}
        _validate(parts, size, clients, split)
        return parts

    return read("train", train_size), read("test", test_size)


def save_partition(path, train_parts: ClientMap, test_parts: ClientMap) -> None:
    """Persist client indices in their local order for a later run."""
    doc = {"train": train_parts, "test": test_parts}
    for name, parts in doc.items():
        _validate(parts, sum(map(len, parts.values())), len(train_parts), name)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, sort_keys=True) + "\n", encoding="utf-8")
