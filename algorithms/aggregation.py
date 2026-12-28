"""Server-side per-expert aggregation and optional gate reference."""

from typing import Mapping, Sequence

import torch
from torch import Tensor, nn


def _uploaders(payloads: Mapping, sizes: Mapping[int, int]) -> list[int]:
    if not isinstance(payloads, Mapping) or not isinstance(sizes, Mapping):
        raise ValueError("Expected client-indexed uploads and dataset sizes")
    for client, payload in payloads.items():
        if type(client) is not int or client < 0 or not isinstance(payload, Mapping):
            raise ValueError("Each uploader needs a nonnegative client ID and a mapping")
        if type(sizes.get(client)) is not int or sizes[client] <= 0:
            raise ValueError(f"Missing or invalid dataset size for client {client}")
    return sorted(payloads)


def _weighted_mean(
    values: Mapping[int, Tensor], sizes: Mapping[int, int], template: Tensor
) -> Tensor:
    """Accumulate in double precision using only the supplied contributors."""
    total = sum(sizes[i] for i in values)
    result = torch.zeros_like(template, dtype=torch.float64)
    for client, value in values.items():
        if (
            not isinstance(value, Tensor)
            or not value.is_floating_point()
            or value.layout != torch.strided
            or value.device != template.device
            or value.shape != template.shape
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"Malformed tensor from client {client}")
        result.add_(value.double(), alpha=sizes[client] / total)
    return result


@torch.no_grad()
def aggregate_deltas(
    heads: Sequence[nn.Linear],
    uploads: dict[int, dict[int, Tensor]],
    sizes: dict[int, int],
) -> dict[int, list[int]]:
    """Apply Eq. (18) to CPU head weights and return contributor IDs for Eq. (19).

    Callers supply only completed uploads. Requested subsets are counted
    separately, so a missing upload never enters an expert's denominator.
    """
    contributors = {m: [] for m in range(len(heads))}
    pointers = set()
    for head in heads:
        if not isinstance(head, nn.Linear) or head.weight.device.type != "cpu":
            raise ValueError("Server heads must be CPU linear classifiers")
        weight = head.weight
        if not weight.is_floating_point() or weight.data_ptr() in pointers:
            raise ValueError("Server heads must have distinct floating-point weights")
        pointers.add(weight.data_ptr())

    for client in _uploaders(uploads, sizes):
        for expert in uploads[client]:
            if type(expert) is not int or expert not in contributors:
                raise ValueError(f"Invalid expert ID {expert!r} for client {client}")
            contributors[expert].append(client)

    # Stage every update before touching the shared pool. Invalid uploads
    # must never leave the next round with a partially updated model.
    pending = {}
    for expert, clients in contributors.items():
        if not clients:
            continue
        weight = heads[expert].weight
        deltas = {i: uploads[i][expert] for i in clients}
        update = _weighted_mean(deltas, sizes, weight)
        updated = (weight.double() + update).to(weight.dtype)
        if not torch.isfinite(updated).all():
            raise ValueError(f"Non-finite updated weight for expert {expert}")
        pending[expert] = updated
    for expert, updated in pending.items():
        heads[expert].weight.copy_(updated)
    return contributors


@torch.no_grad()
def average_gates(
    gates: dict[int, dict[str, Tensor]], sizes: dict[int, int]
) -> dict[str, Tensor]:
    """Build an independent gate reference for new or infrequent clients.

    Section IV-C leaves the weighting rule open. This implementation uses
    dataset sizes over clients that returned gates, preserving local copies.
    """
    clients = _uploaders(gates, sizes)
    if not clients or not gates[clients[0]]:
        raise ValueError("Expected at least one nonempty gate state")
    first = gates[clients[0]]
    if any(gate.keys() != first.keys() for gate in gates.values()):
        raise ValueError("Gate state dictionaries must have identical keys")
    reference = {}
    for key, template in first.items():
        if not isinstance(key, str) or not isinstance(template, Tensor) or not template.is_floating_point():
            raise ValueError("Expected named floating-point gate tensors")
        values = {i: gates[i][key] for i in clients}
        result = _weighted_mean(values, sizes, template).to(template.dtype)
        if not torch.isfinite(result).all():
            raise ValueError(f"Non-finite gate reference for {key}")
        reference[key] = result
    return reference
