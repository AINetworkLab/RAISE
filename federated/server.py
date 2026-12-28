"""Server-side state and aggregation. No updates are applied during client training."""

from __future__ import annotations

from copy import deepcopy

from algorithms.aggregation import aggregate_deltas, average_gates
from models import make_head
from .protocol import Registry


class Server:
    def __init__(self, cfg, features, classes):
        self.heads = [make_head(features, classes) for _ in range(cfg.experts)]
        self.registry = Registry(cfg, features * classes)
        self.aggregate_gate = cfg.aggregate_gate
        self.reference = None

    def download(self, subset):
        """Clone only the requested heads. Server weights are never optimized locally."""
        return {m: deepcopy(self.heads[m]) for m in subset}

    def aggregate(self, requests, uploads, gates, sizes, profiles_after=None):
        """Apply Eq. (18), then refresh the eligibility classes in Eq. (19)."""
        for i, payload in uploads.items():
            if i not in requests or set(payload) != set(requests[i]):
                raise ValueError("Each successful client must return exactly its requested subset")
        if set(gates) != (set(uploads) if self.aggregate_gate else set()):
            raise ValueError("Gate uploads must follow the configured aggregation mode")
        # Stage the optional reference until all uploaded heads validate.
        reference = average_gates(gates, sizes) if gates else self.reference
        contributors = aggregate_deltas(self.heads, uploads, sizes)
        self.registry.finish(requests, contributors, profiles_after)
        self.reference = reference
        return contributors

    def state(self):
        return {"experts": [h.state_dict() for h in self.heads],
                "registry": self.registry.state(), "reference": self.reference}

    def restore(self, state):
        if len(state["experts"]) != len(self.heads):
            raise ValueError("Expert count changed")
        for head, saved in zip(self.heads, state["experts"]):
            head.load_state_dict(saved)
        self.registry.restore(state["registry"])
        self.reference = state["reference"]
