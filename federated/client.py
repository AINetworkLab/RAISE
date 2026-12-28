"""Client-local gate, private expert, fixed-round subset and mini-batch SGD."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from models import Gate, make_head, mix_predictions


@torch.no_grad()
def mean_affinity(gate: nn.Module, batches, device) -> list[float]:
    """Eq. (9): weight every example equally, including the final short batch."""
    gate.eval()
    total, count = None, 0
    for x, _ in batches:
        part = gate(x.to(device)).double().sum(dim=0)
        total = part if total is None else total + part
        count += x.shape[0]
    if count == 0:
        raise ValueError("An empty dataset cannot define local affinity")
    return (total / count).tolist()


def predict(x, backbone, gate, private, heads, beta):
    """One feature vector per input; the gate observes the original image."""
    features = backbone(x)
    private_output = private(features)
    logits = gate(x)[:, list(heads)]
    if heads:
        outputs = torch.stack([head(features) for head in heads.values()], dim=1)
    else:
        outputs = private_output.new_empty((x.size(0), 0, private_output.size(1)))
    return mix_predictions(logits, outputs, private_output, beta)


@dataclass
class Update:
    deltas: dict
    steps: int
    train_loss: float


class Client:
    def __init__(self, index, cfg, spec, width, train, test):
        self.index, self.cfg = index, cfg
        channels, size, classes = spec
        self.gate = Gate(channels, size, cfg.experts, cfg.gate_channels, cfg.gate_hidden)
        self.private = make_head(width, classes)
        self.train_set, self.test_set = train, test
        self.last_round, self.subset = None, []

    def batches(self, dataset, shuffle=False, round_id=0):
        # Per-client, per-round sampling is reproducible across scheduling orders.
        seed = (self.cfg.seed + round_id * self.cfg.clients + self.index) % (2**63)
        return DataLoader(dataset, batch_size=self.cfg.batch_size, shuffle=shuffle,
                          drop_last=False, generator=torch.Generator().manual_seed(seed))

    def request(self, snapshot, budget, device, round_id, reference):
        interval = self.cfg.reference_after
        if reference is not None and interval is not None:
            if self.last_round is None or round_id - self.last_round - 1 >= interval:
                self.gate.load_state_dict(reference)
        scores = mean_affinity(self.gate.to(device), self.batches(self.train_set), device)
        self.gate.cpu()
        return snapshot.choose(scores, budget, self.cfg.lambda_s)

    def train(self, heads, backbone, device, round_id, epochs):
        """Eqs. (14)-(17). The downloaded dict fixes column order for every step."""
        self.gate.to(device).train()
        self.private.to(device).train()
        start = {m: head.weight.detach().cpu().clone() for m, head in heads.items()}
        for head in heads.values():
            head.to(device).train()
        rate = self.cfg.learning_rate
        groups = [
            {"params": self.gate.parameters(), "lr": self.cfg.eta_gate or rate},
            {"params": self.private.parameters(), "lr": self.cfg.eta_local or rate},
        ]
        if heads:
            parameters = itertools.chain.from_iterable(h.parameters() for h in heads.values())
            groups.append({"params": parameters, "lr": self.cfg.eta_expert or rate})
        optimizer = torch.optim.SGD(groups, lr=rate, weight_decay=self.cfg.weight_decay)
        batches = self.batches(self.train_set, shuffle=True, round_id=round_id)
        steps, samples = 0, 0
        total = torch.zeros((), device=device)
        for _ in range(epochs):
            for x, y in batches:
                optimizer.zero_grad(set_to_none=True)
                output = predict(x.to(device), backbone, self.gate, self.private, heads, self.cfg.beta)
                loss = F.cross_entropy(output, y.to(device))
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(y)
                samples += len(y)
                steps += 1
        if not torch.isfinite(total).item():
            raise FloatingPointError(f"Nonfinite loss on client {self.index}")
        self.gate.cpu()
        self.private.cpu()
        self.last_round, self.subset = round_id, list(heads)
        deltas = {m: head.weight.detach().cpu() - start[m] for m, head in heads.items()}
        return Update(deltas, steps, total.item() / samples)

    @torch.no_grad()
    def evaluate(self, heads, backbone, device, metrics):
        self.gate.to(device).eval()
        self.private.to(device).eval()
        for head in heads.values():
            head.to(device).eval()
        for x, y in self.batches(self.test_set):
            result = predict(x.to(device), backbone, self.gate, self.private, heads, self.cfg.beta)
            loss = F.cross_entropy(result, y.to(device), reduction="sum")
            metrics.update(y.tolist(), result.argmax(dim=1).tolist(), loss.item())
        self.gate.cpu()
        self.private.cpu()

    def state(self):
        return {"gate": self.gate.state_dict(), "private": self.private.state_dict(),
                "last_round": self.last_round, "subset": self.subset}

    def restore(self, state):
        self.gate.load_state_dict(state["gate"])
        self.private.load_state_dict(state["private"])
        self.last_round, self.subset = state["last_round"], state["subset"]
