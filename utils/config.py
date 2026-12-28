"""Paper settings, explicitly provisional choices, then dataset and CLI overrides."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

from data import dataset_spec

ROOT = Path(__file__).resolve().parents[1]


def read_mapping(path: Path) -> dict:
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    obj = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return obj


def positive_int(value, name: str, minimum: int = 1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def nonnegative(value, name: str):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")


@dataclass(frozen=True)
class Config:
    dataset: str
    clients: int
    rounds: int
    local_epochs: int
    batch_size: int
    learning_rate: float
    eta_gate: Optional[float]
    eta_local: Optional[float]
    eta_expert: Optional[float]
    weight_decay: float
    backbone: str
    pretrained: bool
    beta: float
    loss_interval: int
    loss_threshold: float
    experts: int
    k_min: int
    k_max: int
    omega: list
    epsilon: float
    lambda_s: float
    anonymity_k: int
    gate_channels: list
    gate_hidden: int
    aggregate_gate: bool
    reference_after: Optional[int]
    participants: Optional[int]
    resources: Optional[list]
    trace: Optional[str]
    metadata: Optional[str]
    partition: str
    alpha: float
    partition_file: Optional[str]
    seed: int
    data_root: str
    download: bool
    device: str
    checkpoint_interval: int

    def __post_init__(self):
        dataset_spec(self.dataset)
        for name in ("clients", "rounds", "local_epochs", "batch_size", "loss_interval",
                     "experts", "anonymity_k", "gate_hidden", "checkpoint_interval"):
            positive_int(getattr(self, name), name)
        for name in ("k_min", "k_max", "seed"):
            positive_int(getattr(self, name), name, 0)
        for name in ("learning_rate", "epsilon", "alpha", "loss_threshold",
                     "weight_decay", "lambda_s", "beta"):
            nonnegative(getattr(self, name), name)
        for name in ("pretrained", "aggregate_gate", "download"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be true or false")
        for name in ("eta_gate", "eta_local", "eta_expert"):
            value = getattr(self, name)
            if value is not None:
                nonnegative(value, name)
                if value == 0:
                    raise ValueError(f"{name} must be positive or null")
        if min(self.learning_rate, self.epsilon, self.alpha) <= 0 or self.lambda_s > 1:
            raise ValueError("Require learning_rate, epsilon, alpha > 0 and 0 <= lambda_s <= 1")
        if self.k_min > self.k_max or (self.beta == 0 and self.k_min == 0):
            raise ValueError("Require k_min <= k_max and at least one global head if beta=0")
        if len(self.omega) != 3 or len(self.gate_channels) != 2:
            raise ValueError("Expected three resource weights and two gate widths")
        for x in self.omega:
            nonnegative(x, "omega")
        for x in self.gate_channels:
            positive_int(x, "gate_channels")
        if self.resources is not None and len(self.resources) != self.clients:
            raise ValueError("resources needs one triple per client")
        if self.participants is not None:
            positive_int(self.participants, "participants")
            if self.participants > self.clients:
                raise ValueError("participants exceeds clients")
        if self.anonymity_k > self.clients:
            raise ValueError("anonymity_k exceeds total clients")
        if self.reference_after is not None:
            positive_int(self.reference_after, "reference_after")
            if not self.aggregate_gate:
                raise ValueError("reference_after requires aggregate_gate")
        if self.partition not in ("iid", "dirichlet"):
            raise ValueError("partition must be iid or dirichlet")
        if self.device not in ("cpu", "cuda", "auto"):
            raise ValueError("device must be cpu, cuda or auto")
        if self.backbone not in ("resnet18", "resnet50", "mobilenet_v2", "tiny"):
            raise ValueError("Unsupported backbone")
        if self.backbone == "tiny" and self.pretrained:
            raise ValueError("tiny requires pretrained=false")


def load_config(path: str, overrides=()) -> Config:
    values = {}
    for name in ("default", "reference"):
        values.update(read_mapping(ROOT / "configs" / f"{name}.yaml"))
    values.update(read_mapping(Path(path)))
    for assignment in overrides:
        key, sep, raw = assignment.partition("=")
        if not sep or not raw:
            raise ValueError(f"Expected key=value, got {assignment!r}")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        values[key] = value
    unknown = set(values) - set(Config.__dataclass_fields__)
    if unknown or "dataset" not in values or "alpha" not in values:
        raise ValueError(f"Choose a dataset config with dataset and alpha. Unknown keys: {unknown}")
    return Config(**values)
