"""Synchronous single-process simulator for Algorithm 1.

A server and persistent clients hold separate state on CPU. One active client
uses the requested device at a time. The server model stays fixed until every
participant has completed local training, including simulated upload failures.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch.utils.data import Subset

from algorithms.diagnostics import assignment_dynamics
from data import dataset_spec, load_data, load_partition, partition, save_partition
from models import build_backbone
from utils.config import Config
from utils.logger import write_history, write_json
from utils.metrics import ClassificationMetrics, summarize
from utils.resources import build_schedule
from utils.seed import seed_everything
from .client import Client
from .protocol import profiles_for
from .server import Server


def _device(name):
    cuda = torch.cuda.is_available()
    if name == "cuda" and not cuda:
        raise RuntimeError("CUDA is unavailable in this PyTorch environment. Use --device cpu.")
    if name == "auto":
        return torch.device("cuda" if cuda else "cpu")
    return torch.device(name)


def _load_checkpoint(path):
    # Older PyTorch versions have no weights_only. Only open your own files.
    kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = True
    return torch.load(path, **kwargs)


class Trainer:
    def __init__(self, cfg: Config, resume=None, *, evaluation_only=False):
        self.cfg = cfg
        if evaluation_only and resume is None:
            raise ValueError("Evaluation requires a saved checkpoint")
        self.evaluation_only = evaluation_only
        self.device = _device(cfg.device)
        if self.device.type == "cpu" and cfg.dataset == "toy":
            torch.set_num_threads(1)
        seed_everything(cfg.seed)
        self.schedule = [] if evaluation_only else build_schedule(cfg)
        self.history = []
        saved = _load_checkpoint(resume) if resume else None
        if saved is not None:
            self._check_config(saved)
        spec = dataset_spec(cfg.dataset)
        self.classes = spec[2]
        train, test = load_data(cfg.dataset, cfg.data_root, cfg.download, cfg.seed)
        if cfg.partition_file:
            self.parts = load_partition(cfg.partition_file, len(train), len(test), cfg.clients)
        else:
            self.parts = partition(train.targets, test.targets, cfg.clients, cfg.partition,
                                   cfg.alpha, cfg.seed)
        train_idx, test_idx = self.parts
        self.sizes = {i: len(rows) for i, rows in train_idx.items()}
        self.backbone, width = build_backbone(cfg.backbone, cfg.pretrained and saved is None)
        # The checkpoint already contains the complete current profile classes.
        self.server = Server(replace(cfg, metadata=None) if saved is not None else cfg,
                             width, self.classes)
        self.clients = {
            i: Client(i, cfg, spec, width, Subset(train, train_idx[i]), Subset(test, test_idx[i]))
            for i in range(cfg.clients)
        }
        for plan in self.schedule:
            if plan.profiles_after is not None:
                profiles_for(plan.profiles_after, cfg.experts, width * self.classes)
        self.split_id = hashlib.sha256(json.dumps(self.parts, sort_keys=True).encode()).hexdigest()
        if saved is not None:
            if saved["split_id"] != self.split_id:
                raise ValueError("Resume requires the same partition")
            self.backbone.load_state_dict(saved["backbone"])
            self.server.restore(saved["server"])
            for i, client in self.clients.items():
                client.restore(saved["clients"][i])
            self.history = saved["history"]
        self.backbone.to(self.device).eval()

    def _check_config(self, saved):
        if saved.get("format") != 1:
            raise ValueError("Unsupported RAISE checkpoint")
        allowed = {"rounds", "checkpoint_interval", "device", "download", "data_root",
                   "partition_file", "metadata", "trace"}
        for name, value in asdict(self.cfg).items():
            if name not in allowed and saved["config"].get(name) != value:
                raise ValueError(f"Resume config differs for {name}")
        done = len(saved["history"])
        if self.evaluation_only:
            if done == 0:
                raise ValueError("No trained clients in this checkpoint")
            return
        if done >= self.cfg.rounds:
            raise ValueError(f"{done} rounds already complete. Increase rounds to continue.")
        if saved["schedule"] != self._schedule_state(done):
            raise ValueError("Resume cannot change past resource or participation records")

    def _schedule_state(self, count):
        return [dict(asdict(p), failed=sorted(p.failed)) for p in self.schedule[:count]]

    def save(self, path):
        if self.evaluation_only:
            raise RuntimeError("Evaluation is read-only")
        path = Path(path)
        tmp = path.with_suffix(".tmp")
        state = {
            "format": 1, "config": asdict(self.cfg), "split_id": self.split_id,
            "schedule": self._schedule_state(len(self.history)),
            "server": self.server.state(), "backbone": self.backbone.state_dict(),
            "clients": {i: c.state() for i, c in self.clients.items()},
            "history": self.history,
        }
        torch.save(state, tmp)
        tmp.replace(path)

    def evaluate(self):
        # Offline measurement with the latest personalized subset, post-aggregation
        # server heads, and the corresponding held-out split. No assignments.
        metrics = ClassificationMetrics(self.classes)
        evaluated = []
        for i, client in self.clients.items():
            if client.last_round is None:
                continue
            heads = self.server.download(client.subset)
            client.evaluate(heads, self.backbone, self.device, metrics)
            evaluated.append(i)
        result = metrics.compute()
        result["evaluated_clients"] = evaluated
        return result

    def step(self):
        if self.evaluation_only:
            raise RuntimeError("Evaluation is read-only")
        number = len(self.history) + 1
        if number > self.cfg.rounds:
            raise RuntimeError("All requested rounds have finished")
        plan = self.schedule[number - 1]
        registry = self.server.registry
        snapshot, scores, budgets = registry.prepare(plan.resources)
        requests, uploads, gates, stats = {}, {}, {}, {}
        # Eq. (10) uses the preceding round for every client. Compute all
        # requests before changing any expert or count.
        for i in plan.resources:
            requests[i] = self.clients[i].request(snapshot, budgets[i], self.device,
                                                  number, self.server.reference)
        for i, selection in requests.items():
            client = self.clients[i]
            received = self.server.download(selection)
            update = client.train(received, self.backbone, self.device, number, plan.epochs[i])
            if plan.delays[i]:
                time.sleep(plan.delays[i])
            if i not in plan.failed:
                uploads[i] = update.deltas
                if self.cfg.aggregate_gate:
                    gates[i] = client.gate.state_dict()
            stats[i] = {
                "samples": self.sizes[i], "steps": update.steps,
                "epochs": plan.epochs[i], "train_loss": update.train_loss,
                "delay_seconds": plan.delays[i], "uploaded": i in uploads,
            }

        dynamics = assignment_dynamics(registry.counts, requests)
        contributors = self.server.aggregate(requests, uploads, gates, self.sizes,
                                             plan.profiles_after)
        result = self.evaluate()
        loss = result.pop("loss")
        head_size = registry.head_size
        row = {
            "round": number, "resources": plan.resources, "capabilities": scores,
            "budgets": budgets, "eligible_before": list(snapshot.eligible),
            "broadcast_shares": {m: snapshot.shares[m] for m in snapshot.eligible},
            "requests": requests, "clients": stats, "contributors": contributors,
            "assignment_counts": list(registry.counts), "eligible_after": list(registry.eligible),
            **dynamics,
            "head_download_values": head_size * sum(budgets.values()),
            "head_upload_values": head_size * sum(budgets[i] for i in uploads),
            "checkpoint_loss": loss if number % self.cfg.loss_interval == 0 else None,
            **result,
        }
        self.history.append(row)
        return row

    def run(self, output):
        if self.evaluation_only:
            raise RuntimeError("Evaluation is read-only")
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "config.json", asdict(self.cfg))
        save_partition(output / "partition.json", *self.parts)
        write_json(output / "schedule.json", self._schedule_state(self.cfg.rounds))
        write_json(output / "environment.json", {"torch": str(torch.__version__),
                   "device": str(self.device), "split_id": self.split_id})
        while len(self.history) < self.cfg.rounds:
            row = self.step()
            write_history(output / "history.jsonl", self.history)
            summary = summarize(self.history, self.cfg.loss_threshold)
            write_json(output / "summary.json", summary)
            number = row["round"]
            print(f"Round {number}/{self.cfg.rounds}  Top-1 {row['accuracy']:.2%}  "
                  f"macro F1 {row['macro_f1']:.4f}  "
                  f"assignments {sum(row['budgets'].values())}", flush=True)
            if (number % self.cfg.checkpoint_interval == 0 or
                    number == self.cfg.rounds or not row["eligible_after"]):
                self.save(output / "latest.pt")
            if not row["eligible_after"] and number < self.cfg.rounds:
                raise RuntimeError(f"Round {number}: no class met anonymity_k. "
                                   "Stopped with the final state saved; eligibility was not relaxed.")
        return summary
