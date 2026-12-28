"""Protocol regressions independent of vision and tensor libraries."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from federated.protocol import Registry, generalize
from utils.config import ROOT, load_config
from utils.resources import build_schedule


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(ROOT / "configs" / "smoke.yaml")
        self.registry = Registry(self.cfg, 36)
        self.clients = build_schedule(self.cfg)[0].resources

    def test_same_snapshot_and_reentry(self):
        r = self.registry
        before, _, budgets = r.prepare(self.clients)
        self.assertEqual(before.shares, (0.0,) * 4)
        self.assertEqual(budgets, {0: 3, 1: 2, 2: 1})
        # Three requests, client 2 drops out. Experts 0 and 1 share a class.
        r.finish({0: [0, 1, 2], 1: [1, 2], 2: [3]}, {0: [0], 1: [0, 1], 2: [0, 1]},
                 [{"domain": s} for s in ("a", "a", "b", "c")])
        self.assertEqual(r.counts, [1, 2, 2, 1])
        self.assertEqual(before.shares, (0.0,) * 4)
        now, _, _ = r.prepare(self.clients)
        self.assertEqual(now.eligible, (0, 1, 2))
        self.assertEqual(now.shares, (1 / 6, 2 / 6, 2 / 6, 0.0))
        self.assertEqual(now.choose([3, 4, 5, 1000], 3, 1.0), [2, 1, 0])
        # Withheld expert 3 keeps its historical count and returns via class b.
        r.finish({0: [0, 1, 2], 1: [1, 2]}, {0: [0], 1: [0, 1], 2: [0, 1]},
                 [{"domain": s} for s in ("a", "a", "b", "b")])
        self.assertEqual(r.eligible, [0, 1, 2, 3])
        self.assertEqual(r.counts[3], 1)
        self.assertEqual(r.prepare(self.clients)[0].shares[3], 1 / 11)

    def test_stop_when_no_class_qualifies(self):
        self.registry.finish({0: [0, 1, 2]}, {0: [0], 1: [0], 2: [0]}, None)
        with self.assertRaisesRegex(RuntimeError, "No eligible"):
            self.registry.prepare(self.clients)

    def test_initial_pool_cap_and_whole_classes(self):
        with TemporaryDirectory() as folder:
            f = Path(folder) / "metadata.json"
            cfg = replace(self.cfg, metadata=str(f))
            meta = {"profiles": [{"domain": s} for s in ("a", "b", "b", "b")],
                    "eligible": [0]}
            f.write_text(json.dumps(meta))
            registry = Registry(cfg, 36)
            self.assertEqual(registry.prepare(self.clients)[2], {0: 1, 1: 1, 2: 1})
            meta["eligible"] = [1, 2]
            f.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "whole profile classes"):
                Registry(cfg, 36)
        self.assertEqual(generalize({"size": 36, "accuracy": 1.0}), ("image", 36, 9))

    def test_configs_and_ablation_bounds(self):
        for name in ("mnist", "fashion_mnist", "cifar10", "cifar100"):
            cfg = load_config(ROOT / "configs" / f"{name}.yaml", ["alpha=0.5"])
            self.assertEqual((cfg.dataset, cfg.alpha), (name, 0.5))
            self.assertEqual((cfg.clients, cfg.rounds, cfg.batch_size), (10, 200, 128))
            self.assertEqual((cfg.local_epochs, cfg.learning_rate, cfg.weight_decay), (10, 0.05, 1e-4))
        with self.assertRaises(ValueError):
            replace(self.cfg, k_min=0, beta=0)
        with self.assertRaises(ValueError):
            load_config(ROOT / "configs" / "smoke.yaml", ["lamda_s=0.9"])
