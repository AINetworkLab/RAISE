"""Offline RAISE integration tests. No public dataset or pretrained weights needed."""

import importlib.util
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("Install torch for the end-to-end checks")

import torch
from torch import nn

from federated.client import mean_affinity
from federated.trainer import Trainer
from utils.config import ROOT, load_config


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(ROOT / "configs" / "smoke.yaml")
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_affinity_is_per_sample_mean_before_softmax(self):
        logits = torch.tensor([[-10., 7.], [0., 1.], [7., -2.]])
        means = mean_affinity(nn.Identity(), [(logits[:2], None), (logits[2:], None)], "cpu")
        self.assertEqual(means, [-1.0, 2.0])

    def test_joint_step_matches_explicit_regularized_objective(self):
        cfg = replace(self.cfg, batch_size=64, eta_gate=0.013, eta_local=0.03,
                      eta_expert=0.081, weight_decay=0.12)
        run = Trainer(cfg)
        client = run.clients[0]
        heads = run.server.download([2, 0])
        x, y = next(iter(client.batches(client.train_set, shuffle=True, round_id=1)))
        features = run.backbone(x)
        logits = client.gate(x)[:, [2, 0]]
        weights = torch.cat([logits, x.new_zeros(len(x), 1)], 1).softmax(1)
        outputs = torch.stack([heads[2](features), heads[0](features), client.private(features)], 1)
        data_loss = nn.functional.cross_entropy((weights.unsqueeze(-1) * outputs).sum(1), y)
        blocks = [(client.gate, cfg.eta_gate), (client.private, cfg.eta_local),
                  (heads[2], cfg.eta_expert), (heads[0], cfg.eta_expert)]
        params = [(p, rate) for module, rate in blocks for p in module.parameters()]
        objective = data_loss + cfg.weight_decay / 2 * sum(p.square().sum() for p, _ in params)
        grads = torch.autograd.grad(objective, [p for p, _ in params])
        expected = [p.detach() - rate * g for (p, rate), g in zip(params, grads)]
        result = client.train(heads, run.backbone, "cpu", 1, 1)
        self.assertEqual(result.steps, 1)
        for (actual, _), target in zip(params, expected):
            self.assertTrue(torch.allclose(actual, target, atol=1e-7, rtol=1e-6))
        for m, head in heads.items():
            self.assertTrue(torch.equal(result.deltas[m], head.weight - run.server.heads[m].weight))

    def test_local_only_gate_gets_zero_data_gradient_and_l2_decay(self):
        run = Trainer(replace(self.cfg, k_min=0, k_max=0, batch_size=64,
                              eta_gate=0.1, weight_decay=0.25))
        client = run.clients[0]
        initial = [p.detach().clone() for p in client.gate.parameters()]
        update = client.train({}, run.backbone, "cpu", 1, 1)
        self.assertEqual(update.steps, 1)
        for p, before in zip(client.gate.parameters(), initial):
            self.assertTrue(torch.allclose(p, before * 0.975))

    def test_restore_uses_saved_profiles(self):
        path = self.root / "initial.json"
        path.write_text(json.dumps({"profiles": [{"domain": "demo"}] * 4}))
        cfg = replace(self.cfg, metadata=str(path))
        run = Trainer(cfg)
        run.step()
        run.save(self.root / "one.pt")
        path.unlink()
        restored = Trainer(cfg, self.root / "one.pt")
        self.assertEqual(run.server.registry.state(), restored.server.registry.state())
        self.assertEqual(run.step(), restored.step())

    def test_evaluation_at_completed_horizon_is_read_only(self):
        cfg = replace(self.cfg, rounds=1, loss_interval=1)
        run = Trainer(cfg)
        row = run.step()
        file = self.root / "done.pt"
        run.save(file)
        original = file.read_bytes()
        reader = Trainer(cfg, file, evaluation_only=True)
        result = reader.evaluate()
        self.assertEqual(result["accuracy"], row["accuracy"])
        self.assertEqual(result["loss"], row["checkpoint_loss"])
        self.assertEqual(result["macro_f1"], row["macro_f1"])
        self.assertEqual(reader.server.registry.counts, row["assignment_counts"])
        with self.assertRaisesRegex(RuntimeError, "read-only"):
            reader.step()
        with self.assertRaisesRegex(RuntimeError, "read-only"):
            reader.save(file)
        self.assertEqual(original, file.read_bytes())

    def test_training_updates_private_gate_and_global_parameters(self):
        runner = Trainer(self.cfg)
        old = [h.weight.detach().clone() for h in runner.server.heads]
        private = runner.clients[0].private.weight.detach().clone()
        gate = [x.detach().clone() for x in runner.clients[0].gate.parameters()]
        row = runner.step()
        self.assertEqual(list(row["budgets"].values()), [3, 2, 1])
        self.assertEqual(sum(row["assignment_counts"]), 6)
        self.assertEqual(row["round_counts"], row["assignment_counts"])
        self.assertEqual(row["share_change"], row["selection_shares"])
        self.assertEqual(row["head_download_values"], 6 * 12 * 3)
        self.assertEqual(row["head_upload_values"], row["head_download_values"])
        self.assertEqual(row["broadcast_shares"], dict.fromkeys(range(4), 0.0))
        self.assertEqual(row["samples"], 24)
        self.assertIsNone(row["checkpoint_loss"])
        self.assertIsNone(runner.server.reference)
        self.assertFalse(torch.equal(private, runner.clients[0].private.weight))
        self.assertTrue(any(not torch.equal(x, y)
                            for x, y in zip(gate, runner.clients[0].gate.parameters())))
        for m, head in enumerate(runner.server.heads):
            self.assertEqual(torch.equal(old[m], head.weight), not row["contributors"][m])
        second = runner.step()
        self.assertGreater(second["checkpoint_loss"], 0)
        self.assertEqual(second["total_assignments"], sum(second["assignment_counts"]))
        for old, change, new in zip(row["selection_shares"], second["share_change"],
                                    second["selection_shares"]):
            self.assertAlmostEqual(old + change, new)
        self.assertEqual(second["broadcast_shares"], {
            i: n / 6 for i, n in enumerate(row["assignment_counts"])
        })

    def test_failed_upload_reference_and_changing_participation(self):
        trace = {"1": {"failed": [0], "epochs": {"0": 2}}, "2": {"participants": [0, 1]}}
        path = self.root / "plans.json"
        path.write_text(json.dumps(trace))
        runner = Trainer(replace(self.cfg, trace=str(path), aggregate_gate=True))
        row = runner.step()
        self.assertEqual(row["head_upload_values"], 3 * 12 * 3)
        self.assertEqual(sum(row["assignment_counts"]), 6)
        self.assertTrue(all(0 not in ids for ids in row["contributors"].values()))
        self.assertEqual(row["clients"][0]["steps"], 4)
        self.assertIsNotNone(runner.server.reference)
        self.assertEqual(runner.clients[0].last_round, 1)
        self.assertTrue(any(not torch.equal(x, runner.server.reference[k])
                            for k, x in runner.clients[0].gate.state_dict().items()))
        second = runner.step()
        self.assertEqual(list(second["requests"]), [0, 1])
        self.assertEqual(runner.clients[2].last_round, 1)

    def test_simulated_parallelism_is_traversal_independent(self):
        a = Trainer(self.cfg)
        b = Trainer(self.cfg)
        p = b.schedule[0]
        p.resources = dict(reversed(list(p.resources.items())))
        self.assertEqual(a.step(), b.step())
        for x, y in zip(a.server.heads, b.server.heads):
            self.assertTrue(torch.equal(x.weight, y.weight))

    def test_exact_continuation_and_saved_logs(self):
        run = Trainer(self.cfg)
        run.step()
        f = self.root / "one.pt"
        run.save(f)
        resumed = Trainer(self.cfg, resume=f)
        self.assertEqual(run.step(), resumed.step())
        self.assertEqual(run.step(), resumed.step())
        for i in run.clients:
            self.assertTrue(torch.equal(run.clients[i].private.weight,
                                        resumed.clients[i].private.weight))
        with self.assertRaisesRegex(ValueError, "lambda_s"):
            Trainer(replace(self.cfg, lambda_s=0.3), resume=f)
        folder = self.root / "saved"
        summary = Trainer(self.cfg, resume=f).run(folder)
        self.assertIsNotNone(summary["mean_top1_last_3"])
        self.assertEqual(len((folder / "history.jsonl").read_text().splitlines()), 3)
        self.assertTrue((folder / "latest.pt").is_file())
        with self.assertRaises(FileExistsError):
            Trainer(self.cfg).run(folder)

    def test_local_only_and_global_only_extremes(self):
        no_global = Trainer(replace(self.cfg, k_min=0, k_max=0))
        row = no_global.step()
        self.assertEqual(row["assignment_counts"], [0] * 4)
        self.assertFalse(row["eligible_after"])
        with self.assertRaisesRegex(RuntimeError, "No eligible"):
            no_global.step()
        no_private = Trainer(replace(self.cfg, beta=0))
        old = no_private.clients[0].private.weight.detach().clone()
        no_private.step()
        self.assertTrue(torch.equal(old, no_private.clients[0].private.weight))

    def test_real_resnet_on_offline_examples(self):
        if not importlib.util.find_spec("torchvision"):
            self.skipTest("Requires torchvision")
        run = Trainer(replace(self.cfg, backbone="resnet18", pretrained=False))
        row = run.step()
        self.assertEqual(row["head_download_values"], 6 * 512 * 3)
        self.assertEqual(row["samples"], 24)
        self.assertTrue(all(not p.requires_grad for p in run.backbone.parameters()))
