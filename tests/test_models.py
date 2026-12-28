"""Model invariants. All tests use local tensors and never request weights."""

import importlib.util
import math
import unittest

if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("Install PyTorch to test the model components")

import torch
from torch import nn

from models import Gate, build_backbone, make_head, mix_predictions, mixture_weights


class ModelTests(unittest.TestCase):
    def test_gate_returns_raw_global_logits(self):
        for channels, size in ((1, 28), (3, 32)):
            gate = Gate(channels, size, 4, (4, 6), 8)
            layers = list(gate.modules())
            self.assertEqual(sum(isinstance(m, nn.Conv2d) for m in layers), 2)
            linear = [m for m in layers if isinstance(m, nn.Linear)]
            self.assertEqual(len(linear), 2)
            logits = torch.tensor([-2.0, 5.0, 0.0, 1.5])
            with torch.no_grad():
                linear[-1].weight.zero_()
                linear[-1].bias.copy_(logits)
            scores = gate(torch.zeros(2, channels, size, size))
            self.assertTrue(torch.equal(scores, logits.expand(2, -1)))

    def test_head_parameter_count(self):
        for classes in (10, 100):
            head = make_head(512, classes)
            self.assertIsNone(head.bias)
            self.assertEqual(sum(p.numel() for p in head.parameters()), 512 * classes)

    def test_tiny_replicates_grayscale_and_keeps_features_fixed(self):
        features, width = build_backbone("tiny", pretrained=False)
        features.train()
        self.assertFalse(features.training)
        x = torch.rand(2, 1, 28, 28, requires_grad=True)
        z = features(x)
        self.assertEqual(z.shape, (2, width))
        self.assertFalse(z.requires_grad)
        self.assertTrue(torch.equal(z, features(x.repeat(1, 3, 1, 1))))
        with self.assertRaises(ValueError):
            build_backbone("tiny", pretrained=True)

    @unittest.skipUnless(importlib.util.find_spec("torchvision"), "Requires torchvision")
    def test_backbone_widths_and_frozen_batchnorm(self):
        for name, size in (("resnet18", 512), ("resnet50", 2048), ("mobilenet_v2", 1280)):
            with self.subTest(name=name):
                module, width = build_backbone(name, pretrained=False)
                self.assertEqual(width, size)
                module.train()
                self.assertFalse(any(m.training for m in module.modules()))
                self.assertFalse(any(p.requires_grad for p in module.parameters()))
                bn = next(m for m in module.modules() if isinstance(m, nn.BatchNorm2d))
                before = bn.running_mean.clone()
                self.assertEqual(module(torch.rand(1, 1, 28, 28)).shape, (1, size))
                self.assertTrue(torch.equal(before, bn.running_mean))


class MixtureTests(unittest.TestCase):
    def test_joint_normalization_and_local_weight_ablation(self):
        logits = torch.tensor([[math.log(2), math.log(3)], [0.0, 0.0]])
        for beta in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 5.0):
            expected = torch.tensor([[2.0, 3.0, beta], [1.0, 1.0, beta]])
            expected = expected / expected.sum(dim=1, keepdim=True)
            self.assertTrue(torch.allclose(mixture_weights(logits, beta), expected))
        self.assertTrue(torch.equal(mixture_weights(logits), mixture_weights(logits, 1.0)))

    def test_stability_and_empty_global_subset(self):
        extreme = torch.tensor([[10000.0, 0.0], [-10000.0, -10000.0]])
        for beta in (0.0, 1.0):
            weights = mixture_weights(extreme, beta)
            self.assertTrue(torch.isfinite(weights).all())
            self.assertTrue(torch.allclose(weights.sum(1), torch.ones(2)))
        empty = torch.empty(2, 0)
        local = torch.rand(2, 3)
        self.assertTrue(torch.equal(mixture_weights(empty), torch.ones(2, 1)))
        self.assertTrue(torch.equal(mix_predictions(empty, torch.empty(2, 0, 3), local), local))
        with self.assertRaises(ValueError):
            mixture_weights(empty, beta=0.0)
        for beta in (-1.0, math.nan, math.inf):
            with self.assertRaises(ValueError):
                mixture_weights(extreme, beta=beta)

    def test_global_gradients_match_gate_weights(self):
        # Select columns 2 and 0 from a three-expert gate. Column 1 has no path.
        raw = torch.tensor([[0.0, 10.0, math.log(2.0)]], requires_grad=True)
        shared = torch.tensor([[[1.0, 4.0], [3.0, 2.0]]], requires_grad=True)
        local = torch.tensor([[7.0, 0.0]], requires_grad=True)
        output = mix_predictions(raw[:, [2, 0]], shared, local)
        self.assertTrue(torch.allclose(output, torch.tensor([[3.0, 2.5]])))
        output.sum().backward()
        self.assertTrue(torch.allclose(shared.grad, torch.tensor([[[0.5, 0.5], [0.25, 0.25]]])))
        self.assertTrue(torch.allclose(local.grad, torch.full_like(local, 0.25)))
        self.assertEqual(raw.grad[0, 1].item(), 0)
        self.assertNotEqual(raw.grad[0, 2].item(), 0)

    def test_excluding_local_head(self):
        local = torch.tensor([[99.0, 99.0]], requires_grad=True)
        shared = torch.tensor([[[2.0, 5.0]]], requires_grad=True)
        output = mix_predictions(torch.zeros(1, 1), shared, local, beta=0.0)
        self.assertTrue(torch.equal(output, shared[:, 0]))
        output.sum().backward()
        self.assertIsNone(local.grad)
        with self.assertRaises(ValueError):
            mix_predictions(torch.zeros(1, 2), shared, local)


if __name__ == "__main__":
    unittest.main()
