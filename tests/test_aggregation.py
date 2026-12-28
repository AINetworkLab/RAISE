"""Checks for expert-specific denominators and gate reference isolation."""

import importlib.util
import unittest

if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("Install PyTorch to test tensor aggregation")

import torch
from torch import nn

from algorithms.aggregation import aggregate_deltas, average_gates


class ExpertAggregationTests(unittest.TestCase):
    def setUp(self):
        self.heads = [nn.Linear(2, 1, bias=False) for _ in range(4)]
        with torch.no_grad():
            for index, head in enumerate(self.heads):
                head.weight.fill_(index + 1)
        self.sizes = {1: 100, 5: 300, 9: 500, 11: 3000}

    def test_partial_updates_use_distinct_denominators(self):
        # Client 9 trained only its private expert. Client 11 failed to upload.
        uploads = {
            5: {1: torch.tensor([[3.0, 2.0]]), 2: torch.tensor([[-1.0, 0.5]])},
            1: {0: torch.tensor([[0.0, 1.0]]), 1: torch.tensor([[-1.0, 0.0]])},
            9: {},
        }
        untouched = self.heads[3].weight.detach().clone()
        result = aggregate_deltas(self.heads, uploads, self.sizes)
        self.assertEqual(result, {0: [1], 1: [1, 5], 2: [5], 3: []})
        self.assertTrue(torch.equal(self.heads[0].weight, torch.tensor([[1.0, 2.0]])))
        self.assertTrue(torch.equal(self.heads[1].weight, torch.tensor([[4.0, 3.5]])))
        self.assertTrue(torch.equal(self.heads[2].weight, torch.tensor([[2.0, 3.5]])))
        self.assertTrue(torch.equal(self.heads[3].weight, untouched))
        self.assertTrue(torch.equal(uploads[5][1], torch.tensor([[3.0, 2.0]])))

    def test_empty_uploads_leave_pool_intact(self):
        before = [h.weight.detach().clone() for h in self.heads]
        result = aggregate_deltas(self.heads, {}, self.sizes)
        self.assertEqual(result, {0: [], 1: [], 2: [], 3: []})
        for head, original in zip(self.heads, before):
            self.assertTrue(torch.equal(head.weight, original))

    def test_invalid_upload_is_atomic(self):
        valid = torch.ones(1, 2)
        before = [h.weight.detach().clone() for h in self.heads]
        for invalid, sizes in [
            ({2: torch.ones(2, 1)}, self.sizes),
            ({2: torch.tensor([[0.0, float("inf")]])}, self.sizes),
            ({2: torch.tensor([[1, 2]])}, self.sizes),
            ({4: valid}, self.sizes),
            ({-1: valid}, self.sizes),
            ({1: valid}, {1: 100}),
            ({1: valid}, {1: 100, 5: 0}),
        ]:
            with self.subTest(invalid=invalid, sizes=sizes):
                with self.assertRaises(ValueError):
                    aggregate_deltas(self.heads, {1: {0: valid}, 5: invalid}, sizes)
                for head, original in zip(self.heads, before):
                    self.assertTrue(torch.equal(head.weight, original))


class GateReferenceTests(unittest.TestCase):
    def test_gate_reference_is_weighted_and_independent(self):
        gates = {
            1: {"weight": torch.tensor([1.0, 5.0], requires_grad=True), "bias": torch.tensor(2.0)},
            0: {"weight": torch.tensor([5.0, 1.0]), "bias": torch.tensor(0.0)},
        }
        result = average_gates(gates, {0: 1, 1: 3, 2: 100})
        self.assertTrue(torch.equal(result["weight"], torch.tensor([2.0, 4.0])))
        self.assertEqual(result["bias"].item(), 1.5)
        self.assertFalse(result["weight"].requires_grad)
        result["weight"].zero_()
        self.assertTrue(torch.equal(gates[1]["weight"], torch.tensor([1.0, 5.0])))
        self.assertTrue(torch.equal(gates[0]["weight"], torch.tensor([5.0, 1.0])))

    def test_single_uploader_is_copied(self):
        source = {"w": torch.ones(1)}
        result = average_gates({2: source}, {2: 10})
        result["w"].zero_()
        self.assertEqual(source["w"].item(), 1.0)

    def test_invalid_gate_states(self):
        good = {"w": torch.ones(2)}
        for gates in [
            {}, {1: {}}, {1: good, 2: {"b": torch.ones(2)}},
            {1: good, 2: {"w": torch.ones(1)}},
            {1: {"w": torch.tensor([1, 2])}},
            {1: {"w": torch.tensor(float("nan"))}},
        ]:
            with self.subTest(gates=gates), self.assertRaises(ValueError):
                average_gates(gates, {1: 4, 2: 5})


if __name__ == "__main__":
    unittest.main()
