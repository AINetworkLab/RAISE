"""Offline checks for image loading and partition integrity."""

import json
import random
import sys
import unittest
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from data import dataset_spec, load_data, load_partition, partition, save_partition


class DatasetsTest(unittest.TestCase):
    def test_benchmark_loaders(self):
        constructors = {
            "mnist": ("MNIST", 1, 28, 10),
            "fashion_mnist": ("FashionMNIST", 1, 28, 10),
            "cifar10": ("CIFAR10", 3, 32, 10),
            "cifar100": ("CIFAR100", 3, 32, 100),
        }
        for name, (factory, *dims) in constructors.items():
            with self.subTest(name=name):
                self.assertEqual(dataset_spec(name), tuple(dims))
                ctor = Mock(side_effect=["training", "testing"])
                tv = SimpleNamespace(
                    datasets=SimpleNamespace(**{factory: ctor}),
                    transforms=SimpleNamespace(ToTensor=lambda: "pixels"),
                )
                with patch.dict(sys.modules, {"torchvision": tv}):
                    self.assertEqual(load_data(name, "cache", False, 2), ("training", "testing"))
                self.assertEqual(ctor.call_count, 2)
                for call, training in zip(ctor.call_args_list, (True, False)):
                    self.assertEqual(
                        call.kwargs,
                        dict(train=training, root="cache", download=False, transform="pixels"),
                    )
        with self.assertRaises(ValueError):
            load_data("unknown", "cache", False, 0)

    @unittest.skipUnless(find_spec("torch"), "PyTorch is required for tensor checks")
    def test_toy_fixture(self):
        import torch

        state = torch.get_rng_state()
        train, test = load_data("toy", "", False, 12)
        repeat, _ = load_data("toy", "", False, 12)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(dataset_spec("toy"), (1, 28, 3))
        self.assertTrue(torch.equal(train.images, repeat.images))
        self.assertFalse(torch.equal(train.images[:24], test.images))
        for split, size in ((train, 48), (test, 24)):
            self.assertEqual(len(split), size)
            self.assertEqual(Counter(split.targets.tolist()), {i: size // 3 for i in range(3)})
            image, y = split[0]
            self.assertEqual(image.shape, (1, 28, 28))
            self.assertEqual(image.dtype, torch.float32)
            self.assertIsInstance(y, int)
            self.assertGreaterEqual(split.images.min().item(), 0)
            self.assertLessEqual(split.images.max().item(), 1)


class PartitionTest(unittest.TestCase):
    @staticmethod
    def counts(labels, parts):
        return [Counter(labels[i] for i in parts[c]) for c in range(len(parts))]

    def check_coverage(self, parts, size, clients):
        self.assertEqual(set(parts), set(range(clients)))
        self.assertTrue(all(parts.values()))
        self.assertEqual(sorted(i for samples in parts.values() for i in samples), list(range(size)))

    def test_iid(self):
        labels = [0] * 20 + [1] * 24
        train, test = partition(labels, labels[:20], 4, "iid", 0, 55)
        self.assertEqual(self.counts(labels, train), [{0: 5, 1: 6}] * 4)
        self.assertEqual(self.counts(labels[:20], test), [{0: 5}] * 4)
        self.check_coverage(train, 44, 4)
        self.check_coverage(test, 20, 4)

    def test_shared_dirichlet_profiles_and_local_seed(self):
        labels = [0, 1, 2, 3] * 80
        state = random.getstate()
        train, test = partition(labels, labels[::-1], 8, "dirichlet", 0.5, 3)
        counts = self.counts(labels, train)
        self.assertEqual(counts, self.counts(labels[::-1], test))
        self.assertNotEqual(counts, [{i: 10 for i in range(4)}] * 8)
        self.assertEqual(train, partition(labels, [9] * 8, 8, "dirichlet", 0.5, 3)[0])
        self.assertNotEqual(train, partition(labels, labels, 8, "dirichlet", 0.5, 4)[0])
        self.assertEqual(state, random.getstate())
        self.check_coverage(train, len(labels), 8)
        self.check_coverage(test, len(labels), 8)

    def test_extreme_skew_and_nonempty_repair(self):
        labels = [0, 1] * 7
        for alpha in (0.00001, 0.5, 1, 100):
            for seed in range(4):
                train, test = partition(labels, labels, 13, "dirichlet", alpha, seed)
                self.check_coverage(train, 14, 13)
                self.check_coverage(test, 14, 13)
                self.assertEqual(self.counts(labels, train), self.counts(labels, test))

    def test_reject_invalid_settings(self):
        for alpha in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                partition([0], [0], 1, "dirichlet", alpha, 1)
        for clients in (0, -1, 2):
            with self.assertRaises(ValueError):
                partition([0, 0], [0], clients, "iid", 1, 1)
        with self.assertRaises(ValueError):
            partition([0], [0], 1, "unexpected", 1, 1)

    def test_persist_and_validate_explicit_partition(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "run" / "split.json"
            parts = partition([1, 2] * 7, [2, 1] * 5, 3, "dirichlet", 0.5, 2)
            save_partition(path, *parts)
            self.assertEqual(parts, load_partition(path, 14, 10, 3))
            with self.assertRaises(ValueError):
                load_partition(path, 14, 11, 3)
            with self.assertRaises(ValueError):
                load_partition(path, 14, 10, 4)
            invalid = [
                [[0, 1], [1, 3]], [[0], [2, 3]], [[0, 1], [2, 4]],
                [[0, 1], [-1, 2]], [[False, 1], [2, 3]], [[], [0, 1, 2, 3]],
            ]
            for left, right in invalid:
                doc = {"train": {"0": left, "1": right}, "test": {"0": [0], "1": [1]}}
                path.write_text(json.dumps(doc), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_partition(path, 4, 2, 2)
            path.write_text('{"train":{"0":[0],"0":[1]},"test":{"0":[0]}}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_partition(path, 1, 1, 1)


if __name__ == "__main__":
    unittest.main()
