"""Compare analytical diagnostics with independent enumeration and direct counts."""

import unittest
from itertools import product
from math import log

from algorithms.diagnostics import (
    assignment_dynamics,
    concentration_comparison,
    latency,
    latency_comparison,
    latency_derivatives,
    latency_savings,
    marginal_latency,
    reference_objective,
)


class ReferenceTests(unittest.TestCase):
    def test_fixed_objective_and_missing_support(self):
        a, b = frozenset([0]), frozenset([1, 2])
        weights = {0: 0.25, 1: 0.75}
        pi = {0: {a: 0.2, b: 0.8}, 1: {b: 1.0}}
        losses = {0: {a: 1.0, b: 3.0}, 1: {b: 1.5}}
        value = reference_objective(weights, pi, losses)
        self.assertAlmostEqual(value, 0.25 * 2.6 + 0.75 * 1.5)
        with self.assertRaises(ValueError):
            reference_objective({0: 0.25, 1: 0.1}, pi, losses)
        del losses[0][a]
        with self.assertRaises(ValueError):
            reference_objective(weights, pi, losses)

    def test_share_changes_depend_on_total_budget(self):
        for clients in (10, 20):
            req = {i: [0] if i < 3 else [1] for i in range(clients)}
            info = assignment_dynamics([20, 80], req)
            self.assertEqual(info["round_assignments"], clients)
            self.assertEqual(info["round_counts"], [3, clients - 3])
            self.assertAlmostEqual(info["share_change"][0], 23 / (100 + clients) - 0.2)
            self.assertEqual(info["share_change"][0] > 0, clients == 10)
        first = assignment_dynamics([0, 0], {0: [1]})
        self.assertEqual(first["share_change"], [0, 1])
        self.assertEqual(assignment_dynamics([0, 0], {})["share_change"], [0, 0])


class LatencyTests(unittest.TestCase):
    def test_curve_increment_and_savings(self):
        for beta in (0, 3.5):
            c = (4, 2, beta)
            for k in range(1, 6):
                self.assertAlmostEqual(latency(*c, k), 4 + 2 * k + beta * log(1 + k))
                slope, curvature = latency_derivatives(*c, k)
                self.assertGreater(slope, 0)
                self.assertLessEqual(curvature, 0)
                increment = marginal_latency(*c, k)
                self.assertAlmostEqual(increment, latency(*c, k + 1) - latency(*c, k))
                self.assertLessEqual(increment, marginal_latency(*c, k - 1))
                for j in range(k + 1):
                    saving, upper = latency_savings(*c, k, j)
                    self.assertGreaterEqual(saving, 0)
                    self.assertLessEqual(saving, upper + 1e-12)
                    if beta == 0:
                        self.assertAlmostEqual(saving, upper)

    def test_against_all_integer_allocations(self):
        for coefficients in (
            {0: (4, 1, 2), 1: (1, 2, 0.5), 2: (1, 5, 0)},
            {0: (0, 1, 0), 1: (0, 1, 0), 2: (0, 1, 0)},
        ):
            for lower in (0, 1):
                allocations = list(product(range(lower, 4), repeat=3))
                optimum = {}
                for v in allocations:
                    value = max(latency(*coefficients[i], k) for i, k in enumerate(v))
                    optimum[sum(v)] = min(optimum.get(sum(v), value), value)
                for v in allocations:
                    result = latency_comparison(coefficients, dict(enumerate(v)), lower, 3)
                    self.assertAlmostEqual(result["optimal_latency"], optimum[sum(v)])
                    self.assertAlmostEqual(result["gap"], result["assigned_latency"] - optimum[sum(v)])
                    self.assertGreaterEqual(result["gap"], 0)
                    self.assertLessEqual(result["gap"], result["gap_bound"] + 1e-12)

    def test_nonzero_gap_and_saturated_pool(self):
        c = {1: (0, 1, 0), 8: (0, 2, 0)}
        result = latency_comparison(c, {1: 0, 8: 3}, 0, 3)
        self.assertEqual(result["tau_plus"], 1)
        self.assertEqual(result["gap"], 4)
        self.assertEqual(result["gap_bound"], 5)
        saturated = latency_comparison(c, {1: 3, 8: 3}, 0, 3)
        self.assertIsNone(saturated["tau_plus"])
        self.assertEqual(saturated["gap_bound"], 0)
        self.assertEqual(saturated["assigned_latency"], saturated["optimal_latency"])

    def test_invalid_inputs(self):
        for c in [(-1, 1, 1), (1, 0, 0), (0, 1, -1), (0, float("nan"), 1)]:
            with self.assertRaises(ValueError):
                latency(*c, 2)
        for b in [{}, {0: 1.5}, {0: 4}]:
            with self.assertRaises(ValueError):
                latency_comparison({0: (1, 1, 0)}, b, 0, 3)


class ConcentrationTests(unittest.TestCase):
    def test_against_direct_shares(self):
        prior = [10, 3, 1, 0]
        new = {1: [1, 3], 4: [2], 5: []}
        plain = {1: [0, 1], 4: [0], 5: []}
        result = concentration_comparison(prior, new, plain)
        current_j = sum((n / 17) ** 2 for n in (10, 4, 2, 1))
        plain_j = sum((n / 17) ** 2 for n in (12, 4, 1, 0))
        self.assertAlmostEqual(result["concentration"], current_j)
        self.assertAlmostEqual(result["affinity_only_concentration"], plain_j)
        self.assertAlmostEqual(result["delta"], plain_j - current_j)
        self.assertEqual(result["history_term"], 38)
        self.assertEqual(result["overlap_term"], 2)
        self.assertAlmostEqual(result["excess_bound"], 3 * (3 - 3 / 4) / 17**2)

    def test_simultaneous_overlap_can_outweigh_the_history_term(self):
        new = {i: [1] for i in range(5)}
        plain = {**new, 0: [0]}
        result = concentration_comparison([1, 0], new, plain)
        self.assertEqual(result["history_term"], 2)
        self.assertEqual(result["overlap_term"], -8)
        self.assertAlmostEqual(result["delta"], -6 / 36)
        self.assertLessEqual(-result["delta"], result["excess_bound"])

    def test_invalid_comparisons(self):
        for prior, new, plain in [
            ([0, 0], {0: [0]}, {0: [0]}),
            ([1, 0], {0: []}, {0: []}),
            ([1, 0], {0: [0]}, {1: [0]}),
            ([1, 0], {0: [0]}, {0: [1]}),
            ([1, 0], {0: [1]}, {0: [0, 1]}),
            ([1, 0], {0: [1, 1]}, {0: [0, 1]}),
            ([1, 0], {0: [2]}, {0: [0]}),
        ]:
            with self.assertRaises(ValueError):
                concentration_comparison(prior, new, plain)


if __name__ == "__main__":
    unittest.main()
