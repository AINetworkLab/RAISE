"""Protocol checks using only the Python standard library."""

import unittest
from itertools import combinations
from math import fsum

from algorithms import (
    allocate,
    eligible_experts,
    popularity,
    select,
    selection_scores,
    update_counts,
)


class AllocationTests(unittest.TestCase):
    def test_per_dimension_normalization_and_floor(self):
        # Compute peaks at client 9. Both other dimensions peak at client 7.
        resources = {9: (8, 2, 4), 7: (4, 8, 8), 4: (2, 4, 2)}
        scores, budgets = allocate(resources, [0.5, 0.3, 0.2], 1, 6, 8, 1e-8)
        self.assertEqual(scores, {9: 0.675, 7: 0.75, 4: 0.325})
        self.assertEqual(budgets, {9: 5, 7: 6, 4: 1})
        scaled, clipped = allocate(resources, [5, 3, 2], 1, 6, 3, 1e-8)
        self.assertEqual(scaled, {9: 6.75, 7: 7.5, 4: 3.25})
        self.assertEqual(clipped, {9: 3, 7: 3, 4: 1})

    def test_integer_boundary_and_zero_budget(self):
        resources = {0: (0.2, 1, 1), 1: (0.6, 1, 1), 2: (1.0, 1, 1)}
        _, budgets = allocate(resources, [1, 0, 0], 0, 2, 2, 1e-6)
        self.assertEqual(budgets, {0: 0, 1: 1, 2: 2})

    def test_tied_scores_and_cap_below_minimum(self):
        inputs = {1: (1, 2, 1), 2: (2, 1, 1)}
        for cap, expected in ((1, 1), (6, 3)):
            _, budgets = allocate(inputs, [1, 1, 1], 3, 5, cap, 1e-6)
            self.assertEqual(budgets, {1: expected, 2: expected})

    def test_epsilon_limits_scaling_when_range_is_small(self):
        _, budgets = allocate({0: (9, 1, 1), 1: (10, 1, 1)}, [1, 0, 0], 1, 7, 7, 0.2)
        self.assertEqual(budgets, {0: 1, 1: 4})

    def test_invalid_round(self):
        valid = {1: (1, 2, 3)}
        for resources, weights, cap, epsilon in [
            ({}, [1, 1, 1], 1, 0.1),
            ({1: (0, 1, 2)}, [1, 1, 1], 1, 0.1),
            ({1: (1, 2)}, [1, 1, 1], 1, 0.1),
            (valid, [1, 1, -1], 1, 0.1),
            (valid, [1, 1, 1], 0, 0.1),
            (valid, [1, 1, 1], 1, 0.0),
        ]:
            with self.subTest(resources=resources, weights=weights, cap=cap, epsilon=epsilon):
                with self.assertRaises(ValueError):
                    allocate(resources, weights, 1, 2, cap, epsilon)


class SelectionTests(unittest.TestCase):
    def test_first_round_and_fixed_snapshot(self):
        counts = [0, 0, 0]
        snapshot = popularity(counts)
        self.assertEqual(snapshot, [0.0, 0.0, 0.0])
        requests = {
            i: select([0.1, 0.2, 0.3], snapshot, range(3), 1, 0.5)
            for i in [5, 9]
        }
        self.assertEqual(requests, {5: [2], 9: [2]})
        updated = update_counts(counts, requests)
        self.assertEqual(updated, [0, 0, 2])
        self.assertEqual(counts, [0, 0, 0])
        self.assertEqual(select([0.1, 0.2, 0.3], popularity(updated), range(3), 1, 0.5), [1])

    def test_request_counts_and_withheld_share(self):
        # The third client never uploads. Its request still counts.
        updated = update_counts([0, 0, 0, 0], {1: [0, 2, 3], 2: [1, 3], 3: [1, 1]})
        self.assertEqual(updated, [1, 2, 1, 2])
        self.assertEqual(popularity(updated), [1 / 6, 2 / 6, 1 / 6, 2 / 6])
        # Expert 2 is withheld but its counts remain in the denominator.
        shares = popularity([1, 0, 9])
        self.assertEqual(shares, [0.1, 0.0, 0.9])
        self.assertEqual(select([0.3, 0.1, 99.0], shares, [0, 1], 1, 0.5), [0])

    def test_raw_scale_endpoints_and_ties(self):
        a, p = [-0.5, 2, 2], [0, 0.75, 0.25]
        self.assertEqual(selection_scores(a, p, 0.5), [-0.25, 0.625, 0.875])
        self.assertEqual(select(a, p, [2, 1, 0], 2, 1), [1, 2])
        self.assertEqual(select(a, p, [2, 1, 0], 2, 0), [0, 2])
        self.assertEqual(select(a, p, [2, 1, 0], 2, 0.5), [2, 1])
        self.assertEqual(select(a, p, [2], 0, 0.5), [])

    def test_large_affinity_gap_can_dominate_popularity(self):
        self.assertEqual(select([1, 0], [1, 0], [0, 1], 1, 0.9), [0])

    def test_normalized_ranking_and_subset_bound(self):
        a, p = [0.2, 0.24, -0.2, -0.3, 7], popularity([1, 12, 1, 0, 6])
        eligible = [0, 1, 2, 3]
        for weight in (0.1, 0.5, 0.9):
            rho = (1 - weight) / weight
            normalized = [x - rho * y for x, y in zip(a, p)]
            for k in range(len(eligible) + 1):
                selected = select(a, p, eligible, k, weight)
                plain = select(a, p, eligible, k, 1.0)
                optimum = max(
                    fsum(normalized[m] for m in group)
                    for group in combinations(eligible, k)
                )
                self.assertAlmostEqual(fsum(normalized[m] for m in selected), optimum)
                loss = fsum(a[m] for m in plain) - fsum(a[m] for m in selected)
                saved = fsum(p[m] for m in plain) - fsum(p[m] for m in selected)
                self.assertGreaterEqual(loss, -1e-12)
                self.assertLessEqual(loss, rho * saved + 1e-12)
                self.assertLessEqual(rho * saved, rho + 1e-12)

    def test_out_of_range_and_invalid_ids(self):
        with self.assertRaises(ValueError):
            update_counts([1, 2], {8: [-1]})
        with self.assertRaises(ValueError):
            popularity([1, -1])
        for ids, budget, weight in [([0, 0], 2, 0.5), ([], 0, 1), ([1], 1, 2), ([2], 1, 1)]:
            with self.assertRaises(ValueError):
                select([0.1, 0.2], [0.0, 1.0], ids, budget, weight)


class EligibilityTests(unittest.TestCase):
    def test_distinct_clients_and_recovery_by_regrouping(self):
        contributors = {0: [1, 1], 1: [1], 2: [2, 3]}
        self.assertEqual(eligible_experts(["a", "a", "b"], contributors, 2), [2])
        # No requests for 0 and 1. Reclassification lets 0 rejoin via 2.
        self.assertEqual(eligible_experts(["b", "a", "b"], {2: [2, 3]}, 2), [0, 2])

    def test_union_across_heads_and_empty_round(self):
        profiles = [("image", 512), ("image", 512), ("other", 512)]
        self.assertEqual(eligible_experts(profiles, {0: [4], 1: [8]}, 2), [0, 1])
        self.assertEqual(eligible_experts(profiles, {}, 1), [])
        with self.assertRaises(ValueError):
            eligible_experts(profiles, {}, 0)
        with self.assertRaises(ValueError):
            eligible_experts(profiles, {3: [0]}, 1)


if __name__ == "__main__":
    unittest.main()
