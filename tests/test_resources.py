"""Protocol scheduling checks with no datasets, timers, or accelerators."""

import json
import random
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from utils.config import ROOT, load_config
from utils.resources import build_schedule


class ScheduleTest(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(ROOT / "configs" / "smoke.yaml")
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "trace.json"

    def schedule(self, trace, **kwargs):
        self.path.write_text(json.dumps(trace), encoding="utf-8")
        return build_schedule(replace(self.cfg, trace=str(self.path), **kwargs))

    def test_defaults(self):
        plans = build_schedule(replace(self.cfg, resources=None))
        self.assertEqual(len(plans), 3)
        self.assertEqual(plans[0].resources, {i: (float(i + 1),) * 3 for i in range(3)})
        self.assertEqual(plans[0].epochs, {i: 1 for i in range(3)})
        self.assertEqual(plans[0].delays, {i: 0.0 for i in range(3)})
        self.assertEqual(plans[0].failed, set())
        self.assertIsNone(plans[0].profiles_after)
        plans[0].failed.add(1)
        self.assertFalse(plans[1].failed)

    def test_seeded_participation_and_resume(self):
        state = random.getstate()
        cfg = replace(self.cfg, rounds=12, participants=2)
        plans = build_schedule(cfg)
        self.assertEqual(random.getstate(), state)
        self.assertEqual(plans[:3], build_schedule(replace(cfg, rounds=3)))
        self.assertEqual(plans, build_schedule(cfg))
        self.assertNotEqual(plans, build_schedule(replace(cfg, seed=9001)))
        for plan in plans:
            self.assertEqual(len(plan.resources), 2)
            self.assertEqual(list(plan.resources), sorted(plan.resources))
            self.assertEqual(plan.resources.keys(), plan.epochs.keys())
            self.assertEqual(plan.resources.keys(), plan.delays.keys())
        trace = {"1": {"participants": [0]}, "12": {"participants": [2]}}
        short = self.schedule(trace, participants=2)
        long = self.schedule(trace, participants=2, rounds=12)
        self.assertEqual(short, long[:3])
        self.assertEqual(long[1:-1], plans[1:-1])
        self.assertEqual(list(long[-1].resources), [2])

    def test_partial_overrides_and_profiles(self):
        profiles = [{"example": i} for i in range(self.cfg.experts)]
        trace = {"2": {
            "participants": [2, 0],
            "resources": {"0": [2.5, 3, 2], "1": [20, 20, 20]},
            "epochs": {"2": 5},
            "delays": {"0": 0.3},
            "failed": [2],
            "profiles_after": profiles,
        }}
        first, second, third = self.schedule(trace)
        self.assertEqual(first, third)
        self.assertEqual(first.resources[0], (3, 3, 3))
        self.assertEqual(second.resources, {0: (2.5, 3, 2), 2: (1, 1, 1)})
        self.assertEqual(second.epochs, {0: 1, 2: 5})
        self.assertEqual(second.delays, {0: 0.3, 2: 0})
        self.assertEqual(second.failed, {2})
        self.assertEqual(second.profiles_after, profiles)

    def test_reject_invalid_trace(self):
        for entry in (
            [], {"unknown": {}}, {"participants": []}, {"participants": [2, 2]},
            {"participants": [True]}, {"participants": [-1]}, {"participants": [3]},
            {"participants": [1], "failed": [0]}, {"failed": [0, 0]},
            {"epochs": {"3": 1}}, {"epochs": {"2": 0}}, {"epochs": {"1": 1.5}},
            {"delays": [1]}, {"delays": {"0": -0.1}}, {"delays": {"1": float("nan")}},
            {"resources": {"0": [1, 2]}}, {"resources": {"2": [-1, 2, 1]}},
            {"resources": {"1": [1, 0, 2]}, "participants": [1]},
            {"profiles_after": [{}]}, {"profiles_after": [1, 2, 3, 4]},
        ):
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                self.schedule({"2": entry})
        for malformed in ([], {"0": {}}, {"01": {}}, {"-1": {}}, {"99": {"failed": [3]}}):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                self.schedule(malformed)
        self.path.write_text('{"1":{},"1":{}}', encoding="utf-8")
        with self.assertRaises(ValueError):
            build_schedule(replace(self.cfg, trace=str(self.path)))


if __name__ == "__main__":
    unittest.main()
