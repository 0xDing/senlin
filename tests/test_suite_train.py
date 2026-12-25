import math
import unittest

import numpy as np

from scripts.suite_forecast import extrapolate, point
from scripts.suite_report import task_contrast
from scripts.suite_train import BUDGETS, SHAPES, Job, flops, jobs


class SuiteTrainingTests(unittest.TestCase):
    def test_shared_clock(self):
        for size in SHAPES:
            a, b = (Job(arm, size=size) for arm in "AB")
            self.assertEqual(a.milestones, b.milestones)
            self.assertEqual(a.rate(1), b.rate(1))
            for n in BUDGETS:
                step = point(a, n)
                if step > 750:
                    self.assertEqual((size, n), (39, 750))
                    continue
                self.assertIn(step, a.milestones)
                self.assertLess(abs(step * flops(size) / (n * flops(100)) - 1), 0.008)
        for n in BUDGETS:
            self.assertIn(
                round(n * flops(100) / flops(100, True)), Job("SR").milestones
            )

    def test_horizon_and_grid(self):
        short, long = Job("B", horizon=300), Job("B")
        for n in (1, 24, 150, 180):
            self.assertEqual(short.rate(n), long.rate(n))
        self.assertAlmostEqual(short.rate(300), 0.2 * long.rate(300))
        self.assertAlmostEqual(short.rate(300), long.rate(750))
        runs = [
            j.name
            for stage in ("main", "rates", "packed", "scale")
            for j in jobs(stage)
        ]
        self.assertEqual(len(runs), 30)
        self.assertEqual(len(set(runs)), 30)
        self.assertFalse(any(name.startswith("494-") for name in runs))

    def test_no_change_in_paired_scores(self):
        tasks = {"math": {"deltas": [-1, 1] * 32}}
        for d, n in zip(("zh", "en", "code"), (57, 31, 8), strict=True):
            tasks[d] = {"n": n, "deltas": [0] * n}
        for k in ("math", "natural"):
            p = {"tasks": tasks}
            for values in task_contrast(p, p, k).values():
                np.testing.assert_array_equal(values["all"], np.zeros(3))

    def test_extrapolation_uses_log_params(self):
        rows = [{"params": p, "gap": 0.12 * math.log(p) + 0.01} for p in [10, 100, 200]]
        fit = extrapolate(rows, 500)
        self.assertAlmostEqual(fit["log_linear"], 0.12 * math.log(500) + 0.01)
        self.assertAlmostEqual(fit["carry_201"], rows[-1]["gap"])
