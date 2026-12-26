import json
import unittest

import torch

from ff_run.loss import masked_ff_bce
from ff_run.metrics import OccupancyMetrics


class TestOccupancy(unittest.TestCase):
    def setUp(self):
        self.a = torch.zeros(1024, 8, 3)
        self.a[..., 0] = 4
        self.c = self.a[None].repeat(2, 1, 1, 1)
        self.state = torch.zeros(2, 9, 128, 256, dtype=torch.int8)
        self.state[:, 1, 16, 128:130] = torch.tensor([1, -1])
        self.state[:, 2, 16, 128] = -1
        self.z = self.state.float() * -10
        self.readable = torch.ones(2, 9, dtype=torch.bool)

    def report(self, split=2):
        metrics = OccupancyMetrics(self.a, 9)
        for i in range(0, 2, split):
            idx = slice(i, i + split)
            result = masked_ff_bce(self.z[idx], self.state[idx], self.c[idx])
            metrics.update(self.z[idx], dict(ff_state=self.state[idx], ff_readable_mask=self.readable[idx]), result)
        rows = metrics.report()
        json.dumps(rows, allow_nan=False)
        return rows

    def test_perfect_occupancy_and_empty_horizons(self):
        rows = self.report()
        self.assertEqual(rows, self.report(1))
        self.assertEqual(rows[0]["region_iou"], 1)
        for name in ("dynamic", "fixed"):
            for key in ("ap", "precision", "recall"):
                self.assertEqual(rows[0][name][key], 1)
            self.assertIsNone(rows[1][name]["ap"])
            self.assertIsNone(rows[1][name]["recall"])
            self.assertIsNone(rows[2][name]["bce"])
        self.assertIsNone(rows[2]["known_iou"])

    def test_drift_and_all_free_prediction(self):
        self.c[1, :, 0, 0] = 12
        self.z.fill_(10)
        row = self.report()[0]
        self.assertEqual(row["occupied_removed"], 1)
        self.assertEqual(row["known_iou"], .5)
        self.assertEqual(row["fixed"]["valid"], 4)
        self.assertEqual(row["dynamic"]["valid"], 2)
        self.assertEqual(row["fixed"]["recall"], 0)
        self.assertIsNone(row["fixed"]["precision"])
        self.assertEqual(row["fixed"]["ap"], .5)
