import math
import unittest

import torch

from ff_run.loss import FFConfig, future_region, masked_ff_bce


class TestFFLoss(unittest.TestCase):
    def setUp(self):
        self.c = torch.zeros(2, 1024, 8, 3)
        self.c[..., 0] = 32.0
        self.y = torch.zeros(2, 9, 128, 256, dtype=torch.int8)
        self.z = torch.zeros_like(self.y, dtype=torch.float32, requires_grad=True)

    def test_projection_edges_duplicates_and_scene_isolation(self):
        self.c[0, :5, 1, :2] = torch.tensor([[0, -32], [0, -32], [0, 32], [-0.1, 0], [1, -1.e-8]])
        self.c[1, :, 7, :2] = torch.tensor([8, 4])
        p = future_region(self.c, 1)
        self.assertEqual(p.nonzero().tolist(), [[0, 1, 0, 0], [0, 1, 4, 127], [1, 7, 32, 144]])
        r = future_region(self.c)
        self.assertEqual(int(r.sum()), 25 + 81 + 81)
        for i in range(2):
            self.assertTrue(torch.equal(r[i], future_region(self.c[i:i+1])[0]))
        for bad_k in (0, -1, 8, 9.0, True):
            with self.assertRaises(ValueError):
                future_region(self.c, bad_k)

    def test_gradient_polarity_unknown_center_and_weights(self):
        self.c[0, :, 1, :2] = torch.tensor([10, 0])
        self.c.requires_grad_()
        self.y[0, :, 40, 129:131] = torch.tensor([1, -1])
        self.y[0, :, 40, 134] = 1
        for weight in (1., 4.):
            loss = masked_ff_bce(self.z, self.y, self.c, FFConfig(ff_occupied_weight=weight))
            self.assertAlmostEqual(loss.current.item(), math.log(2), places=6)
            self.assertAlmostEqual(loss.future.item(), math.log(2), places=6)
            self.assertEqual(loss.mask.sum().item(), 3 + 2)
            self.z.grad = None
            (loss.current + loss.future).backward()
            self.assertIsNone(self.c.grad)
            g = self.z.grad
            self.assertEqual(g.nonzero().shape[0], 5)
            self.assertGreater(g[0, 2, 40, 129], 0)
            for k, ratio in [(0, 1), (2, weight)]:
                self.assertAlmostEqual(float(-g[0, k, 40, 129] / g[0, k, 40, 130]), ratio)

    def test_empty_slots_are_differentiable(self):
        for dtype in (torch.float16, torch.float32):
            z = self.z.detach().to(dtype).requires_grad_()
            for y, c in [(self.y, self.c * 0), (self.y + 1, self.c)]:
                loss = masked_ff_bce(z, y, c)
                self.assertEqual(loss.future.item(), 0)
                self.assertEqual(int(torch.autograd.grad(loss.future, z)[0].count_nonzero()), 0)

    def test_equal_slot_weight_after_cell_mean(self):
        self.c.zero_()
        self.y[0, 1, 0, 128] = 1
        self.y[:, 6, 0, 128:130] = 1
        self.z.detach()[0, 1] = 2.
        self.z.detach()[0, 6] = 1.
        expected = (math.log1p(math.exp(2.)) + (math.log1p(math.exp(1.)) + math.log(2)) / 2) / 2
        self.assertAlmostEqual(masked_ff_bce(self.z, self.y, self.c).future.item(), expected, places=6)

    def test_nonfinite_and_extreme_coordinates_never_rasterize(self):
        nan, inf = float("nan"), float("inf")
        bad = torch.tensor([
            [nan, 0.0], [0.0, nan], [nan, nan],
            [inf, 0.0], [-inf, 0.0], [0.0, inf], [0.0, -inf],
            [1e20, 0.0], [-1e20, 0.0], [0.0, 1e38], [0.0, -1e38],
        ], dtype=torch.float32)
        self.c[0, :len(bad), 0, :2] = bad
        self.c[0, len(bad), 0, :2] = torch.tensor([4.0, 2.0])
        self.c[0, len(bad), 0, 2] = nan  # heading is unused by future_region
        self.c[1, :, :, :2] = nan

        p = future_region(self.c, 1)
        self.assertEqual(p.nonzero().tolist(), [[0, 0, 16, 136]])
        r = future_region(self.c, 9)
        self.assertEqual(int(r[0, 0].sum()), 81)
        self.assertFalse(r[1].any())

        # All-NaN candidates must leave current loss intact and future loss finite zero with zero grad.
        all_nan = torch.full((2, 1024, 8, 3), nan, dtype=torch.float32, requires_grad=True)
        self.y[:, :, 0, 128] = 1
        loss = masked_ff_bce(self.z, self.y, all_nan)
        self.assertAlmostEqual(loss.current.item(), math.log(2), places=6)
        self.assertEqual(loss.future.item(), 0.0)
        self.assertFalse(loss.region.any())
        self.assertFalse(loss.mask[:, 1:].any())
        (loss.current + loss.future).backward()
        self.assertIsNone(all_nan.grad)
        self.assertTrue(torch.isfinite(self.z.grad).all())
        self.assertEqual(int(self.z.grad[:, 1:].count_nonzero()), 0)
        self.assertGreater(int(self.z.grad[:, 0].count_nonzero()), 0)
