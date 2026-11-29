import unittest

import torch
from torch.nn import functional as F

from sku_embedding.mobilenetv3_embedding import AvgGeMPool


class AvgGeMPoolTest(unittest.TestCase):
    def setUp(self):
        self.pool = AvgGeMPool()
        self.features = torch.tensor([[[[-4.0, 1.0], [2.0, 3.0]], [[-1.0, -2.0], [-3.0, -4.0]]]])

    def test_zero_mix_exactly_matches_signed_average_and_receives_gradient(self):
        average = F.adaptive_avg_pool2d(self.features, 1)
        pooled = self.pool(self.features)
        torch.testing.assert_close(pooled, average, rtol=0, atol=0)

        pooled.sum().backward()
        self.assertTrue(self.pool.mix.grad.isfinite().item())
        self.assertGreater(self.pool.mix.grad.item(), 0.0)

    def test_full_mix_matches_gem_with_half_precision_inputs(self):
        with torch.no_grad():
            self.pool.mix.fill_(1.0)
        pooled = self.pool(self.features.half())
        expected = torch.tensor([[[[9.0 ** (1 / 3)]], [[1e-6]]]], dtype=torch.float16)
        torch.testing.assert_close(pooled, expected, rtol=0, atol=0)
