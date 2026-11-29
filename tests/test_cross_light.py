import unittest
from pathlib import Path

import torch
from torch.nn.functional import normalize
from torch.utils.data import BatchSampler

from sku_embedding.dataset import Sample
from sku_embedding.lighting import LIGHTING_TO_INDEX
from sku_embedding.objectives import LightingPairBatchSampler, TrainingLoss
from sku_embedding.supervision import TrainingSupervision


class CrossLightTest(unittest.TestCase):
    def test_sampler_keeps_regular_batches_and_limits_pair_reuse(self):
        labels = [("A", "neutral"), ("A", "neutral"), ("B", "neutral"),
                  ("C", "unknown"), ("A", "store_led"), ("B", "store_led")]
        samples = [Sample(Path(str(i)), sku, sku, lighting=light) for i, (sku, light) in enumerate(labels)]
        base = BatchSampler(range(len(samples)), batch_size=3, drop_last=False)
        sampler = LightingPairBatchSampler(base, samples, batch_size=3, seed=7)
        batches = list(sampler)

        self.assertEqual(len(batches), len(sampler))
        self.assertEqual([batch for batch in batches if len(batch) == 3], list(base))
        pairs = [tuple(labels[index] for index in batch) for batch in batches if len(batch) == 2]
        self.assertCountEqual(pairs, [(("A", "neutral"), ("A", "store_led")),
                                      (("B", "neutral"), ("B", "store_led"))])

    def test_loss_uses_only_known_lighting_pairs_within_the_same_sku(self):
        supervision = TrainingSupervision((), (), {})
        base = TrainingLoss({"A": 0, "B": 1}, 2, supervision, [], 0.0, 0.0)
        paired = TrainingLoss({"A": 0, "B": 1}, 2, supervision, [], 0.0, 0.0, cross_light_weight=0.2)
        logits = torch.zeros(4, 2)
        labels = torch.tensor([0, 0, 1, 0])
        lighting = torch.tensor([LIGHTING_TO_INDEX[value] for value in ("neutral", "store_led", "store_led", "unknown")])
        raw = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]], requires_grad=True)
        embeddings = normalize(raw, dim=1)

        losses = paired(logits, embeddings, labels, lighting)
        self.assertAlmostEqual(losses["cross_light_loss"].item(), 1.0)
        self.assertAlmostEqual(losses["loss"].item(), base(logits, embeddings, labels)["loss"].item() + 0.2)
        losses["cross_light_loss"].backward()
        self.assertTrue((raw.grad[:2] != 0).any().item())
        self.assertTrue((raw.grad[2:] == 0).all().item())

        no_pair = paired(logits[:1], embeddings[:1], labels[:1], lighting[:1])
        self.assertEqual(no_pair["cross_light_loss"].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
