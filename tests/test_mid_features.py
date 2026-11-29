import unittest

import torch
from torch.nn import functional as F

from sku_embedding.mobilenetv3_embedding import MID_FEATURE_CHANNELS, MobileNetV3EmbeddingClassifier


class MidFeaturesTest(unittest.TestCase):
    def test_adding_the_branch_preserves_embedding_and_initialization_rng(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(5)
            original = MobileNetV3EmbeddingClassifier(3, pretrained=False).eval()
            original_rng = torch.get_rng_state()
            torch.manual_seed(5)
            expanded = MobileNetV3EmbeddingClassifier(3, pretrained=False, mid_features=True).eval()
            torch.testing.assert_close(torch.get_rng_state(), original_rng)

        expanded.load_single_scale_weights(original.state_dict())
        old_weights = original.embedding_head[0].weight
        new_weights = expanded.embedding_head[0].weight
        self.assertEqual(new_weights.shape, (256, 1072))
        torch.testing.assert_close(new_weights[:, :original.feature_dim], old_weights)
        self.assertEqual(new_weights[:, -MID_FEATURE_CHANNELS:].count_nonzero().item(), 0)

        inputs = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(8))
        torch.testing.assert_close(expanded.extract_embedding(inputs), original.extract_embedding(inputs),
                                   rtol=1e-5, atol=1e-6)

    def test_new_projection_columns_receive_gradients(self):
        model = MobileNetV3EmbeddingClassifier(3, pretrained=False, mid_features=True)
        inputs = torch.randn(3, 3, 64, 64, generator=torch.Generator().manual_seed(8))
        logits, embeddings = model(inputs)
        loss = F.cross_entropy(logits, torch.tensor([0, 1, 2]))
        loss.backward()
        branch_gradient = model.embedding_head[0].weight.grad[:, -MID_FEATURE_CHANNELS:]
        self.assertEqual(embeddings.shape, (3, 256))
        self.assertTrue(branch_gradient.isfinite().all())
        self.assertGreater(branch_gradient.abs().sum().item(), 0)
