import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from sku_embedding.mobilenetv3_embedding import MobileNetV3EmbeddingClassifier


class CosineClassifierTest(unittest.TestCase):
    def test_training_uses_normalized_prototypes_and_updates_projection(self):
        scale = 12.0
        model = MobileNetV3EmbeddingClassifier(3, 16, dropout=0.0, pretrained=False, cosine_scale=scale)
        features = torch.randn(4, model.feature_dim, generator=torch.Generator().manual_seed(7))
        targets = torch.tensor([0, 1, 2, 0])

        with patch.object(model, "forward_features", return_value=features):
            logits, vectors = model(torch.empty(0))

        expected = scale * F.linear(vectors, F.normalize(model.classifier[1].weight, dim=1))
        torch.testing.assert_close(logits, expected)
        F.cross_entropy(logits, targets).backward()
        self.assertTrue(model.embedding_head[0].weight.grad.isfinite().all())
        self.assertGreater(model.embedding_head[0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.classifier[1].weight.grad.abs().sum().item(), 0.0)
        self.assertIsNone(model.classifier[1].bias.grad)

    def test_checkpoint_layout_and_inference_match_linear_head(self):
        linear = MobileNetV3EmbeddingClassifier(3, 16, pretrained=False).eval()
        cosine = MobileNetV3EmbeddingClassifier(3, 16, pretrained=False, cosine_scale=12.0).eval()
        cosine.load_state_dict(linear.state_dict(), strict=True)
        features = torch.randn(4, linear.feature_dim, generator=torch.Generator().manual_seed(7))
        placeholder = torch.empty(0)

        with patch.object(linear, "forward_features", return_value=features):
            expected = linear.extract_embedding(placeholder)
        with patch.object(cosine, "forward_features", return_value=features):
            actual = cosine.extract_embedding(placeholder)

        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
