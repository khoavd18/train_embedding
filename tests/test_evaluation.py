import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

from sku_embedding.dataset import Sample
from sku_embedding.evaluation import evaluate, recall_metrics, retrieval_summary
from sku_embedding.lighting import LIGHTING_TO_INDEX
from sku_embedding.supervision import TrainingSupervision


class _StubModel:
    def __init__(self, embedding_map: dict[int, list[float]]) -> None:
        self.embedding_map = embedding_map

    def eval(self) -> "_StubModel":
        return self

    def extract_embedding(self, images: torch.Tensor) -> torch.Tensor:
        rows = []
        for idx in images[:, 0, 0, 0].round().to(torch.int64).tolist():
            rows.append(self.embedding_map[idx])
        return torch.nn.functional.normalize(torch.tensor(rows, dtype=torch.float32), dim=1)


class EvaluationMetricsTest(unittest.TestCase):
    def test_recall_metrics_and_summary_include_recall_at_3(self):
        # 3 lighting conditions x 3 SKUs = 9 bins
        skus = ["10000001", "10000002", "10000003"]
        counts = torch.tensor([2, 2, 0, 0, 0, 1, 0, 0, 0], dtype=torch.int64)
        hits_1 = torch.tensor([1, 0, 0, 0, 0, 1, 0, 0, 0], dtype=torch.int64)
        hits_3 = torch.tensor([2, 1, 0, 0, 0, 1, 0, 0, 0], dtype=torch.int64)
        hits_5 = torch.tensor([2, 2, 0, 0, 0, 1, 0, 0, 0], dtype=torch.int64)

        overall = recall_metrics(counts, hits_1, hits_3, hits_5)
        self.assertEqual(overall["queries"], 5)
        self.assertAlmostEqual(overall["macro_recall_at_1"], (0.5 + 0.0 + 1.0) / 3.0)
        self.assertAlmostEqual(overall["macro_recall_at_3"], (1.0 + 0.5 + 1.0) / 3.0)
        self.assertAlmostEqual(overall["micro_recall_at_3"], 4.0 / 5.0)

        summary = retrieval_summary(skus, counts, hits_1, hits_3, hits_5)
        self.assertEqual(summary["effective_k_for_recall_at_3"], 3)
        self.assertAlmostEqual(summary["per_sku"]["10000002"]["recall_at_3"], 0.5)

    def test_evaluate_handles_small_sku_count_and_same_brand_recall_at_3(self):
        # 4 SKUs across 2 brands: A0/A1 (BrandA), B0/B1 (BrandB)
        skus = ["10000001", "10000002", "20000001", "20000002"]
        brands = {"10000001": "BrandA", "10000002": "BrandA", "20000001": "BrandB", "20000002": "BrandB"}
        # Orthogonal basis vectors + small perturbation:
        # Gallery IDs 0..3 -> targets 0..3
        # Query ID 10 -> target 0 (10000001), placed 2nd overall and 1st in BrandA? Put it 4th overall, 2nd in BrandA!
        emb_map = {
            0: [1.0, 0.0, 0.0, 0.0],
            1: [0.0, 1.0, 0.0, 0.0],
            2: [0.0, 0.0, 1.0, 0.0],
            3: [0.0, 0.0, 0.0, 1.0],
            # scores against gallery [0,1,2,3]: [0.1, 0.2, 0.8, 0.9] -> full rank: [3,2,1,0] (not in top3),
            # same-brand (BrandA={0,1}) rank: [1,0] (IS in top3 -> rank 2!)
            10: [0.1, 0.2, 0.8, 0.9],
            # scores against gallery: [0.95, 0.1, 0.0, 0.0] -> rank 1 in both
            11: [0.95, 0.1, 0.0, 0.0],
        }
        gallery_loader = [
            (torch.tensor([0, 1, 2, 3], dtype=torch.float32).view(4, 1, 1, 1), torch.tensor([0, 1, 2, 3]))
        ]
        valid_loader = [
            (
                torch.tensor([10, 11], dtype=torch.float32).view(2, 1, 1, 1),
                torch.tensor([0, 0]),
                torch.tensor([LIGHTING_TO_INDEX["unknown"], LIGHTING_TO_INDEX["store_led"]]),
            )
        ]
        report = evaluate(_StubModel(emb_map), gallery_loader, valid_loader, skus, torch.device("cpu"), sku_brands=brands)
        self.assertAlmostEqual(report["macro_recall_at_1"], 0.5)
        self.assertAlmostEqual(report["macro_recall_at_3"], 0.5)
        self.assertAlmostEqual(report["same_brand"]["macro_recall_at_1"], 0.5)
        self.assertAlmostEqual(report["same_brand"]["macro_recall_at_3"], 1.0)
        self.assertAlmostEqual(report["same_brand"]["per_sku"]["10000001"]["recall_at_3"], 1.0)


if __name__ == "__main__":
    unittest.main()
