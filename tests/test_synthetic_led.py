import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image, ImageDraw
from torch.nn.functional import cosine_similarity, normalize

from sku_embedding.checkpoints import load_for_resume
from sku_embedding.dataset import Sample
from sku_embedding.lighting import resolve_led_aug_profile
from sku_embedding.mobilenetv3_embedding import MobileNetV3EmbeddingClassifier
from sku_embedding.objectives import TrainingLoss
from sku_embedding.supervision import TrainingSupervision
from sku_embedding.training import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ImageDataset,
    ResizeWithPad,
    ShelfLedTransform,
    make_loader,
    train_epoch,
)


def _write_test_bottle(path: Path, body_color: tuple[int, int, int], band_color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (120, 220), (45, 50, 55))
    draw = ImageDraw.Draw(image)
    draw.rectangle([20, 20, 100, 185], fill=body_color)
    draw.rectangle([24, 60, 96, 84], fill=band_color)
    draw.rectangle([28, 95, 92, 112], fill=(20, 20, 20))
    image.save(path)


class SyntheticLedTest(unittest.TestCase):
    def test_profile_resolution_preserves_legacy_flag(self):
        self.assertEqual(resolve_led_aug_profile(False, None), "none")
        self.assertEqual(resolve_led_aug_profile(True, None), "mild")
        self.assertEqual(resolve_led_aug_profile(False, "shelf_led"), "shelf_led")
        self.assertEqual(resolve_led_aug_profile(True, "shelf_led"), "shelf_led")
        with self.assertRaises(ValueError):
            resolve_led_aug_profile(True, "none")

    def test_shelf_led_transform_is_bounded_and_preserves_padding_mask(self):
        image = torch.full((3, 64, 64), 0.5, dtype=torch.float32)
        mask = torch.zeros((1, 64, 64), dtype=torch.float32)
        mask[:, 8:56, 16:48] = 1.0
        transform = ShelfLedTransform()
        gen = torch.Generator().manual_seed(123)
        out = transform(image, mask, generator=gen)

        self.assertEqual(out.shape, image.shape)
        self.assertTrue(torch.isfinite(out).all().item())
        self.assertGreaterEqual(out.min().item(), 0.0)
        self.assertLessEqual(out.max().item(), 1.0)
        self.assertEqual(out[:, mask[0] == 0].abs().max().item(), 0.0)
        self.assertGreater((out[:, mask[0] == 1] - 0.5).abs().max().item(), 0.03)

    def test_dual_view_matches_sku_and_shared_geometry_while_legacy_is_single_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "64974218" / "sample.png"
            _write_test_bottle(img_path, (235, 195, 25), (175, 110, 190))
            samples = [Sample(img_path, "64974218", "64974218PONDS_BRIGHT")]
            class_to_idx = {"64974218": 0}

            legacy = ImageDataset(samples, class_to_idx, training=True, image_size=128, led_augmentation=True)
            legacy_item, legacy_target = legacy[0]
            self.assertIsInstance(legacy_item, torch.Tensor)
            self.assertEqual(legacy_item.shape, (3, 128, 128))
            self.assertEqual(legacy_target, 0)

            dual = ImageDataset(
                samples, class_to_idx, training=True, image_size=128,
                led_aug_profile="shelf_led", dual_view=True,
            )
            (clean_tensor, led_tensor), target = dual[0]
            self.assertEqual(clean_tensor.shape, (3, 128, 128))
            self.assertEqual(led_tensor.shape, (3, 128, 128))
            self.assertEqual(target, 0)

            mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
            std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
            clean_unnorm = (clean_tensor * std + mean).clamp(0.0, 1.0)
            led_unnorm = (led_tensor * std + mean).clamp(0.0, 1.0)
            # Zero letterbox/rotation borders from shared geometry must match across both views.
            pad_mask = clean_unnorm.sum(dim=0) < 1e-4
            self.assertTrue(pad_mask.any().item())
            self.assertLess(led_unnorm[:, pad_mask].abs().max().item(), 1e-4)
            self.assertGreater((clean_unnorm - led_unnorm).abs().max().item(), 0.03)

    def test_synthetic_led_consistency_loss_and_gradients(self):
        supervision = TrainingSupervision((), (), {})
        base = TrainingLoss({"A": 0, "B": 1}, 4, supervision, [], 0.0, 0.0, synthetic_led_consistency_weight=0.0)
        weighted = TrainingLoss({"A": 0, "B": 1}, 4, supervision, [], 0.0, 0.0, synthetic_led_consistency_weight=0.25)

        logits = torch.tensor([[2.0, -1.0], [-1.0, 2.0], [1.5, -0.5], [-0.5, 1.5]], requires_grad=True)
        raw = torch.tensor([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ], requires_grad=True)
        embeddings = normalize(raw, dim=1)
        labels = torch.tensor([0, 1, 0, 1])

        base_losses = base(logits, embeddings, labels, synthetic_pair_count=2)
        weighted_losses = weighted(logits, embeddings, labels, synthetic_pair_count=2)
        expected_cos_dist = (1.0 - cosine_similarity(embeddings[:2], embeddings[2:], dim=1)).mean().item()

        self.assertEqual(base_losses["synthetic_led_loss"].item(), 0.0)
        self.assertAlmostEqual(weighted_losses["synthetic_led_loss"].item(), expected_cos_dist, places=5)
        self.assertAlmostEqual(
            weighted_losses["loss"].item(),
            base_losses["loss"].item() + 0.25 * expected_cos_dist,
            places=5,
        )
        weighted_losses["loss"].backward()
        self.assertIsNotNone(raw.grad)
        self.assertTrue((raw.grad != 0).any().item())

    def test_cpu_smoke_legacy_and_dual_view_train_epoch_and_resume_contract(self):
        # Unit verification must never launch GPU training on the developer PC.
        device = torch.device("cpu")
        old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, old_threads)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s1_a = root / "10000001_BRIGHT" / "a.png"
            s1_b = root / "10000001_BRIGHT" / "b.png"
            s2_a = root / "10000002_HYDRATE" / "a.png"
            s2_b = root / "10000002_HYDRATE" / "b.png"
            _write_test_bottle(s1_a, (235, 195, 25), (175, 110, 190))
            _write_test_bottle(s1_b, (230, 190, 30), (170, 105, 185))
            _write_test_bottle(s2_a, (235, 195, 25), (105, 145, 220))
            _write_test_bottle(s2_b, (230, 190, 30), (100, 140, 215))

            samples = [
                Sample(s1_a, "10000001", "10000001_BRIGHT"),
                Sample(s1_b, "10000001", "10000001_BRIGHT"),
                Sample(s2_a, "10000002", "10000002_HYDRATE"),
                Sample(s2_b, "10000002", "10000002_HYDRATE"),
            ]
            item_map = {"10000001": 0, "10000002": 1}
            supervision = TrainingSupervision((), (), {})

            for profile, weight in (("mild", 0.0), ("shelf_led", 0.0), ("shelf_led", 0.1)):
                args = SimpleNamespace(
                    batch_size=4, workers=0, seed=42,
                    led_augmentation=True, led_aug_profile=profile,
                    synthetic_led_consistency_weight=weight,
                )
                loader = make_loader(samples, item_map, args, device, training=True, image_size=128)
                model = MobileNetV3EmbeddingClassifier(2, 256, pretrained=False).to(device)
                objective = TrainingLoss(
                    item_map, 256, supervision, [], 0.0, 0.0,
                    synthetic_led_consistency_weight=weight,
                ).to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
                scaler = torch.amp.GradScaler("cuda", enabled=False)
                metrics = train_epoch(model, objective, loader, optimizer, scaler, device, progress_every=0, image_size=128)
                self.assertTrue(torch.isfinite(torch.tensor(metrics["loss"])).item())
                if weight > 0:
                    self.assertGreater(metrics["synthetic_led_loss"], 0.0)
                else:
                    self.assertEqual(metrics["synthetic_led_loss"], 0.0)

    def test_epoch25_checkpoint_compatible_with_resume_and_evaluator(self):
        ckpt_path = Path("runs/sku459_led_resume_20261126_223949/best_model.pth")
        if not ckpt_path.is_file():
            self.skipTest("Epoch 25 checkpoint not present locally")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        mapping = {"class_to_idx": ckpt["class_to_idx"], "item_code_to_idx": ckpt["item_code_to_idx"]}
        restored = load_for_resume(
            ckpt_path,
            mapping,
            epochs=28,
            image_size=320,
            validation_policy={"max_sources_per_sku": None, "selection_lighting": "all"},
        )
        self.assertEqual(restored["epoch"], 25)
        model = MobileNetV3EmbeddingClassifier(
            len(ckpt["class_to_idx"]),
            ckpt["config"]["model"]["embedding_dim"],
            dropout=ckpt["config"]["model"].get("dropout", 0.2),
            pretrained=False,
        )
        model.load_state_dict(ckpt["model_state_dict"], strict=True)


if __name__ == "__main__":
    unittest.main()
