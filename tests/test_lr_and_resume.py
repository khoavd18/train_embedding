"""Tests for CLI LR controls, cosine decay scheduling, and resume optimizer/scheduler persistence."""

from __future__ import annotations

import contextlib
import io
import json
import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sku_embedding import checkpoints, train_cli, training
from sku_embedding.dataset import Sample
from sku_embedding.lr_schedule import (
    DEFAULT_BACKBONE_LR,
    DEFAULT_HEAD_LR,
    DEFAULT_MIN_LR_RATIO,
    cosine_lr_multiplier,
)
from sku_embedding.supervision import TrainingSupervision


class DummyModel(nn.Module):
    def __init__(self, num_classes, embedding_dim, dropout=0.2, pretrained=False, **kwargs):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(4, 4))
        self.avgpool = nn.Identity()
        self.embedding_head = nn.Sequential(nn.Linear(4, embedding_dim))
        self.classifier = nn.Linear(embedding_dim, num_classes)
        self.feature_dim = 4
        self.frozen = False

    def freeze_backbone(self):
        self.frozen = True
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_last_blocks(self):
        self.frozen = False
        for param in self.backbone.parameters():
            param.requires_grad = True

    def forward(self, inputs):
        features = self.embedding_head(self.backbone(inputs))
        embeddings = nn.functional.normalize(features, p=2, dim=1)
        return self.classifier(features), embeddings


def _synthetic_validation(skus):
    return {
        "queries": len(skus),
        "macro_recall_at_1": 0.5,
        "macro_recall_at_3": 1.0,
        "macro_recall_at_5": 1.0,
        "micro_recall_at_1": 0.5,
        "micro_recall_at_3": 1.0,
        "micro_recall_at_5": 1.0,
        "per_sku": {
            code: {"queries": 1, "recall_at_1": 0.5, "recall_at_3": 1.0, "recall_at_5": 1.0}
            for code in skus
        },
        "by_lighting": {
            "store_led": {"queries": 0, "macro_recall_at_1": None, "micro_recall_at_1": None},
        },
    }


class LrScheduleAndResumeTests(unittest.TestCase):
    def _dataset_fixtures(self, root: Path):
        item_mapping = {"10000001": 0, "10000002": 1}
        samples = [
            Sample(root / "10000001_A/a.png", "10000001", "10000001_A"),
            Sample(root / "10000002_B/b.png", "10000002", "10000002_B"),
        ]
        splits = {"train": samples, "gallery": samples, "valid": samples}
        policy = {"max_sources_per_sku": None, "selection_lighting": "all"}
        report = {
            "train": {"images_per_sku": {"10000001": 1, "10000002": 1}},
            "gallery": {"images_per_sku": {"10000001": 1, "10000002": 1}},
            "validation_policy": policy,
        }
        supervision = TrainingSupervision((), (), {})
        return item_mapping, splits, policy, report, supervision

    def _run_synthetic_step(self, model, objective, loader, optimizer, scaler, device, **kwargs):
        inputs = torch.randn(2, 4, device=device)
        targets = torch.tensor([0, 1], dtype=torch.long, device=device)
        optimizer.zero_grad(set_to_none=True)
        logits, vectors = model(inputs)
        loss = nn.functional.cross_entropy(logits, targets)
        loss.backward()
        optimizer.step()
        return {
            "loss": float(loss.detach()),
            "sku_loss": float(loss.detach()),
            "keyword_loss": 0.0,
            "lookalike_loss": 0.0,
            "cross_light_loss": 0.0,
            "synthetic_led_loss": 0.0,
        }

    def test_cli_validates_lr_flags_and_records_defaults(self):
        for bad_args in (
            ["train.py", "--backbone-lr", "0"],
            ["train.py", "--head-lr", "-0.001"],
            ["train.py", "--min-lr-ratio", "1.5"],
            ["train.py", "--min-lr-ratio", "-0.1"],
        ):
            with (
                self.subTest(bad_args=bad_args),
                patch("sys.argv", bad_args),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as exc,
            ):
                train_cli.main()
            self.assertEqual(exc.exception.code, 2)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                patch("sys.argv", [
                    "train.py", "--preflight", "--data-root", str(root),
                    "--backbone-lr", "2e-5", "--head-lr", "2e-4",
                    "--lr-scheduler", "cosine", "--min-lr-ratio", "0.05",
                ]),
                patch.object(train_cli, "load_splits", return_value=(
                    {"train": [], "gallery": [], "valid": []},
                    {
                        "train": {"images_per_sku": {"10000001": 2}, "cross_light_pair_capacity": 0},
                        "gallery": {"images_per_sku": {"10000001": 1}},
                        "valid": {"images_per_sku": {"10000001": 1}},
                        "validation_coverage": {"covered_queries_by_lighting": {"store_led": 0}},
                        "validation_policy": {"max_sources_per_sku": None, "selection_lighting": "all"},
                        "lighting_manifest": {},
                        "training_blockers": [],
                    },
                )),
                patch.object(train_cli, "load_supervision", return_value=TrainingSupervision((), (), {})),
                contextlib.redirect_stdout(io.StringIO()) as stdout,
                self.assertRaises(SystemExit) as exc,
            ):
                train_cli.main()
            self.assertEqual(exc.exception.code, 0)
            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["supervision"]["backbone_lr"], 2e-5)
            self.assertEqual(payload["supervision"]["head_lr"], 2e-4)
            self.assertEqual(payload["supervision"]["lr_scheduler"], "cosine")
            self.assertEqual(payload["supervision"]["min_lr_ratio"], 0.05)

    def test_cosine_lr_multiplier_holds_warmup_then_decays_to_min_ratio(self):
        mults = [
            cosine_lr_multiplier(idx, epochs=6, head_epochs=1, min_lr_ratio=0.05)
            for idx in range(6)
        ]
        # Epoch 1 (warmup) & Epoch 2 (first unfrozen) stay at 1.0, then cosine down to 0.05 at Epoch 6.
        self.assertAlmostEqual(mults[0], 1.0)
        self.assertAlmostEqual(mults[1], 1.0)
        self.assertGreater(mults[2], mults[3])
        self.assertGreater(mults[3], mults[4])
        self.assertAlmostEqual(mults[3], 0.525, places=6)
        self.assertAlmostEqual(mults[5], 0.05, places=6)
        # Clamped beyond final epoch without wrapping back up
        self.assertAlmostEqual(
            cosine_lr_multiplier(6, epochs=6, head_epochs=1, min_lr_ratio=0.05), 0.05, places=6,
        )
        # Edge case: 1 unfrozen epoch
        self.assertAlmostEqual(cosine_lr_multiplier(0, epochs=2, head_epochs=1, min_lr_ratio=0.05), 1.0)
        self.assertAlmostEqual(cosine_lr_multiplier(1, epochs=2, head_epochs=1, min_lr_ratio=0.05), 1.0)

    def test_cosine_decay_logging_and_resume_restores_optimizer_and_scheduler(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            item_mapping, splits, policy, report, supervision = self._dataset_fixtures(root)
            val = _synthetic_validation(item_mapping)

            full_args = SimpleNamespace(
                finetune=None, resume=None, device="cpu", seed=11, epochs=4, image_size=32,
                from_scratch=False, head_epochs=1, batch_size=2, workers=0, mid_features=False,
                gem_pooling=False, cosine_scale=None, keyword_weight=0.0, lookalike_weight=0.0,
                cross_light_weight=0.0, synthetic_led_consistency_weight=0.0, led_augmentation=False,
                led_aug_profile="none", select_on="all", validate_every=1, log_every=0,
                backbone_lr=2e-5, head_lr=2e-4, lr_scheduler="cosine", min_lr_ratio=0.05,
            )

            first_half_args = deepcopy(full_args)
            first_half_args.epochs = 4
            # Interrupt cleanly after epoch 2 via a separate 2-of-4 run matching epochs=4 schedule target,
            # by stopping manually or validating a 4-epoch cosine run split cleanly at epoch 2.
            run_full = root / "full_4ep"
            stdout_full = io.StringIO()
            with (
                patch.object(training, "MobileNetV3EmbeddingClassifier", DummyModel),
                patch.object(training, "make_loader", return_value=object()),
                patch.object(training, "train_epoch", side_effect=self._run_synthetic_step),
                patch.object(training, "evaluate", return_value=deepcopy(val)),
                patch.object(training, "print_validation_summary"),
                contextlib.redirect_stdout(stdout_full),
            ):
                training.train(full_args, run_full, splits, deepcopy(report), supervision)

            out_text = stdout_full.getvalue()
            self.assertIn("backbone_lr 2.00e-05 | head_lr 2.00e-04", out_text)
            self.assertIn("backbone_lr 1.00e-06 | head_lr 1.00e-05", out_text)
            full_metrics = json.loads((run_full / "metrics.json").read_text(encoding="utf-8"))
            full_lrs = [
                (round(e["training"]["backbone_lr"], 10), round(e["training"]["head_lr"], 10))
                for e in full_metrics["epochs"]
            ]
            # Epoch 1 (warmup)=1.0, Ep 2 (first unfrozen)=1.0, Ep 3=0.525, Ep 4=0.05
            self.assertEqual(full_lrs, [
                (2e-5, 2e-4),
                (2e-5, 2e-4),
                (round(2e-5 * 0.525, 10), round(2e-4 * 0.525, 10)),
                (round(2e-5 * 0.05, 10), round(2e-4 * 0.05, 10)),
            ])

            # Check weights_only=True load on BOTH best_model.pth and last_checkpoint.pth + saved states
            best_ckpt = torch.load(run_full / "best_model.pth", map_location="cpu", weights_only=True)
            last_ckpt = torch.load(run_full / "last_checkpoint.pth", map_location="cpu", weights_only=True)
            for ckpt in (best_ckpt, last_ckpt):
                self.assertIn("optimizer_state_dict", ckpt)
                self.assertIn("scheduler_state_dict", ckpt)
                self.assertGreater(len(ckpt["optimizer_state_dict"]["state"]), 0)

            # Now test a 2-epoch run -> interrupted -> resumed to 4 epochs (unfrozen at ep2 -> ep3..4)
            partial_args = deepcopy(full_args)
            partial_args.epochs = 2
            partial_args.head_epochs = 1
            run_part1 = root / "part1"
            with (
                patch.object(training, "MobileNetV3EmbeddingClassifier", DummyModel),
                patch.object(training, "make_loader", return_value=object()),
                patch.object(training, "train_epoch", side_effect=self._run_synthetic_step),
                patch.object(training, "evaluate", return_value=deepcopy(val)),
                patch.object(training, "print_validation_summary"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                training.train(partial_args, run_part1, splits, deepcopy(report), supervision)

            best_part1 = torch.load(run_part1 / "best_model.pth", map_location="cpu", weights_only=True)
            self.assertEqual(best_part1["epoch"], 1)  # equal score keeps earlier ep 1 best

            resume_args = deepcopy(full_args)
            resume_args.resume = run_part1 / "last_checkpoint.pth"  # epoch=2 (unfrozen phase!)
            resume_args.epochs = 4
            run_part2 = root / "part2_resumed"
            observed_initial_states = []
            orig_step = self._run_synthetic_step

            def check_restored_step(model, objective, loader, optimizer, scaler, device, **kwargs):
                if kwargs["epoch_number"] == "3/4":
                    observed_initial_states.append(len(optimizer.state))
                return orig_step(model, objective, loader, optimizer, scaler, device, **kwargs)

            stdout_resume = io.StringIO()
            with (
                patch.object(training, "MobileNetV3EmbeddingClassifier", DummyModel),
                patch.object(training, "make_loader", return_value=object()),
                patch.object(training, "train_epoch", side_effect=check_restored_step),
                patch.object(training, "evaluate", return_value=deepcopy(val)),
                patch.object(training, "print_validation_summary"),
                contextlib.redirect_stdout(stdout_resume),
            ):
                training.train(resume_args, run_part2, splits, deepcopy(report), supervision)

            self.assertIn("Optimizer restored", stdout_resume.getvalue())
            self.assertIn("Scheduler cosine (restored)", stdout_resume.getvalue())
            # Optimizer state was non-empty BEFORE first resumed gradient step!
            self.assertGreater(observed_initial_states[0], 0)
            resumed_metrics = json.loads((run_part2 / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(
                round(resumed_metrics["epochs"][2]["training"]["backbone_lr"], 10),
                round(2e-5 * 0.525, 10),
            )
            self.assertEqual(
                round(resumed_metrics["epochs"][3]["training"]["backbone_lr"], 10),
                round(2e-5 * 0.05, 10),
            )

    def test_resume_fallbacks_legacy_shape_mismatch_and_phase_change_plus_finetune_fresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            item_mapping, splits, policy, report, supervision = self._dataset_fixtures(root)
            val = _synthetic_validation(item_mapping)

            # Build a real checkpoint at epoch 1 with head_epochs=1 (frozen phase!)
            base_args = SimpleNamespace(
                finetune=None, resume=None, device="cpu", seed=3, epochs=1, image_size=32,
                from_scratch=False, head_epochs=1, batch_size=2, workers=0, mid_features=False,
                gem_pooling=False, cosine_scale=None, keyword_weight=0.0, lookalike_weight=0.0,
                cross_light_weight=0.0, synthetic_led_consistency_weight=0.0, led_augmentation=False,
                led_aug_profile="none", select_on="all", validate_every=1, log_every=0,
                backbone_lr=2e-5, head_lr=2e-4, lr_scheduler="cosine", min_lr_ratio=0.05,
            )
            run_warmup = root / "warmup_ep1"
            with (
                patch.object(training, "MobileNetV3EmbeddingClassifier", DummyModel),
                patch.object(training, "make_loader", return_value=object()),
                patch.object(training, "train_epoch", side_effect=self._run_synthetic_step),
                patch.object(training, "evaluate", return_value=deepcopy(val)),
                patch.object(training, "print_validation_summary"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                training.train(base_args, run_warmup, splits, deepcopy(report), supervision)

            # 1) Resume across frozen (ep1 <= head_epochs=1) -> unfrozen (ep2 > 1) MUST fall back cleanly
            phase_resume = deepcopy(base_args)
            phase_resume.resume = run_warmup / "best_model.pth"
            phase_resume.epochs = 3
            phase_stdout = io.StringIO()
            with (
                patch.object(training, "MobileNetV3EmbeddingClassifier", DummyModel),
                patch.object(training, "make_loader", return_value=object()),
                patch.object(training, "train_epoch", side_effect=self._run_synthetic_step),
                patch.object(training, "evaluate", return_value=deepcopy(val)),
                patch.object(training, "print_validation_summary"),
                contextlib.redirect_stdout(phase_stdout),
            ):
                training.train(phase_resume, root / "phase_resumed", splits, deepcopy(report), supervision)
            self.assertIn("phase change frozen -> unfrozen", phase_stdout.getvalue())

            # 2) Legacy checkpoint missing optimizer_state_dict falls back cleanly
            legacy_ckpt = torch.load(run_warmup / "best_model.pth", map_location="cpu", weights_only=True)
            legacy_ckpt.pop("optimizer_state_dict", None)
            legacy_ckpt.pop("scheduler_state_dict", None)
            legacy_ckpt["config"]["training"]["head_epochs"] = 0
            legacy_path = root / "legacy.pth"
            torch.save(legacy_ckpt, legacy_path)
            legacy_args = deepcopy(base_args)
            legacy_args.resume = legacy_path
            legacy_args.epochs = 2
            legacy_stdout = io.StringIO()
            with (
                patch.object(training, "MobileNetV3EmbeddingClassifier", DummyModel),
                patch.object(training, "make_loader", return_value=object()),
                patch.object(training, "train_epoch", side_effect=self._run_synthetic_step),
                patch.object(training, "evaluate", return_value=deepcopy(val)),
                patch.object(training, "print_validation_summary"),
                contextlib.redirect_stdout(legacy_stdout),
            ):
                training.train(legacy_args, root / "legacy_resumed", splits, deepcopy(report), supervision)
            self.assertIn("checkpoint missing optimizer state", legacy_stdout.getvalue())

            # 3) Shape mismatch in optimizer_state_dict falls back cleanly instead of crashing
            bad_opt_ckpt = torch.load(run_warmup / "last_checkpoint.pth", map_location="cpu", weights_only=True)
            bad_opt_ckpt["config"]["training"]["head_epochs"] = 0
            bad_opt_ckpt["optimizer_state_dict"]["param_groups"] = bad_opt_ckpt["optimizer_state_dict"]["param_groups"][:1]
            bad_opt_ckpt.pop("training_state", None)
            bad_opt_path = root / "bad_opt.pth"
            torch.save(bad_opt_ckpt, bad_opt_path)
            bad_args = deepcopy(base_args)
            bad_args.resume = bad_opt_path
            bad_args.epochs = 2
            bad_stdout = io.StringIO()
            with (
                patch.object(training, "MobileNetV3EmbeddingClassifier", DummyModel),
                patch.object(training, "make_loader", return_value=object()),
                patch.object(training, "train_epoch", side_effect=self._run_synthetic_step),
                patch.object(training, "evaluate", return_value=deepcopy(val)),
                patch.object(training, "print_validation_summary"),
                contextlib.redirect_stdout(bad_stdout),
            ):
                training.train(bad_args, root / "bad_opt_resumed", splits, deepcopy(report), supervision)
            self.assertIn("param-group shape mismatch", bad_stdout.getvalue())

            # 4) --finetune ALWAYS starts fresh optimizer/scheduler with newly supplied LR flags
            ft_args = deepcopy(base_args)
            ft_args.finetune = run_warmup / "best_model.pth"
            ft_args.epochs = 2
            ft_args.head_epochs = 1
            ft_args.backbone_lr = 1e-5
            ft_args.head_lr = 1e-4
            ft_stdout = io.StringIO()
            observed_ft_empty = []

            def check_fresh_ft(model, objective, loader, optimizer, scaler, device, **kwargs):
                if kwargs["epoch_number"] == "1/2":
                    observed_ft_empty.append(len(optimizer.state))
                return self._run_synthetic_step(model, objective, loader, optimizer, scaler, device, **kwargs)

            with (
                patch.object(training, "MobileNetV3EmbeddingClassifier", DummyModel),
                patch.object(training, "make_loader", return_value=object()),
                patch.object(training, "train_epoch", side_effect=check_fresh_ft),
                patch.object(training, "evaluate", return_value=deepcopy(val)),
                patch.object(training, "print_validation_summary"),
                contextlib.redirect_stdout(ft_stdout),
            ):
                training.train(ft_args, root / "ft_fresh", splits, deepcopy(report), supervision)
            self.assertEqual(observed_ft_empty, [0])
            self.assertIn("Optimizer initialized from scratch", ft_stdout.getvalue())
            self.assertIn("backbone_lr 1.00e-05 | head_lr 1.00e-04", ft_stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
