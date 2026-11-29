"""Check fine-tune initialization without running training or evaluation batches."""

from __future__ import annotations

import contextlib
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from sku_embedding import checkpoints, train_cli, training
from sku_embedding.dataset import Sample
from sku_embedding.supervision import TrainingSupervision


class TinyEmbeddingClassifier(nn.Module):
    """The trainer can initialize/checkpoint this module; no forward is needed."""

    def __init__(self, num_classes, embedding_dim, dropout=0.2, pretrained=False, **kwargs):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(2, 2))
        self.avgpool = nn.Identity()
        self.embedding_head = nn.Sequential(nn.Linear(2, embedding_dim))
        self.classifier = nn.Linear(embedding_dim, num_classes)
        self.feature_dim = 2
        self.freeze_calls = 0

    def freeze_backbone(self):
        self.freeze_calls += 1
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

    def unfreeze_last_blocks(self):
        for parameter in self.backbone.parameters():
            parameter.requires_grad = True

    def forward(self, inputs):
        raise AssertionError("This workflow test must not execute a model batch.")


class FineTuneWorkflowTest(unittest.TestCase):
    def test_new_keywords_start_new_run_without_old_optimizer_history_or_best_score(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_path = root / "source_epoch25.pth"
            output = root / "new_finetune"
            item_mapping = {"10000001": 0, "10000002": 1}
            class_mapping = {"10000001_A": 0, "10000002_B": 1}
            mapping = {"class_to_idx": class_mapping, "item_code_to_idx": item_mapping}
            source_model = TinyEmbeddingClassifier(2, 2)
            source_head = nn.Linear(2, 1)
            with torch.no_grad():
                source_head.weight.copy_(torch.tensor([[4.0, 5.0]]))
                source_head.bias.copy_(torch.tensor([0.25]))
            source = {
                **mapping,
                "model_state_dict": deepcopy(source_model.state_dict()),
                "keyword_head_state_dict": deepcopy(source_head.state_dict()),
                "keyword_vocabulary": ("old_word",),
                "epoch": 25,
                "validation": {"macro_recall_at_1": 0.99},
                "config": {
                    "model": {
                        "name": "mobilenet_v3_large", "embedding_dim": 2,
                        "dropout": 0.2, "pretrained": True,
                    },
                    "dataset": {
                        "image_size": 32,
                        "validation_policy": {"max_sources_per_sku": 3, "selection_lighting": "all"},
                    },
                    "training": {"head_epochs": 3, "selection_lighting": "all", "cosine_scale": 0.0},
                },
            }
            source["training_state"] = {
                "optimizer": {"invalid_old_optimizer_sentinel": True},
                "scaler": {"invalid_old_scaler_sentinel": True},
                "cpu_rng": torch.zeros(1, dtype=torch.uint8),
                "cuda_rng": None,
                "history": [{"epoch": 25, "validation": {"macro_recall_at_1": 0.99}}],
                "best_checkpoint": deepcopy(source),
            }
            torch.save(source, source_path)
            source_digest = hashlib.sha256(source_path.read_bytes()).hexdigest()

            args = SimpleNamespace(
                finetune=source_path, resume=None, device="cpu", seed=7,
                epochs=1, image_size=32, from_scratch=False, head_epochs=0,
                batch_size=2, workers=0, mid_features=False, gem_pooling=False,
                cosine_scale=None, keyword_weight=0.3, lookalike_weight=0.0,
                cross_light_weight=0.0, synthetic_led_consistency_weight=0.0,
                led_augmentation=False, led_aug_profile="none", select_on="all",
                validate_every=1, log_every=0,
            )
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
            supervision = TrainingSupervision(
                (), ("old_word", "new_word"),
                {"10000001": frozenset({"old_word"}), "10000002": frozenset({"new_word"})},
            )
            validation = {
                "queries": 2, "macro_recall_at_1": 0.5,
                "macro_recall_at_3": 1.0, "macro_recall_at_5": 1.0,
                "per_sku": {
                    code: {"queries": 1, "recall_at_1": 0.5, "recall_at_3": 1.0, "recall_at_5": 1.0}
                    for code in item_mapping
                },
                "by_lighting": {
                    "store_led": {"queries": 0, "macro_recall_at_1": None, "micro_recall_at_1": None},
                },
            }

            def inspect_initialized_state(model, objective, loader, optimizer, scaler, device, **kwargs):
                self.assertEqual(kwargs["epoch_number"], "1/1")
                self.assertEqual(model.freeze_calls, 0, "Fine-tune must respect --head-epochs 0.")
                self.assertEqual(len(optimizer.state), 0)
                self.assertEqual(objective.keyword_head.out_features, 2)
                torch.testing.assert_close(objective.keyword_head.weight[:1], source_head.weight)
                torch.testing.assert_close(objective.keyword_head.bias[:1], source_head.bias)
                for name, value in model.state_dict().items():
                    torch.testing.assert_close(value, source["model_state_dict"][name])
                return {
                    "loss": 0.6, "sku_loss": 0.5, "keyword_loss": 0.1,
                    "lookalike_loss": 0.0, "cross_light_loss": 0.0, "synthetic_led_loss": 0.0,
                }

            with (
                patch.object(training, "MobileNetV3EmbeddingClassifier", TinyEmbeddingClassifier),
                patch.object(training, "make_loader", return_value=object()),
                patch.object(training, "train_epoch", side_effect=inspect_initialized_state) as fake_train,
                patch.object(training, "evaluate", return_value=deepcopy(validation)) as fake_evaluate,
                patch.object(training, "print_validation_summary"),
                patch.object(torch.optim.AdamW, "step", side_effect=AssertionError("No optimizer step allowed")),
                patch.object(torch.optim.AdamW, "load_state_dict", side_effect=AssertionError("Old optimizer restored")),
                patch.object(torch.amp.GradScaler, "load_state_dict", side_effect=AssertionError("Old scaler restored")),
                patch.object(torch, "set_rng_state", side_effect=AssertionError("Old RNG restored")),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                training.train(args, output, splits, report, supervision)

            fake_train.assert_called_once()
            fake_evaluate.assert_called_once()
            last = torch.load(output / "last_checkpoint.pth", map_location="cpu", weights_only=True)
            best = torch.load(output / "best_model.pth", map_location="cpu", weights_only=True)
            metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(last["epoch"], 1)
            self.assertEqual(best["epoch"], 1)
            self.assertEqual(last["config"]["initialization"]["mode"], "finetune")
            self.assertEqual(last["config"]["initialization"]["source_epoch"], 25)
            self.assertEqual(last["config"]["training"]["head_epochs"], 0)
            self.assertEqual(last["config"]["dataset"]["validation_policy"], policy)
            self.assertEqual(best["validation"]["macro_recall_at_1"], 0.5)
            self.assertEqual(metrics["best_epoch"], 1)
            self.assertEqual([row["epoch"] for row in metrics["epochs"]], [1])
            self.assertEqual([row["epoch"] for row in last["training_state"]["history"]], [1])
            self.assertEqual(tuple(last["keyword_vocabulary"]), supervision.vocabulary)
            self.assertEqual(last["keyword_head_state_dict"]["weight"].shape, (2, 2))
            self.assertEqual(last["training_state"]["optimizer"]["state"], {})
            self.assertEqual(hashlib.sha256(source_path.read_bytes()).hexdigest(), source_digest)

            resumed = checkpoints.load_for_resume(
                output / "last_checkpoint.pth", mapping, epochs=2, image_size=32, validation_policy=policy,
            )
            continued_head = nn.Linear(2, 2)
            checkpoints.restore_keyword_head(continued_head, resumed, supervision.vocabulary)
            torch.testing.assert_close(continued_head.weight, last["keyword_head_state_dict"]["weight"])
            torch.testing.assert_close(continued_head.bias, last["keyword_head_state_dict"]["bias"])

    def test_cli_rejects_resume_and_finetune_together(self):
        with (
            patch("sys.argv", ["train.py", "--resume", "old.pth", "--finetune", "other.pth"]),
            contextlib.redirect_stderr(io.StringIO()) as stderr,
            self.assertRaises(SystemExit) as error,
        ):
            train_cli.main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("not allowed with argument", stderr.getvalue())

    def test_cli_rejects_from_scratch_with_finetune(self):
        with (
            patch("sys.argv", ["train.py", "--from-scratch", "--finetune", "old.pth"]),
            contextlib.redirect_stderr(io.StringIO()) as stderr,
            self.assertRaises(SystemExit) as error,
        ):
            train_cli.main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("from-scratch", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
