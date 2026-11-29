import copy
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from sku_embedding.checkpoints import load_for_finetune, load_for_resume, restore_keyword_head


class KeywordTransferTest(unittest.TestCase):
    def setUp(self):
        self.old_words = ("bright", "100g", "tuyp")
        self.old_head = nn.Linear(4, len(self.old_words))
        with torch.no_grad():
            self.old_head.weight.copy_(torch.arange(12).reshape(3, 4))
            self.old_head.bias.copy_(torch.tensor([3.0, 5.0, 7.0]))
        self.checkpoint = {
            "keyword_vocabulary": list(self.old_words),
            "keyword_head_state_dict": copy.deepcopy(self.old_head.state_dict()),
        }

    def test_expansion_preserves_existing_predictions_and_new_initialization(self):
        head = nn.Linear(4, 5)
        before = copy.deepcopy(head.state_dict())
        saved = copy.deepcopy(self.checkpoint)
        metadata = restore_keyword_head(
            head, self.checkpoint, self.old_words + ("hydrate", "230g"), allow_expansion=True,
        )
        features = torch.tensor([[0.5, -1.0, 2.0, 1.0], [1.0, 3.0, -2.0, 0.25]])
        self.assertTrue(torch.equal(head(features)[:, :3], self.old_head(features)))
        self.assertTrue(torch.equal(head.weight[3:], before["weight"][3:]))
        self.assertTrue(torch.equal(head.bias[3:], before["bias"][3:]))
        for name, value in saved["keyword_head_state_dict"].items():
            self.assertTrue(torch.equal(self.checkpoint["keyword_head_state_dict"][name], value))
        self.assertEqual(metadata, {"mode": "expanded", "old_size": 3, "new_size": 5,
                                   "copied_rows": 3, "new_words": ["hydrate", "230g"]})

    def test_unchanged_vocabulary_restores_all_parameters(self):
        head = nn.Linear(4, 3)
        result = restore_keyword_head(head, self.checkpoint, self.old_words)
        self.assertEqual(result["mode"], "restored")
        self.assertTrue(torch.equal(head.weight, self.old_head.weight))
        self.assertTrue(torch.equal(head.bias, self.old_head.bias))

    def test_resume_does_not_silently_expand(self):
        with self.assertRaisesRegex(ValueError, "vocabulary differs"):
            restore_keyword_head(nn.Linear(4, 4), self.checkpoint, self.old_words + ("new",))

    def test_reorder_rename_shrink_and_duplicates_are_rejected_before_copy(self):
        for words in (("100g", "bright", "tuyp"), ("bright", "100g", "hop"),
                      ("bright", "100g"), ("bright", "100g", "tuyp", "bright")):
            with self.subTest(words=words):
                head = nn.Linear(4, len(words))
                before = copy.deepcopy(head.state_dict())
                with self.assertRaises(ValueError):
                    restore_keyword_head(head, self.checkpoint, words, allow_expansion=True)
                for name, value in before.items():
                    self.assertTrue(torch.equal(head.state_dict()[name], value))

    def test_bad_weight_or_bias_shape_does_not_partially_modify_head(self):
        for name, bad in (("weight", torch.ones(3, 5)), ("bias", torch.ones(4))):
            with self.subTest(parameter=name):
                saved = copy.deepcopy(self.checkpoint)
                saved["keyword_head_state_dict"][name] = bad
                head = nn.Linear(4, 4)
                before = copy.deepcopy(head.state_dict())
                with self.assertRaisesRegex(ValueError, "shape"):
                    restore_keyword_head(head, saved, self.old_words + ("new",), allow_expansion=True)
                for key, value in before.items():
                    self.assertTrue(torch.equal(head.state_dict()[key], value))

    def test_presence_mismatch_is_rejected_and_disabled_heads_stay_disabled(self):
        with self.assertRaisesRegex(ValueError, "keyword weight"):
            restore_keyword_head(None, self.checkpoint, self.old_words, allow_expansion=True)
        with self.assertRaisesRegex(ValueError, "keyword weight"):
            restore_keyword_head(nn.Linear(4, 3), {}, self.old_words, allow_expansion=True)
        self.assertEqual(restore_keyword_head(None, {}, ())["mode"], "disabled")

    def test_target_output_size_must_match_new_vocabulary(self):
        with self.assertRaisesRegex(ValueError, "output size"):
            restore_keyword_head(nn.Linear(4, 8), self.checkpoint, self.old_words, allow_expansion=True)

    def test_copy_supports_a_different_target_dtype(self):
        head = nn.Linear(4, 4, dtype=torch.float64)
        restore_keyword_head(head, self.checkpoint, self.old_words + ("new",), allow_expansion=True)
        self.assertEqual(head.weight.dtype, torch.float64)
        self.assertTrue(torch.equal(head.weight[:3], self.old_head.weight.double()))

    def test_biasless_linear_can_be_restored(self):
        head = nn.Linear(4, 4, bias=False)
        checkpoint = copy.deepcopy(self.checkpoint)
        del checkpoint["keyword_head_state_dict"]["bias"]
        restore_keyword_head(head, checkpoint, self.old_words + ("new",), allow_expansion=True)
        self.assertTrue(torch.equal(head.weight[:3], self.old_head.weight))


class FinetuneCheckpointTest(unittest.TestCase):
    def setUp(self):
        self.mapping = {"class_to_idx": {"10000001_A": 0, "10000002_B": 1},
                        "item_code_to_idx": {"10000001": 0, "10000002": 1}}
        self.policy = {"max_sources_per_sku": None, "selection_lighting": "all"}
        self.checkpoint = {
            "epoch": 25,
            **copy.deepcopy(self.mapping),
            "config": {"model": {"name": "mobilenet_v3_large"},
                       "dataset": {"image_size": 320, "validation_policy": self.policy},
                       "training": {"selection_lighting": "all"}},
        }
        self.temporary = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary.name) / "checkpoint.pth"
        self.addCleanup(self.temporary.cleanup)

    def save(self, checkpoint=None):
        torch.save(self.checkpoint if checkpoint is None else checkpoint, self.path)

    def test_finetune_keeps_source_epoch_without_a_total_epoch_constraint(self):
        self.save()
        loaded = load_for_finetune(self.path, self.mapping, image_size=320)
        self.assertEqual(loaded["epoch"], 25)

    def test_resume_retains_total_epoch_and_validation_policy_contract(self):
        self.save()
        for total_epochs in (5, 25):
            with self.subTest(total_epochs=total_epochs):
                with self.assertRaisesRegex(ValueError, "total target"):
                    load_for_resume(self.path, self.mapping, epochs=total_epochs,
                                    image_size=320, validation_policy=self.policy)
        changed_policy = {"max_sources_per_sku": 3, "selection_lighting": "store_led"}
        with self.assertRaisesRegex(ValueError, "validation source limit"):
            load_for_resume(self.path, self.mapping, epochs=30, image_size=320,
                            validation_policy=changed_policy)
        self.assertEqual(load_for_finetune(self.path, self.mapping, image_size=320)["epoch"], 25)
        self.assertEqual(load_for_resume(self.path, self.mapping, epochs=30, image_size=320,
                                        validation_policy=self.policy)["epoch"], 25)

    def test_finetune_rejects_class_or_item_code_reordering(self):
        self.save()
        for key in self.mapping:
            mapping = copy.deepcopy(self.mapping)
            mapping[key] = {word: 1 - index for word, index in mapping[key].items()}
            with self.subTest(mapping=key), self.assertRaises(ValueError):
                load_for_finetune(self.path, mapping, image_size=320)

    def test_finetune_rejects_incompatible_model_or_image_size(self):
        self.save()
        with self.assertRaisesRegex(ValueError, "image-size"):
            load_for_finetune(self.path, self.mapping, image_size=640)
        bad = copy.deepcopy(self.checkpoint)
        bad["config"]["model"]["name"] = "other_encoder"
        self.save(bad)
        with self.assertRaisesRegex(ValueError, "MobileNetV3"):
            load_for_finetune(self.path, self.mapping, image_size=320)

    def test_finetune_rejects_missing_or_invalid_epoch_and_config(self):
        for epoch in (None, 0, -1, True, "25"):
            bad = copy.deepcopy(self.checkpoint)
            bad["epoch"] = epoch
            self.save(bad)
            with self.subTest(epoch=epoch), self.assertRaisesRegex(ValueError, "completed training epoch"):
                load_for_finetune(self.path, self.mapping, image_size=320)
        bad = copy.deepcopy(self.checkpoint)
        del bad["config"]
        self.save(bad)
        with self.assertRaisesRegex(ValueError, "configuration"):
            load_for_finetune(self.path, self.mapping, image_size=320)

    def test_legacy_checkpoint_without_explicit_item_code_map_stays_supported(self):
        legacy = copy.deepcopy(self.checkpoint)
        del legacy["item_code_to_idx"]
        self.save(legacy)
        loaded = load_for_finetune(self.path, self.mapping, image_size=320)
        self.assertNotIn("item_code_to_idx", loaded)


if __name__ == "__main__":
    unittest.main()
