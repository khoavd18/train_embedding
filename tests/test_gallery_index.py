import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from sku_embedding.gallery_index import build_gallery_index, sha256_file


class TinyEncoder(nn.Module):
    """A deterministic CPU inference fixture, never a trained MobileNet."""
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.register_buffer("anchor", torch.ones(1))

    def extract_embedding(self, images):
        means = images.mean(dim=(2, 3)) * self.anchor
        return F.normalize(means.repeat(1, 86)[:, :256], dim=1)


class GalleryIndexTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="gallery_index_test_")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        # Reverse code order proves the class mapping is preserved, not inferred by row order.
        self.checkpoint = self.root / "checkpoint.pth"
        torch.save({
            "epoch": 19,
            "class_to_idx": {"10000002_B": 0, "10000001_A": 1},
            "item_code_to_idx": {"10000002": 0, "10000001": 1},
            "config": {"model": {"name": "mobilenet_v3_large", "embedding_dim": 256, "dropout": 0.2},
                       "dataset": {"image_size": 32}, "training": {"cosine_scale": 0.0}},
            "model_state_dict": TinyEncoder().state_dict(),
        }, self.checkpoint)
        self.brands = self.root / "brands.json"
        self.brands.write_text(json.dumps({"10000001": "AXE", "10000002": "DOVE"}))
        self.rows = []
        for code, color in [("10000001", (230, 20, 10)), ("10000002", (20, 220, 30))]:
            path = self.root / f"{code}.png"
            Image.new("RGB", (18, 30), color).save(path)
            self.rows.append({"path": str(path), "sku": code, "sha256": sha256_file(path),
                              "family_id": "source_" + code, "origin": "fixture"})
        self.references = self.root / "references.json"
        self.save_rows()
        self.output = self.root / "new_index"

    def save_rows(self):
        self.references.write_text(json.dumps(self.rows))

    def build(self, **changes):
        args = dict(checkpoint_path=self.checkpoint, references_path=self.references,
                    brand_map_path=self.brands, output_dir=self.output, threads=1, batch_size=2)
        args.update(changes)
        with patch("sku_embedding.gallery_index.MobileNetV3EmbeddingClassifier", TinyEncoder), contextlib.redirect_stdout(io.StringIO()):
            return build_gallery_index(**args)

    def test_complete_cpu_bundle_roundtrip_row_order_and_source_bytes(self):
        before = {row["path"]: Path(row["path"]).read_bytes() for row in self.rows}
        with patch("torch.cuda.is_available", side_effect=AssertionError("CPU build must not query CUDA")):
            manifest = self.build()
        matrix = np.load(self.output / "embeddings.npy", allow_pickle=False)
        metadata = [json.loads(line) for line in (self.output / "metadata.jsonl").read_text().splitlines()]
        index = torch.load(self.output / "brand_index.pt", map_location="cpu", weights_only=True)
        self.assertEqual(matrix.shape, (2, 256))
        self.assertEqual(matrix.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), np.ones(2), atol=1e-6)
        self.assertEqual({key: value.tolist() for key, value in index.items()}, {"AXE": [0], "DOVE": [1]})
        for brand, rows in index.items():
            self.assertEqual(rows.dtype, torch.long)
            self.assertEqual(rows.device.type, "cpu")
            self.assertEqual(rows.ndim, 1)
            self.assertTrue(all(metadata[i]["brand"] == brand for i in rows.tolist()))
        self.assertEqual(manifest["checkpoint_epoch"], 19)
        self.assertFalse(manifest["training_started"])
        self.assertTrue(manifest["complete_checkpoint_coverage"])
        self.assertEqual(manifest["model_version"], "sha256:" + sha256_file(self.checkpoint))
        self.assertEqual({row["item_code"]: row["class_index"] for row in json.loads((self.output / "checkpoint_item_codes.json").read_text())["classes"]},
                         {"10000002": 0, "10000001": 1})
        for row in metadata:
            copied = Path(row["image_path"])
            self.assertTrue(copied.is_relative_to(self.output))
            self.assertEqual(sha256_file(copied), row["image_sha256"].removeprefix("sha256:"))
            self.assertLess(len(copied.name), 30)
        for path, blob in before.items():
            self.assertEqual(Path(path).read_bytes(), blob)
        self.assertEqual(json.loads((self.output / "build_state.json").read_text())["status"], "complete")

    def test_missing_coverage_fails_before_output_creation(self):
        self.rows = self.rows[:1]
        self.save_rows()
        with self.assertRaisesRegex(ValueError, "missing checkpoint SKU"):
            self.build()
        self.assertFalse(self.output.exists())

    def test_checksum_mismatch_fails_without_copying(self):
        self.rows[0]["sha256"] = "0" * 64
        self.save_rows()
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.build()
        self.assertFalse(self.output.exists())

    def test_missing_or_noncanonical_brand_map_is_rejected(self):
        self.brands.write_text(json.dumps({"10000001": "AXE"}))
        with self.assertRaisesRegex(ValueError, "exactly the checkpoint"):
            self.build()
        self.brands.write_text(json.dumps({"10000001": "axe", "10000002": "DOVE"}))
        with self.assertRaisesRegex(ValueError, "canonical uppercase"):
            self.build()
        self.brands.write_text(json.dumps({"10000001": "POND_S", "10000002": "DOVE"}))
        with self.assertRaisesRegex(ValueError, "canonical uppercase"):
            self.build()

    def test_cross_sku_identical_image_is_rejected(self):
        self.rows[1].update(path=self.rows[0]["path"], sha256=self.rows[0]["sha256"])
        self.save_rows()
        with self.assertRaisesRegex(ValueError, "different SKUs"):
            self.build()
        self.assertFalse(self.output.exists())

    def test_same_sku_duplicate_and_explicit_blacklist_are_recorded(self):
        self.rows.append(dict(self.rows[0]))
        blocked_path = self.root / "extra.png"
        Image.new("RGB", (18, 30), "blue").save(blocked_path)
        self.rows.append({"path": str(blocked_path), "sku": "10000001", "sha256": sha256_file(blocked_path),
                          "family_id": "extra", "origin": "fixture"})
        self.save_rows()
        blacklist = self.root / "blacklist.json"
        blacklist.write_text(json.dumps([sha256_file(blocked_path)]))
        manifest = self.build(excluded_sha256_path=blacklist)
        self.assertEqual(manifest["entry_count"], 2)
        self.assertEqual(manifest["excluded_by_reason"], {"same_sku_exact_duplicate": 1, "explicit_sha256_blacklist": 1})

    def test_query_hash_and_capture_are_rejected(self):
        query = self.root / "query.json"
        query.write_text(json.dumps([{"image_sha256": self.rows[0]["sha256"]}]))
        with self.assertRaisesRegex(ValueError, "Query/reference"):
            self.build(query_manifest_path=query)
        self.rows[0]["capture_id"] = "session_A"
        self.save_rows()
        query.write_text(json.dumps([{"capture_id": "session_A"}]))
        with self.assertRaisesRegex(ValueError, "capture_id overlap"):
            self.build(query_manifest_path=query)
        self.assertFalse(self.output.exists())

    def test_query_source_uuid_is_rejected_even_with_different_hash(self):
        token = "12345678-1234-5678-1234-123456789abc"
        self.rows[0]["source_uuids"] = [token]
        self.save_rows()
        query = self.root / "query.json"
        query.write_text(json.dumps([{"source_photo": token.upper() + ".jpg"}]))
        with self.assertRaisesRegex(ValueError, "source UUID overlap"):
            self.build(query_manifest_path=query)

    def test_output_is_never_overwritten(self):
        self.output.mkdir()
        marker = self.output / "original.txt"
        marker.write_text("keep")
        with self.assertRaises(FileExistsError):
            self.build()
        self.assertEqual(marker.read_text(), "keep")
        self.assertEqual(list(self.output.iterdir()), [marker])

    def test_manifest_only_mode_uses_original_paths_without_modification(self):
        manifest = self.build(copy_images=False)
        metadata = [json.loads(line) for line in (self.output / "metadata.jsonl").read_text().splitlines()]
        self.assertFalse(manifest["copy_images"])
        self.assertFalse((self.output / "gallery").exists())
        self.assertEqual([row["image_path"] for row in metadata], [row["path"] for row in self.rows])
