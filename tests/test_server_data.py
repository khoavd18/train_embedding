import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sku_embedding.server_data import prepare_view


class ServerDataViewTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "original"
        for split, sku in [("cropped_dataset", "12345678"), ("gallery", "12345678"), ("valid", "92345678")]:
            d = self.source / split / (sku + "_product")
            d.mkdir(parents=True)
            (d / "sample.png").write_bytes(b"immutable image fixture")
        self.output = self.root / "view"

    def test_dry_run_corrects_only_view_name_and_keeps_sources(self):
        before = {str(p): p.read_bytes() for p in self.source.rglob("*.png")}
        report = prepare_view(self.source, self.output, {"92345678": "12345678"}, dry_run=True)
        self.assertEqual(report["valid_folders"][0]["name"], "12345678_product")
        self.assertFalse(self.output.exists())
        self.assertEqual(before, {str(p): p.read_bytes() for p in self.source.rglob("*.png")})

    def test_colliding_unknown_or_chained_aliases_are_rejected_before_writing(self):
        for aliases in [{"92345678": "87654321"}, {"00000000": "12345678"},
                        {"92345678": "12345678", "12345678": "87654321"}]:
            with self.subTest(aliases=aliases), self.assertRaises(ValueError):
                prepare_view(self.source, self.output, aliases)
            self.assertFalse(self.output.exists())
        (self.source / "valid" / "12345678_other").mkdir()
        with self.assertRaises(ValueError):
            prepare_view(self.source, self.output, {"92345678": "12345678"})

    def test_output_inside_source_or_ancestor_is_rejected(self):
        for path in [self.source, self.source / "new_view", self.root]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                prepare_view(self.source, path, {})

    def test_links_point_to_original_folders_without_copying_images(self):
        # Observe requested symlinks independently of Windows symlink privileges.
        with patch.object(Path, "symlink_to", autospec=True) as link:
            prepare_view(self.source, self.output, {"92345678": "12345678"})
        calls = [(str(c.args[0]), str(c.args[1])) for c in link.call_args_list]
        self.assertEqual(len(calls), 3)
        self.assertEqual(Path(calls[-1][0]).name, "12345678_product")
        self.assertEqual(Path(calls[-1][1]).name, "92345678_product")
        self.assertEqual(json.loads((self.output / "view_manifest.json").read_text())["originals_modified"], False)
