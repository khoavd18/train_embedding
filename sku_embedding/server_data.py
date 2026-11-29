"""Create a linked training view without changing original image folders."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re


def prepare_view(data_root: Path, output_root: Path, aliases: dict[str, str], *, dry_run: bool = False) -> dict:
    source = data_root.resolve(strict=True)
    output = output_root.resolve()
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("The new view must be separate from the source directory and its ancestors.")
    if output.exists():
        raise ValueError(f"Output already exists; choose a new view name: {output}")
    if not isinstance(aliases, dict) or any(
        not isinstance(a, str) or not isinstance(b, str)
        or not re.fullmatch(r"[0-9]{8}", a) or not re.fullmatch(r"[0-9]{8}", b)
        or a == b or b in aliases for a, b in aliases.items()
    ):
        raise ValueError("Aliases must map 8-digit source SKU strings directly to canonical SKU strings.")
    folders = {}
    for split in ("cropped_dataset", "gallery", "valid"):
        root = source / split
        if not root.is_dir():
            raise ValueError(f"Missing source folder: {root}")
        resolved_root = root.resolve()
        if output == resolved_root or output.is_relative_to(resolved_root) or resolved_root.is_relative_to(output):
            raise ValueError("The new view must be separate from every resolved source split.")
        folders[split] = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    def code(path):
        m = re.match(r"([0-9]{8})(?![0-9])", path.name)
        return m[1] if m else path.name
    codes = {split: {code(p) for p in paths} for split, paths in folders.items()}
    for old, new in aliases.items():
        if old not in codes["valid"]:
            raise ValueError(f"Alias source {old} is absent from valid; review the alias file.")
        if new in codes["valid"]:
            raise ValueError(f"Valid already contains canonical SKU {new}; refusing to merge folders.")
        if any(new not in codes[s] for s in ("cropped_dataset", "gallery")):
            raise ValueError(f"Canonical SKU {new} must already exist in train and gallery.")
    entries = []
    destination_names = set()
    for child in folders["valid"]:
        original = code(child)
        canonical = aliases.get(original, original)
        name = canonical + child.name[8:] if original in aliases else child.name
        if name in destination_names:
            raise ValueError(f"Two folders would map to {name}; refusing to merge.")
        destination_names.add(name)
        entries.append({"name": name, "source": str(child.resolve()),
                        "original_sku": original, "sku": canonical})
    report = {"source_data_root": str(source), "view_data_root": str(output),
              "originals_modified": False, "training_started": False,
              "valid_sku_aliases": aliases, "valid_folders": entries,
              "folder_counts": {s: len(paths) for s, paths in folders.items()},
              "note": "Folder-only preparation. Run train.py --preflight on this view to verify images, overlaps and coverage."}
    if dry_run:
        return report
    output.mkdir(parents=True, exist_ok=False)
    for split in ("cropped_dataset", "gallery"):
        (output / split).symlink_to(source / split, target_is_directory=True)
    (output / "valid").mkdir()
    for row in entries:
        (output / "valid" / row["name"]).symlink_to(row["source"], target_is_directory=True)
    (output / "view_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--valid-sku-aliases", type=Path, help="Private JSON mapping verified valid-folder SKU corrections.")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without creating links.")
    args = parser.parse_args()
    try:
        aliases = json.loads(args.valid_sku_aliases.read_text(encoding="utf-8-sig")) if args.valid_sku_aliases else {}
        report = prepare_view(args.data_root, args.output_root, aliases, dry_run=args.dry_run)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=False, indent=2))
