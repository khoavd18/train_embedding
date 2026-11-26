"""Read SKU-labeled image folders without modifying the source data."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from .lighting import LIGHTING_CONDITIONS, LightingLabel


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
LAYOUT_NAMES = {"images", "labels", "train", "valid", "val", "validation", "test"}
ITEM_CODE_PREFIX = re.compile(r"^([0-9]{8})(?![0-9])")
ROBOFLOW_SOURCE = re.compile(
    r"^(?P<source>.+?)(?:_aug\d+)?_(?:jpg|jpeg|png|webp|bmp|tiff?)\.rf\.[0-9a-f]+(?:_.*)?$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Sample:
    path: Path
    sku: str
    label: str
    lighting: str = "unknown"
    capture_id: str = ""


def item_code(label: str) -> str:
    """Use the numeric item-code prefix in the server's product folder names."""
    match = ITEM_CODE_PREFIX.match(label)
    return match[1] if match else label


def source_family(path: Path) -> str | None:
    """Recognize the original source name in Roboflow crop and augmentation filenames."""
    match = ROBOFLOW_SOURCE.fullmatch(path.stem)
    return match["source"].casefold() if match else None


def is_image(path: Path) -> bool:
    return not path.name.startswith(".") and path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file()


def scan_folder(root: Path) -> list[Sample]:
    samples = []
    for child in sorted(root.iterdir()):
        if child.name.startswith("."):
            continue
        if is_image(child):
            raise ValueError(f"Expected {root}/<item_code>/<image>, found image at the root: {child.name}")
        if not child.is_dir():
            continue
        images = [
            path for path in sorted(child.rglob("*"))
            if is_image(path) and not any(part.startswith(".") for part in path.relative_to(child).parts)
        ]
        if images and child.name.casefold() in LAYOUT_NAMES:
            raise ValueError(f"Expected item_code folders under {root}. Found a layout folder: {child.name}")
        samples.extend(Sample(path, item_code(child.name), child.name) for path in images)
    if not samples:
        raise ValueError(f"No labeled image files found under {root}/<item_code>/")
    return samples


def file_digest(path: Path) -> bytes:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.digest()


def source_keys(sample: Sample, digest: bytes | None) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    family = source_family(sample.path)
    if family:
        keys.add(("roboflow", family))
    if sample.capture_id:
        keys.add(("capture_id", sample.capture_id))
    if digest is not None:
        keys.add(("sha256", digest.hex()))
    return keys


def select_valid_sources(
    inputs: dict[str, list[Sample]], hashes: dict[Path, bytes],
    conflicting_digests: set[bytes], limit: int, selection_lighting: str,
) -> set[Path]:
    """Choose a deterministic held-out view that favors sources already separate from train and gallery."""
    usage = Counter(
        key
        for split in ("train", "gallery")
        for sample in inputs[split]
        if hashes.get(sample.path) not in conflicting_digests
        for key in source_keys(sample, hashes.get(sample.path))
    )
    by_sku: dict[str, list[tuple[Sample, set[tuple[str, str]]]]] = defaultdict(list)
    for sample in inputs["valid"]:
        digest = hashes.get(sample.path)
        if digest not in conflicting_digests:
            by_sku[sample.sku].append((sample, source_keys(sample, digest)))

    selected: set[Path] = set()
    for candidates in by_sku.values():
        candidates.sort(key=lambda row: (
            selection_lighting != "all" and row[0].lighting != selection_lighting,
            sum(usage[key] for key in row[1]),
            str(row[0].path),
        ))
        used: set[tuple[str, str]] = set()
        remaining = limit
        for sample, keys in candidates:
            if keys & used:
                continue
            selected.add(sample.path)
            used.update(keys)
            remaining -= 1
            if remaining == 0:
                break
    return selected


def load_splits(
    paths: dict[str, Path], lighting_labels: dict[tuple[str, str], LightingLabel] | None = None,
    *, max_valid_sources_per_sku: int | None = None, selection_lighting: str = "all",
) -> tuple[dict[str, list[Sample]], dict]:
    missing = [str(path) for path in paths.values() if not path.is_dir()]
    if missing:
        raise ValueError("Missing data folders:\n  " + "\n  ".join(missing))

    order = ("valid", "train", "gallery")
    inputs = {split: scan_folder(paths[split]) for split in order}
    sizes = {sample.path: sample.path.stat().st_size for samples in inputs.values() for sample in samples}
    size_counts = Counter(sizes[sample.path] for samples in inputs.values() for sample in samples)
    hashes: dict[Path, bytes] = {}
    by_digest: dict[bytes, list[tuple[str, Sample]]] = defaultdict(list)
    for split, samples in inputs.items():
        for sample in samples:
            # Files of different sizes cannot be exact duplicates.
            if size_counts[sizes[sample.path]] <= 1:
                continue
            if sample.path not in hashes:
                hashes[sample.path] = file_digest(sample.path)
            by_digest[hashes[sample.path]].append((split, sample))
    label_conflicts = {
        digest: copies for digest, copies in by_digest.items()
        if len({sample.sku for _, sample in copies}) > 1
    }

    lighting_labels = lighting_labels or {}
    unmatched_labels = set(lighting_labels)
    for split, samples in inputs.items():
        for index, sample in enumerate(samples):
            key = split, sample.path.relative_to(paths[split]).as_posix()
            annotation = lighting_labels.get(key)
            if annotation is not None:
                samples[index] = replace(sample, lighting=annotation.condition, capture_id=annotation.capture_id)
                unmatched_labels.discard(key)
    valid_view = None
    if max_valid_sources_per_sku is not None:
        valid_view = select_valid_sources(
            inputs, hashes, set(label_conflicts), max_valid_sources_per_sku, selection_lighting,
        )

    splits: dict[str, list[Sample]] = {}
    report = {}
    valid_digests: set[bytes] = set()
    valid_families: set[tuple[str, str]] = set()

    for split in order:
        root = paths[split]
        samples = inputs[split]
        selected = []
        conflict_copies = 0
        exact_copies = 0
        source_copies = 0
        outside_valid_view = 0
        shared_families: set[tuple[str, str]] = set()
        for sample in samples:
            digest = hashes.get(sample.path)
            if digest in label_conflicts:
                conflict_copies += 1
                continue
            if split == "valid" and valid_view is not None and sample.path not in valid_view:
                outside_valid_view += 1
                continue

            families = source_keys(sample, None)

            if split == "valid":
                if digest is not None:
                    valid_digests.add(digest)
                valid_families.update(families)
            else:
                overlap = families & valid_families
                shared_families.update(overlap)
                if digest in valid_digests:
                    exact_copies += 1
                    continue
                if overlap:
                    source_copies += 1
                    continue
            selected.append(sample)

        counts = Counter(sample.sku for sample in selected)
        splits[split] = selected
        light_counts = Counter(sample.lighting for sample in selected)
        sku_lights: dict[str, set[str]] = defaultdict(set)
        for sample in selected:
            sku_lights[sample.sku].add(sample.lighting)
        report[split] = {
            "path": str(root),
            "input_images": len(samples),
            "images": len(selected),
            "skus": len(counts),
            "images_per_sku": dict(sorted(counts.items())),
            "excluded_conflicting_label_copies": conflict_copies,
            "excluded_exact_valid_copies": exact_copies,
            "excluded_valid_source_copies": source_copies,
            "outside_selected_validation_view": outside_valid_view,
            "source_families_shared_with_valid": len(shared_families),
            "images_by_lighting": {condition: light_counts[condition] for condition in LIGHTING_CONDITIONS},
            "skus_with_neutral_and_store_led": sum({"neutral", "store_led"} <= lights for lights in sku_lights.values()),
        }

    gallery_codes = set(report["gallery"]["images_per_sku"])
    valid_counts = report["valid"]["images_per_sku"]
    missing_gallery = sorted(set(valid_counts) - gallery_codes)
    eligible_queries = sum(count for sku, count in valid_counts.items() if sku in gallery_codes)
    eligible_by_light = Counter(sample.lighting for sample in splits["valid"] if sample.sku in gallery_codes)
    blockers = []
    if report["train"]["skus"] < 2:
        blockers.append("Training requires at least two SKUs after filtering label conflicts and validation overlap.")
    if not eligible_queries:
        blockers.append("No validation SKU has a gallery reference after filtering label conflicts and validation overlap.")
    report["validation_coverage"] = {
        "queries_with_gallery": eligible_queries,
        "input_queries": len(inputs["valid"]),
        "total_queries": len(splits["valid"]),
        "skus_without_gallery": missing_gallery,
        "covered_queries_by_lighting": {condition: eligible_by_light[condition] for condition in LIGHTING_CONDITIONS},
    }
    report["validation_policy"] = {
        "max_sources_per_sku": max_valid_sources_per_sku,
        "selection_lighting": selection_lighting,
    }
    report["duplicate_check"] = {
        "files_scanned": len(sizes),
        "files_hashed": len(hashes),
        "input_bytes": sum(sizes.values()),
        "hashed_bytes": sum(sizes[path] for path in hashes),
    }
    report["label_conflicts"] = {
        "group_count": len(label_conflicts),
        "images_excluded": sum(len(copies) for copies in label_conflicts.values()),
        "groups": [
            {
                "sha256": digest.hex(),
                "copies": [
                    {"split": split, "item_code": sample.sku, "path": str(sample.path)}
                    for split, sample in copies
                ],
            }
            for digest, copies in label_conflicts.items()
        ],
    }
    report["lighting_manifest"] = {
        "matched_rows": len(lighting_labels) - len(unmatched_labels),
        "unmatched_rows": len(unmatched_labels),
        "first_unmatched_paths": [f"{split}/{name}" for split, name in sorted(unmatched_labels)[:10]],
    }
    report["training_blockers"] = blockers
    return splits, report
