"""Read optional capture conditions for SKU images."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


LIGHTING_CONDITIONS = ("unknown", "neutral", "store_led")
SPLIT_KEYS = {"cropped_dataset": "train", "train": "train", "gallery": "gallery", "valid": "valid"}


@dataclass(frozen=True)
class LightingLabel:
    condition: str = "unknown"
    capture_id: str = ""


def load_lighting_labels(path: Path | None) -> dict[tuple[str, str], LightingLabel]:
    if path is None:
        return {}
    labels: dict[tuple[str, str], LightingLabel] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        if not {"split", "image_path", "lighting"} <= set(rows.fieldnames or []):
            raise ValueError(f"{path} needs the columns split, image_path and lighting")
        for row in rows:
            split = SPLIT_KEYS.get((row.get("split") or "").strip())
            condition = (row.get("lighting") or "").strip().lower()
            relative = PurePosixPath((row.get("image_path") or "").strip().replace("\\", "/"))
            if (split is None or condition not in LIGHTING_CONDITIONS[1:] or not relative.parts
                    or relative.is_absolute() or ".." in relative.parts or ":" in relative.parts[0]):
                raise ValueError(f"Invalid lighting label in {path}, line {rows.line_num}")
            key = split, relative.as_posix()
            if key in labels:
                raise ValueError(f"Duplicate lighting label in {path}, line {rows.line_num}: {key}")
            labels[key] = LightingLabel(condition, (row.get("capture_id") or "").strip().casefold())
    return labels
