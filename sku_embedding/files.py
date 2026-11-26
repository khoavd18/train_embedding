"""Resolve project inputs and write reports."""

from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def sidecar_path(override: Path | None, config_dir: Path, filename: str) -> Path | None:
    if override is not None:
        return override.resolve()
    candidate = (config_dir / filename).resolve()
    return candidate if candidate.is_file() else None


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
