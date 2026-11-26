#!/usr/bin/env python3
"""Read-only audit of an image dataset in YOLO (detection/segmentation) or class-folder layout.

Usage:
    python audit_cv_dataset.py <dataset_root> [--format auto|yolo|folders] [--names data.yaml|names.txt]
                               [--examples 5] [--json]

Detected layouts:
  yolo     <root>/images/<split>/*.jpg + <root>/labels/<split>/*.txt   or
           <root>/<split>/images/*.jpg + <root>/<split>/labels/*.txt   (one split if no split folders)
  folders  <root>/<split>/<class>/*.jpg  or  <root>/<class>/*.jpg       (image classification)

Reports per split: images, label files, images without labels, labels without
images, empty label files, instances per class, malformed lines, coordinates
outside [0, 1], zero-size boxes, class ids outside the class map, and exact
duplicate images within and across splits (SHA-256 of file bytes).

Never writes, moves or deletes anything. Prints counts and at most --examples
relative paths per finding. Images are hashed but not decoded, so pixel
dimensions, corrupt files and near-duplicates are NOT checked (see the skill's
references). Standard library only; PyYAML is used for data.yaml if installed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLIT_NAMES = {"train", "val", "valid", "validation", "test"}


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXT)


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_names(path: Path | None) -> list[str] | None:
    """Class names from a YOLO data.yaml ('names' list or {id: name}) or a names.txt (one per line)."""
    if path is None:
        return None
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError:
            return None
        names = (yaml.safe_load(text) or {}).get("names")
        if isinstance(names, dict):
            return [str(names[k]) for k in sorted(names, key=int)]
        return [str(n) for n in names] if isinstance(names, list) else None
    return [line.strip() for line in text.splitlines() if line.strip()]


def detect_layout(root: Path) -> tuple[str, dict[str, tuple[Path, Path | None]]]:
    """Return (format, {split: (image_dir, label_dir|None)})."""
    if (root / "images").is_dir() and (root / "labels").is_dir():
        subs = [d.name for d in (root / "images").iterdir() if d.is_dir()]
        if subs:
            return "yolo", {s: (root / "images" / s, root / "labels" / s) for s in sorted(subs)}
        return "yolo", {"all": (root / "images", root / "labels")}
    split_dirs = [d for d in root.iterdir() if d.is_dir() and d.name.lower() in SPLIT_NAMES]
    if split_dirs and all((d / "images").is_dir() for d in split_dirs):
        return "yolo", {d.name: (d / "images", d / "labels" if (d / "labels").is_dir() else None)
                        for d in sorted(split_dirs)}
    if split_dirs:
        return "folders", {d.name: (d, None) for d in sorted(split_dirs)}
    return "folders", {"all": (root, None)}


def _check_line(parts: list[str], n_classes: int | None) -> tuple[str | None, int | None, str]:
    """Return (problem or None, class_id, kind) for one YOLO label line."""
    if len(parts) < 5:
        return "malformed (fewer than 5 fields)", None, "box"
    kind = "box" if len(parts) == 5 else "segment"
    if kind == "segment" and (len(parts) - 1) % 2:
        return "malformed (odd number of polygon coordinates)", None, kind
    try:
        cls = int(parts[0])
        vals = [float(v) for v in parts[1:]]
    except ValueError:
        return "malformed (non-numeric value)", None, kind
    if cls < 0 or (n_classes is not None and cls >= n_classes):
        return "class id outside class map", cls, kind
    if any(v < 0 or v > 1 for v in vals):
        return "coordinate outside [0, 1]", cls, kind
    if kind == "box":
        x, y, w, h = vals
        if w <= 0 or h <= 0:
            return "zero or negative box size", cls, kind
        if x - w / 2 < -1e-6 or x + w / 2 > 1 + 1e-6 or y - h / 2 < -1e-6 or y + h / 2 > 1 + 1e-6:
            return "box extends outside the image", cls, kind
    return None, cls, kind


def audit(root: Path, fmt: str = "auto", names: list[str] | None = None, examples: int = 5) -> dict:
    detected, splits = detect_layout(root)
    fmt = detected if fmt == "auto" else fmt
    n_classes = len(names) if names else None
    report: dict = {"root": root.name, "format": fmt, "class_names": names, "splits": {}, "findings": {}}
    findings: dict[str, list[str]] = defaultdict(list)
    hashes: dict[str, list[tuple[str, str]]] = defaultdict(list)

    def add(kind: str, rel: str) -> None:
        findings[kind].append(rel)

    for split, (img_dir, lbl_dir) in splits.items():
        imgs = _images(img_dir)
        s: dict = {"images": len(imgs)}
        for p in imgs:
            hashes[_sha(p)].append((split, p.relative_to(root).as_posix()))
        if fmt == "folders":
            per_class = Counter(p.relative_to(img_dir).parts[0] for p in imgs if len(p.relative_to(img_dir).parts) > 1)
            loose = sum(1 for p in imgs if len(p.relative_to(img_dir).parts) == 1)
            s["images_per_class"] = dict(sorted(per_class.items()))
            if loose:
                s["images_outside_class_folders"] = loose
            report["splits"][split] = s
            continue
        labels = sorted(lbl_dir.rglob("*.txt")) if lbl_dir and lbl_dir.is_dir() else []
        img_keys = {p.relative_to(img_dir).with_suffix("").as_posix(): p for p in imgs}
        lbl_keys = {p.relative_to(lbl_dir).with_suffix("").as_posix(): p for p in labels} if lbl_dir else {}
        s["label_files"] = len(labels)
        instances: Counter = Counter()
        kinds: Counter = Counter()
        empty = 0
        for key, lp in lbl_keys.items():
            lines = [ln.split() for ln in lp.read_text(encoding="utf-8-sig", errors="replace").splitlines() if ln.strip()]
            if not lines:
                empty += 1
            rel = lp.relative_to(root).as_posix()
            for i, parts in enumerate(lines, start=1):
                problem, cls, kind = _check_line(parts, n_classes)
                if problem:
                    add(problem, f"{rel}:{i}")
                if cls is not None and problem in (None, "coordinate outside [0, 1]", "zero or negative box size",
                                                   "box extends outside the image"):
                    instances[cls] += 1
                    kinds[kind] += 1
        for key in sorted(set(img_keys) - set(lbl_keys)):
            add("image without label file", img_keys[key].relative_to(root).as_posix())
        for key in sorted(set(lbl_keys) - set(img_keys)):
            add("label file without image", lbl_keys[key].relative_to(root).as_posix())
        s["empty_label_files"] = empty
        s["instances_per_class"] = {(names[c] if names and 0 <= c < len(names) else str(c)): n
                                    for c, n in sorted(instances.items())}
        s["annotation_kinds"] = dict(kinds)
        report["splits"][split] = s
    for digest, where in hashes.items():
        if len(where) > 1:
            split_set = {sp for sp, _ in where}
            kind = "duplicate image across splits" if len(split_set) > 1 else "duplicate image within a split"
            add(kind, " == ".join(rel for _, rel in where))
    report["findings"] = {k: {"count": len(v), "examples": v[:examples]} for k, v in sorted(findings.items())}
    report["not_checked"] = ["pixel dimensions and corrupt images (files are not decoded)",
                             "near-duplicates (resized/re-encoded copies)", "group leakage (same scene/video/object)",
                             "label correctness (a valid box can still be wrong)"]
    return report


def _print(report: dict) -> None:
    print(f"dataset: {report['root']}  format: {report['format']}  "
          f"classes: {len(report['class_names']) if report['class_names'] else 'UNKNOWN (pass --names)'}")
    for split, s in report["splits"].items():
        print(f"\n[{split}]")
        for k, v in s.items():
            print(f"  {k}: {v}")
    print("\nfindings:" if report["findings"] else "\nfindings: none")
    for k, v in report["findings"].items():
        print(f"  {k}: {v['count']}")
        for e in v["examples"]:
            print(f"      {e}")
    print("\nnot checked: " + "; ".join(report["not_checked"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--format", choices=["auto", "yolo", "folders"], default="auto")
    ap.add_argument("--names", type=Path, help="data.yaml or names.txt with the class map")
    ap.add_argument("--examples", type=int, default=5, help="max example paths per finding (0 = counts only)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if not args.root.is_dir():
        print(f"not a directory: {args.root}", file=sys.stderr)
        return 2
    names = load_names(args.names)
    if names is None and args.names is None and (args.root / "data.yaml").is_file():
        names = load_names(args.root / "data.yaml")
    report = audit(args.root, args.format, names, max(args.examples, 0))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print(report)
    return 1 if report["findings"] else 0


if __name__ == "__main__":
    sys.exit(main())
