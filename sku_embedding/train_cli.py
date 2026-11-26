"""Check data folders and train a MobileNetV3 SKU embedding model."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from .dataset import load_splits
from .files import PROJECT_ROOT, sidecar_path
from .lighting import load_lighting_labels
from .supervision import load_supervision


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--config-dir", type=Path, default=PROJECT_ROOT,
                        help="Directory with optional training labels and lighting.csv (default: project root).")
    parser.add_argument("--train-dir", type=Path, help="Override <data-root>/cropped_dataset.")
    parser.add_argument("--gallery-dir", type=Path, help="Override <data-root>/gallery.")
    parser.add_argument("--valid-dir", type=Path, help="Override <data-root>/valid.")
    parser.add_argument("--lookalike-groups", type=Path, help="Override <config-dir>/lookalike_groups.json.")
    parser.add_argument("--keyword-labels", type=Path, help="Override <config-dir>/keyword_labels.json.")
    parser.add_argument("--lighting-manifest", type=Path, help="CSV with split, image_path, lighting and optional capture_id.")
    parser.add_argument("--led-augmentation", action="store_true", help="Use mild color casts with no random hue rotation.")
    parser.add_argument("--select-on", choices=("all", "store_led"), default="all", help="Validation lighting scope for checkpoint selection.")
    parser.add_argument("--lookalike-weight", type=float, default=0.2)
    parser.add_argument("--keyword-weight", type=float, default=0.3)
    parser.add_argument("--preflight", action="store_true", help="Report SKU coverage and validation overlap.")
    parser.add_argument("--max-valid-sources-per-sku", type=int,
                        help="Evaluate up to this many distinct source images per SKU from the existing valid folder.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs")
    parser.add_argument("--run-name", help="Name for a new training run.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--validate-every", type=int, default=1, help="Validate at this interval, plus the first and last epochs.")
    parser.add_argument("--head-epochs", type=int, default=3, help="Warm-up epochs for ImageNet weights.")
    parser.add_argument("--image-size", type=int, default=320, help="Square embedding input size in pixels (default: 320).")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--from-scratch", action="store_true", help="Initialize without ImageNet weights.")
    args = parser.parse_args()

    if not args.config_dir.is_dir():
        parser.error(f"Configuration directory does not exist: {args.config_dir}")
    weights = (args.lookalike_weight, args.keyword_weight)
    if any(not math.isfinite(weight) or weight < 0 for weight in weights):
        parser.error("Auxiliary loss weights must be finite and nonnegative.")
    if args.validate_every < 1:
        parser.error("--validate-every must be at least one.")
    if args.image_size < 1:
        parser.error("--image-size must be positive.")
    if args.max_valid_sources_per_sku is not None and args.max_valid_sources_per_sku < 1:
        parser.error("--max-valid-sources-per-sku must be at least one.")
    if not args.preflight:
        if not args.run_name or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_name):
            parser.error("--run-name must use letters, digits, underscores or hyphens, and start with a letter or digit.")
        if args.epochs < 1 or args.batch_size < 2 or min(args.head_epochs, args.workers, args.seed) < 0:
            parser.error("Use at least one epoch and a batch size of at least two, with nonnegative warm-up, workers and seed.")
        run_dir = args.output_dir.resolve() / args.run_name
        if run_dir.exists():
            parser.error(f"Run directory already exists: {run_dir}. Choose a new --run-name.")

    paths = {
        "train": (args.train_dir or args.data_root / "cropped_dataset").resolve(),
        "gallery": (args.gallery_dir or args.data_root / "gallery").resolve(),
        "valid": (args.valid_dir or args.data_root / "valid").resolve(),
    }
    lookalike_path = sidecar_path(args.lookalike_groups, args.config_dir, "lookalike_groups.json")
    keyword_path = sidecar_path(args.keyword_labels, args.config_dir, "keyword_labels.json")
    lighting_path = sidecar_path(args.lighting_manifest, args.config_dir, "lighting.csv")
    try:
        supervision = load_supervision(lookalike_path, keyword_path)
        splits, report = load_splits(
            paths, load_lighting_labels(lighting_path),
            max_valid_sources_per_sku=args.max_valid_sources_per_sku, selection_lighting=args.select_on,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    report["lighting_manifest"]["path"] = str(lighting_path) if lighting_path else None
    report["image_size"] = args.image_size
    report["selection_scope"] = args.select_on
    if args.select_on == "store_led" and not report["validation_coverage"]["covered_queries_by_lighting"]["store_led"]:
        report["training_blockers"].append("Store LED selection needs labeled valid images with gallery references.")
    counts = report["train"]["images_per_sku"]
    report["supervision"] = {
        "lookalike_groups_path": str(lookalike_path) if lookalike_path else None,
        "lookalike_groups_in_file": len(supervision.groups),
        "lookalike_groups_with_train_pairs": len(supervision.active_groups(counts)),
        "lookalike_weight": args.lookalike_weight,
        "keyword_labels_path": str(keyword_path) if keyword_path else None,
        "keyword_vocabulary_size": len(supervision.vocabulary),
        "training_skus_with_keywords": len(set(counts) & supervision.keywords.keys()),
        "keyword_weight": args.keyword_weight,
    }
    if args.preflight:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        raise SystemExit(2 if report["training_blockers"] else 0)
    if report["training_blockers"]:
        parser.error(" ".join(report["training_blockers"]) + " Run --preflight for the SKU coverage report.")

    try:
        from .training import train
    except ModuleNotFoundError as error:
        parser.exit(1, f"{error}. Install dependencies from requirements.txt in the training environment.\n")
    train(args, run_dir, splits, report, supervision)


if __name__ == "__main__":
    main()
