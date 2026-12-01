"""Check data folders and train a MobileNetV3 SKU embedding model."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

from .dataset import load_splits
from .files import PROJECT_ROOT, sidecar_path
from .host_memory import memory_log
from .lighting import LED_AUG_PROFILES, load_lighting_labels, resolve_led_aug_profile
from .loader_options import add_loader_options
from .lr_schedule import DEFAULT_BACKBONE_LR, DEFAULT_HEAD_LR, DEFAULT_MIN_LR_RATIO, LR_SCHEDULERS
from .supervision import load_supervision


def _provided_cli_options(argv: list[str] | None = None) -> frozenset[str]:
    tokens = sys.argv[1:] if argv is None else argv
    return frozenset(
        token.split("=", 1)[0] for token in tokens if token.startswith("--")
    )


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
    parser.add_argument("--led-aug-profile", choices=LED_AUG_PROFILES,
                        help="LED simulation profile during training (default: mild with --led-augmentation, else none).")
    parser.add_argument("--select-on", choices=("all", "store_led"), default="all", help="Validation lighting scope for checkpoint selection.")
    parser.add_argument("--lookalike-weight", type=float, default=0.2)
    parser.add_argument("--keyword-weight", type=float, default=0.3)
    parser.add_argument("--cosine-scale", type=float,
                        help="Scale for the cosine SKU classifier. Use 0 for the linear head. "
                             "By default reuse the checkpoint setting or use 0.")
    parser.add_argument("--mid-features", action="store_true",
                        help="Pool block 12 alongside the final block. Resume inherits the mode from the checkpoint.")
    parser.add_argument("--gem-pooling", action="store_true",
                        help="Blend average pooling with GeM on the final block. Resume inherits the checkpoint mode.")
    parser.add_argument("--cross-light-weight", type=float, default=0.0,
                        help="Pull same-SKU neutral/LED embeddings together (default: 0, disabled).")
    parser.add_argument("--synthetic-led-consistency-weight", type=float, default=0.0,
                        help="Pull clean and synthetic LED embeddings from the same crop together (default: 0, disabled).")
    parser.add_argument("--preflight", action="store_true", help="Report SKU coverage and validation overlap.")
    parser.add_argument("--max-valid-sources-per-sku", type=int,
                        help="Evaluate up to this many distinct source images per SKU from the existing valid folder.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs")
    parser.add_argument("--run-name", help="Name for a new training run.")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--resume", type=Path, help="Continue the same run with its original keyword vocabulary.")
    initialization.add_argument("--finetune", type=Path,
                                help="Start a new run from model weights, resetting epochs/optimizer/best score; "
                                     "allow keywords appended after the checkpoint vocabulary.")
    parser.add_argument("--epochs", type=int, default=30,
                        help="Total target epoch for --resume; number of new epochs for --finetune.")
    parser.add_argument("--validate-every", type=int, default=1, help="Validate at this interval, plus the first and last epochs.")
    parser.add_argument("--log-every", type=int, default=50,
                        help="Refresh losses and plain logs every N batches (default: 50, 0 disables progress).")
    parser.add_argument("--head-epochs", type=int, default=3, help="Warm-up epochs for ImageNet weights.")
    parser.add_argument("--backbone-lr", type=float, default=DEFAULT_BACKBONE_LR,
                        help=f"AdamW learning rate for backbone parameters (default: {DEFAULT_BACKBONE_LR:g}).")
    parser.add_argument("--head-lr", type=float, default=DEFAULT_HEAD_LR,
                        help=f"AdamW learning rate for embedding, classifier, and keyword heads (default: {DEFAULT_HEAD_LR:g}).")
    parser.add_argument("--lr-scheduler", choices=LR_SCHEDULERS, default="none",
                        help="Learning-rate schedule after head warm-up / across unfrozen epochs (default: none).")
    parser.add_argument("--min-lr-ratio", type=float, default=DEFAULT_MIN_LR_RATIO,
                        help="Minimum LR fraction of initial LR reached at final epoch under --lr-scheduler cosine "
                             f"(default: {DEFAULT_MIN_LR_RATIO:g}).")
    parser.add_argument("--image-size", type=int, default=320, help="Square embedding input size in pixels (default: 320).")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-train-batches", type=int,
                        help="Limit batches per epoch for a resource smoke test; omit for actual training.")
    parser.add_argument("--workers", type=int, default=0)
    add_loader_options(parser, training=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--from-scratch", action="store_true", help="Initialize without ImageNet weights.")
    args = parser.parse_args()
    args._provided_cli_options = _provided_cli_options()
    if min(args.workers, args.eval_workers) < 0 or args.prefetch_factor < 1:
        parser.error("Workers must be nonnegative and --prefetch-factor must be positive.")
    if args.max_train_batches is not None and args.max_train_batches < 1:
        parser.error("--max-train-batches must be positive.")

    initialization_path = args.resume or args.finetune
    if initialization_path is not None:
        if args.from_scratch:
            parser.error("--from-scratch cannot be combined with --resume or --finetune.")
        initialization_path = initialization_path.resolve()
        if not initialization_path.is_file():
            parser.error(f"Initialization checkpoint does not exist: {initialization_path}")
        if args.resume is not None:
            args.resume = initialization_path
        else:
            args.finetune = initialization_path
    if not args.config_dir.is_dir():
        parser.error(f"Configuration directory does not exist: {args.config_dir}")
    try:
        args.led_aug_profile = resolve_led_aug_profile(args.led_augmentation, args.led_aug_profile)
    except ValueError as error:
        parser.error(str(error))
    args.led_augmentation = args.led_aug_profile != "none"
    weights = (args.lookalike_weight, args.keyword_weight, args.cross_light_weight, args.synthetic_led_consistency_weight)
    if any(not math.isfinite(weight) or weight < 0 for weight in weights):
        parser.error("Auxiliary loss weights must be finite and nonnegative.")
    if not math.isfinite(args.backbone_lr) or args.backbone_lr <= 0 or not math.isfinite(args.head_lr) or args.head_lr <= 0:
        parser.error("--backbone-lr and --head-lr must be finite and positive.")
    if not math.isfinite(args.min_lr_ratio) or not 0.0 <= args.min_lr_ratio <= 1.0:
        parser.error("--min-lr-ratio must be finite and in [0, 1].")
    if args.cosine_scale is not None and (not math.isfinite(args.cosine_scale) or args.cosine_scale < 0):
        parser.error("--cosine-scale must be finite and nonnegative.")
    if args.synthetic_led_consistency_weight and args.led_aug_profile == "none":
        parser.error("--synthetic-led-consistency-weight requires --led-aug-profile shelf_led or mild.")
    if args.validate_every < 1:
        parser.error("--validate-every must be at least one.")
    if args.log_every < 0:
        parser.error("--log-every must be nonnegative.")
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
    show_progress = not args.preflight and args.log_every > 0
    try:
        supervision = load_supervision(lookalike_path, keyword_path)
        if show_progress:
            print("Preflight | Scanning cropped_dataset, gallery and valid", flush=True)
            print(memory_log("Before dataset scan"), flush=True)
        splits, report = load_splits(
            paths, load_lighting_labels(lighting_path),
            max_valid_sources_per_sku=args.max_valid_sources_per_sku, selection_lighting=args.select_on,
            file_progress_every=5_000 if show_progress else 0,
            file_cache_policy=args.file_cache_policy,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    report["lighting_manifest"]["path"] = str(lighting_path) if lighting_path else None
    if not args.preflight:
        if show_progress:
            print(memory_log("After dataset scan"), flush=True)
        for warning in report.get("warnings", []):
            print(f"Warning | {warning}", flush=True)
    report["image_size"] = args.image_size
    report["max_train_batches"] = args.max_train_batches
    report["loader"] = {"train_workers": args.workers, "eval_workers": args.eval_workers,
                        "prefetch_factor": args.prefetch_factor if args.workers else None,
                        "pin_memory": args.pin_memory, "persistent_train_workers": args.persistent_workers and args.workers > 0}
    report["selection_scope"] = args.select_on
    if args.select_on == "store_led" and not report["validation_coverage"]["covered_queries_by_lighting"]["store_led"]:
        report["training_blockers"].append("Store LED selection needs labeled valid images with gallery references.")
    if args.cross_light_weight and not report["train"]["cross_light_pair_capacity"]:
        report["training_blockers"].append(
            "Cross-light loss needs at least one training SKU with both neutral and store_led labels in the lighting manifest."
        )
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
        "cosine_scale": args.cosine_scale,
        "cross_light_weight": args.cross_light_weight,
        "led_aug_profile": args.led_aug_profile,
        "synthetic_led_consistency_weight": args.synthetic_led_consistency_weight,
        "backbone_lr": args.backbone_lr,
        "head_lr": args.head_lr,
        "lr_scheduler": args.lr_scheduler,
        "min_lr_ratio": args.min_lr_ratio,
    }
    if args.preflight:
        if initialization_path is not None:
            try:
                from torch import nn
                from .checkpoints import load_for_finetune, load_for_resume, restore_keyword_head

                labels = {}
                for sample in splits["train"]:
                    labels.setdefault(sample.sku, sample.label)
                item_codes = {sku: index for index, sku in enumerate(counts)}
                mapping = {
                    "class_to_idx": {labels[sku]: index for sku, index in item_codes.items()},
                    "item_code_to_idx": item_codes,
                }
                if args.finetune is not None:
                    source = load_for_finetune(initialization_path, mapping, image_size=args.image_size)
                else:
                    source = load_for_resume(
                        initialization_path, mapping, epochs=args.epochs, image_size=args.image_size,
                        validation_policy=report["validation_policy"],
                    )
                use_keywords = args.keyword_weight > 0 and supervision.vocabulary and set(counts) & supervision.keywords.keys()
                keyword_head = nn.Linear(source["config"]["model"]["embedding_dim"], len(supervision.vocabulary)) if use_keywords else None
                transfer = restore_keyword_head(
                    keyword_head, source, supervision.vocabulary, allow_expansion=args.finetune is not None,
                )
                report["initialization"] = {
                    "mode": "finetune" if args.finetune is not None else "resume",
                    "checkpoint": str(initialization_path), "source_epoch": source["epoch"],
                    "first_epoch": 1 if args.finetune is not None else source["epoch"] + 1,
                    "keyword_transfer": transfer, "training_started": False,
                }
            except (OSError, ValueError, RuntimeError, KeyError, ModuleNotFoundError) as error:
                report["training_blockers"].append(f"Checkpoint initialization: {error}")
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
