"""Compare full-gallery and same-brand retrieval with an existing checkpoint."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import sys
from pathlib import Path

import torch

from .dataset import load_splits
from .evaluation import evaluate
from .files import PROJECT_ROOT, sidecar_path, write_json
from .lighting import load_lighting_labels
from .loader_options import add_loader_options
from .mobilenetv3_embedding import MobileNetV3EmbeddingClassifier
from .supervision import load_supervision
from .training import make_loader


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--gallery-dir", type=Path, help="Override <data-root>/gallery for this evaluation.")
    parser.add_argument("--config-dir", type=Path, default=PROJECT_ROOT,
                        help="Directory with sku_brands.json and optional evaluation labels (default: project root).")
    parser.add_argument("--brand-map", type=Path, help="Override <config-dir>/sku_brands.json.")
    parser.add_argument("--lighting-manifest", type=Path)
    parser.add_argument("--full-validation", action="store_true",
                        help="Evaluate uncapped valid. Diagnostic only: images outside the training holdout may share training sources.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    add_loader_options(parser)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    if args.prefetch_factor < 1:
        parser.error("--prefetch-factor must be positive.")
    if not args.config_dir.is_dir():
        parser.error(f"Configuration directory does not exist: {args.config_dir}")
    brand_path = sidecar_path(args.brand_map, args.config_dir, "sku_brands.json")
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Use a positive --batch-size and nonnegative --workers.")
    output = (args.output or args.checkpoint.with_name("brand_eval.json")).resolve()
    if output.exists():
        parser.error(f"Report already exists: {output}. Choose another --output.")
    cuda_available = torch.cuda.is_available()
    if args.device == "cuda" and not cuda_available:
        parser.error("CUDA is unavailable in this Python environment.")
    device = torch.device(("cuda" if cuda_available else "cpu") if args.device == "auto" else args.device)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    image_size = config["dataset"].get("image_size")
    if config["model"]["name"] != "mobilenet_v3_large" or type(image_size) is not int or image_size < 1:
        parser.error("This evaluator expects the project's MobileNetV3 checkpoint with a valid image size.")
    policy = config["dataset"].get("validation_policy", {})
    active_policy = {} if args.full_validation else policy
    paths = {
        "train": (args.data_root / "cropped_dataset").resolve(),
        "gallery": (args.gallery_dir or args.data_root / "gallery").resolve(),
        "valid": (args.data_root / "valid").resolve(),
    }
    print("Checking the dataset and reconstructing the validation selection from the checkpoint.", flush=True)
    try:
        brand_map = json.loads(brand_path.read_text(encoding="utf-8-sig")) if brand_path else {}
        if not isinstance(brand_map, dict) or any(not isinstance(value, str) or not value for value in brand_map.values()):
            raise ValueError("Brand map must contain item_code keys and nonempty brand names.")
        lighting_path = sidecar_path(args.lighting_manifest, args.config_dir, "lighting.csv")
        splits, data = load_splits(
            paths, load_lighting_labels(lighting_path),
            max_valid_sources_per_sku=active_policy.get("max_sources_per_sku"),
            selection_lighting=active_policy.get("selection_lighting", "all"),
            file_cache_policy=args.file_cache_policy,
        )
        lookalike_path = sidecar_path(None, args.config_dir, "lookalike_groups.json")
        supervision = load_supervision(lookalike_path, None)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    gallery_skus = list(data["gallery"]["images_per_sku"])
    gallery_to_idx = {sku: index for index, sku in enumerate(gallery_skus)}
    covered_valid = [sample for sample in splits["valid"] if sample.sku in gallery_to_idx]
    if not covered_valid:
        parser.error("No validation images have an eligible gallery reference.")
    missing_brands = sorted(set(gallery_skus) - brand_map.keys())
    for warning in data.get("warnings", []):
        print(f"Warning | {warning}", file=sys.stderr, flush=True)
    if missing_brands:
        print("Warning | Brand map absent/incomplete; reporting overall and lookalike retrieval only, without same-brand scores.", file=sys.stderr)
    if args.full_validation:
        print("Warning | Full validation is diagnostic, not an independent test: queries outside the original holdout may share training sources.", file=sys.stderr)

    model = MobileNetV3EmbeddingClassifier(
        len(checkpoint["class_to_idx"]), config["model"]["embedding_dim"],
        dropout=config["model"].get("dropout", 0.2), pretrained=False,
        mid_features=config["model"].get("mid_features", False),
        gem_pooling=config["model"].get("gem_pooling", False),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    args.led_augmentation = False
    args.led_aug_profile = "none"
    args.synthetic_led_consistency_weight = 0.0
    gallery_loader = make_loader(splits["gallery"], gallery_to_idx, args, device, image_size=image_size)
    valid_loader = make_loader(
        covered_valid, gallery_to_idx, args, device, return_lighting=True, image_size=image_size,
    )
    eval_brands = {sku: brand_map[sku] for sku in gallery_skus} if not missing_brands else None
    print(f"Device: {device} | Gallery: {len(splits['gallery'])} images | Covered valid: {len(covered_valid)}", flush=True)
    full = evaluate(model, gallery_loader, valid_loader, gallery_skus, device, sku_brands=eval_brands, progress_every=20)
    same_brand = full.pop("same_brand", None)
    lookalike_skus = {
        sku for group in supervision.groups if len(gallery_to_idx.keys() & set(group)) >= 2 for sku in group
    }
    for scores in (full, same_brand):
        if scores is None:
            continue
        rows = [row for sku, row in scores["per_sku"].items() if sku in lookalike_skus]
        scores["lookalike_skus_evaluated"] = len(rows)
        scores["lookalike_queries_evaluated"] = sum(row["queries"] for row in rows)
        scores["lookalike_macro_recall_at_1"] = (
            sum(row["recall_at_1"] for row in rows) / len(rows) if rows else None
        )
        scores["lookalike_macro_recall_at_3"] = (
            sum(row["recall_at_3"] for row in rows) / len(rows) if rows else None
        )
        support = scores["lookalike_queries_evaluated"]
        for k in (1, 3, 5):
            scores[f"lookalike_macro_recall_at_{k}"] = (
                sum(row[f"recall_at_{k}"] for row in rows) / len(rows) if rows else None
            )
            scores[f"lookalike_micro_recall_at_{k}"] = (
                sum(row["queries"] * row[f"recall_at_{k}"] for row in rows) / support if support else None
            )
    by_brand: dict[str, list[str]] = defaultdict(list)
    for sku in (same_brand or {}).get("per_sku", {}):
        by_brand[eval_brands[sku]].append(sku)
    brand_summary = {
        brand: {
            "skus_with_queries": len(skus),
            "queries": sum(full["per_sku"][sku]["queries"] for sku in skus),
            "full_gallery_macro_recall_at_1": sum(full["per_sku"][sku]["recall_at_1"] for sku in skus) / len(skus),
            "full_gallery_macro_recall_at_3": sum(full["per_sku"][sku]["recall_at_3"] for sku in skus) / len(skus),
            "same_brand_macro_recall_at_1": sum(same_brand["per_sku"][sku]["recall_at_1"] for sku in skus) / len(skus),
            "same_brand_macro_recall_at_3": sum(same_brand["per_sku"][sku]["recall_at_3"] for sku in skus) / len(skus),
        }
        for brand, skus in sorted(by_brand.items())
    }
    saved = checkpoint.get("validation", {})
    replay = {
        "checkpoint_queries": saved.get("queries"),
        "checkpoint_full_gallery_macro_recall_at_1": saved.get("macro_recall_at_1"),
        "same_per_sku_query_counts": {
            sku: row["queries"] for sku, row in full["per_sku"].items()
        } == {sku: row["queries"] for sku, row in saved.get("per_sku", {}).items()},
        "matches_checkpoint_full_gallery_macro_recall_at_1": (
            saved.get("macro_recall_at_1") is not None
            and math.isclose(full["macro_recall_at_1"], saved["macro_recall_at_1"], abs_tol=1e-6)
        ),
    }
    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "image_size": image_size,
        "mid_features": model.mid_features,
        "gem_pooling": model.gem_pooling,
        "gem_mix": model.avgpool.mix.item() if model.gem_pooling else 0.0,
        "epoch": checkpoint["epoch"],
        "gallery_dir": str(paths["gallery"]),
        "gallery_images": len(splits["gallery"]),
        "validation_policy": data["validation_policy"],
        "checkpoint_validation_policy": policy,
        "full_validation_diagnostic": args.full_validation,
        "independent_test": False,
        "warnings": data.get("warnings", []) + (["Uncapped validation may overlap sources used during training."] if args.full_validation else []),
        "data_checks": data,
        "validation_coverage": data["validation_coverage"],
        "replay_check": replay,
        "full_gallery": full,
        "same_brand": same_brand,
        "by_brand": brand_summary,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    print(
        f"Full-gallery R@1: {full['macro_recall_at_1']:.2%} | R@3: {full['macro_recall_at_3']:.2%} | "
        + (f"Same-brand R@1: {same_brand['macro_recall_at_1']:.2%} | R@3: {same_brand['macro_recall_at_3']:.2%}" if same_brand else "Same-brand unavailable"),
        flush=True,
    )
    for label, scores in (("Overall", full), ("Same-brand", same_brand)):
        if scores is None:
            continue
        for group, prefix in (("all", ""), ("lookalike", "lookalike_")):
            for avg in ("macro", "micro"):
                values = [scores.get(f"{prefix}{avg}_recall_at_{k}") for k in (1, 3, 5)]
                text = " / ".join(f"{v:.2%}" if v is not None else "n/a" for v in values)
                print(f"{label} | {group} {avg} R@1/R@3/R@5: {text}", flush=True)
    if same_brand is not None and same_brand["lookalike_macro_recall_at_1"] is not None:
        print(
            f"Lookalike ({same_brand['lookalike_skus_evaluated']} SKUs) "
            f"Full-gallery R@1/R@3: {full['lookalike_macro_recall_at_1']:.2%} / {full['lookalike_macro_recall_at_3']:.2%} | "
            f"Same-brand R@1/R@3: {same_brand['lookalike_macro_recall_at_1']:.2%} / {same_brand['lookalike_macro_recall_at_3']:.2%}",
            flush=True,
        )
    print(f"Report: {output}", flush=True)


if __name__ == "__main__":
    main()
