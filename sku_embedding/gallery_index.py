"""Build a new, traceable brand-filtered gallery without training or source edits."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from .dataset import IMAGE_EXTENSIONS, Sample, item_code
from .mobilenetv3_embedding import MobileNetV3EmbeddingClassifier
from .training import ImageDataset


STATUS = "experimental_requires_runtime_catalog_alignment"
BRAND_PATTERN = re.compile(r"[A-Z0-9]+(?:_[A-Z0-9]+)*")
# These are the canonical identities in the existing full-app 21-brand contract.
# Do not guess aliases (POND_S/P_S/CLEARMEN) from arbitrary folder labels.
CANONICAL_BRANDS = {
    "AXE", "BEST_FOODS", "CLEAR", "CLOSE_UP", "COMFORT", "DOVE", "HAZELINE",
    "KNORR", "LIFEBUOY", "LUX", "OMO", "PONDS", "PS", "REXONA", "SIMPLE",
    "SUNLIGHT", "SUNSILK", "SURF", "TRESEMME", "VASELINE", "VIM",
}
SKU_PATTERN = re.compile(r"[0-9]{8}")
UUID_PATTERN = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _fingerprint(value) -> str:
    return "sha256:" + hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def _digest_value(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("SHA-256 values must be strings")
    value = value.removeprefix("sha256:").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"Invalid SHA-256 value: {value!r}")
    return value


def _source_uuids(row: dict) -> set[str]:
    values = []
    for field in ("path", "source_path", "source_photo", "source_image", "source_uuid", "family_id"):
        if row.get(field):
            values.append(str(row[field]))
    supplied = row.get("source_uuids", [])
    if isinstance(supplied, str):
        supplied = [supplied]
    if not isinstance(supplied, list):
        raise ValueError("source_uuids must be a list or string")
    values.extend(str(value) for value in supplied)
    return {match.casefold() for value in values for match in UUID_PATTERN.findall(value)}


def _query_exclusions(rows: list[dict]) -> dict[str, set[str]]:
    exclusions = {key: set() for key in ("sha256", "uuid", "capture_id", "source_group", "family_id")}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Query manifest rows must be objects")
        for field in ("sha256", "image_sha256"):
            if row.get(field):
                exclusions["sha256"].add(_digest_value(row[field]))
        exclusions["uuid"].update(_source_uuids(row))
        for field in ("capture_id", "source_group", "family_id"):
            if row.get(field):
                exclusions[field].add(str(row[field]))
    return exclusions


def _checkpoint_identities(checkpoint: dict) -> tuple[dict[str, int], list[dict]]:
    classes = checkpoint.get("class_to_idx")
    if not isinstance(classes, dict) or not classes:
        raise ValueError("Checkpoint must contain nonempty class_to_idx")
    if any(not isinstance(name, str) or type(index) is not int for name, index in classes.items()):
        raise ValueError("Checkpoint class labels/indexes must be strings/integers")
    if sorted(classes.values()) != list(range(len(classes))):
        raise ValueError("Checkpoint class indexes must be unique and contiguous")
    identities = []
    inferred = {}
    for label, index in sorted(classes.items(), key=lambda row: row[1]):
        code = item_code(label)
        if not SKU_PATTERN.fullmatch(code) or code in inferred:
            raise ValueError("Checkpoint must identify one unique eight-digit SKU per class")
        inferred[code] = index
        identities.append({"class_index": index, "item_code": code, "checkpoint_class_name": label})
    supplied = checkpoint.get("item_code_to_idx", inferred)
    if supplied != inferred:
        raise ValueError("Checkpoint item_code_to_idx disagrees with class labels/indexes")
    return inferred, identities


def _brand_rows(metadata: list[dict]) -> dict[str, list[int]]:
    index = defaultdict(list)
    for number, row in enumerate(metadata):
        index[row["brand"]].append(number)
    return dict(sorted(index.items()))


def _resolve_device(name: str) -> torch.device:
    if name not in {"cpu", "cuda", "auto"}:
        raise ValueError("device must be cpu, cuda, or auto")
    if name == "cpu":
        return torch.device("cpu")
    available = torch.cuda.is_available()
    if name == "cuda" and not available:
        raise ValueError("CUDA requested but unavailable")
    return torch.device("cuda" if available else "cpu")


def build_gallery_index(
    *, checkpoint_path: str | Path, references_path: str | Path,
    brand_map_path: str | Path, output_dir: str | Path,
    query_manifest_path: str | Path | None = None,
    excluded_sha256_path: str | Path | None = None,
    batch_size: int = 16, device: str = "cpu", copy_images: bool = True,
    require_complete: bool = True, threads: int = 2,
) -> dict:
    """Create a fresh compatible four-file bundle plus provenance and copied images.

    Catalog/mapping versions describe checkpoint labels and the provided brand
    map. They do not certify workbook identities or authorize replacing an app's
    configured catalog. No valid/query image may be added as a reference.
    """
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists; choose a new version: {output}")
    if batch_size < 1 or threads < 1:
        raise ValueError("batch_size and threads must be positive")
    checkpoint_path = Path(checkpoint_path).resolve()
    references_path = Path(references_path).resolve()
    brand_map_path = Path(brand_map_path).resolve()
    checkpoint_sha = sha256_file(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    class_to_idx, identities = _checkpoint_identities(checkpoint)
    model_config = checkpoint["config"]["model"]
    image_size = checkpoint["config"]["dataset"]["image_size"]
    if model_config.get("name") != "mobilenet_v3_large" or model_config.get("embedding_dim") != 256:
        raise ValueError("Expected the project's MobileNetV3 256-D checkpoint")
    if type(image_size) is not int or image_size < 1:
        raise ValueError("Checkpoint image_size must be a positive integer")
    brands = _read_json(brand_map_path)
    if not isinstance(brands, dict) or set(brands) != set(class_to_idx):
        raise ValueError("Brand map must cover exactly the checkpoint SKU codes")
    if any(not isinstance(brand, str) or not BRAND_PATTERN.fullmatch(brand) or brand not in CANONICAL_BRANDS
           for brand in brands.values()):
        raise ValueError("Use explicit canonical uppercase brand tokens; aliases/blank brands are not inferred")
    input_rows = _read_json(references_path)
    if not isinstance(input_rows, list) or not input_rows:
        raise ValueError("References must be a nonempty JSON list")
    query_rows = _read_json(Path(query_manifest_path).resolve()) if query_manifest_path else []
    if not isinstance(query_rows, list):
        raise ValueError("Query manifest must be a JSON list")
    forbidden = _query_exclusions(query_rows)
    blocked_values = _read_json(Path(excluded_sha256_path).resolve()) if excluded_sha256_path else []
    if not isinstance(blocked_values, list):
        raise ValueError("Excluded SHA-256 file must contain a JSON list")
    blocked = {_digest_value(value) for value in blocked_values}
    accepted, excluded = [], []
    seen = {}
    snapshots = {}
    for number, supplied_row in enumerate(input_rows):
        if not isinstance(supplied_row, dict) or not {"path", "sku", "sha256", "family_id", "origin"} <= supplied_row.keys():
            raise ValueError(f"Reference {number} needs path, sku, sha256, family_id, and origin")
        row = dict(supplied_row)
        sku = row["sku"]
        if not isinstance(sku, str) or sku not in class_to_idx:
            raise ValueError(f"Reference SKU absent from checkpoint: {sku!r}")
        if not isinstance(row["family_id"], str) or not isinstance(row["origin"], str) or not row["origin"]:
            raise ValueError("Reference family_id/origin must be strings; origin must be nonempty")
        if not isinstance(row["path"], str) or not row["path"]:
            raise ValueError("Reference paths must be nonempty strings")
        path = Path(row["path"])
        path = (references_path.parent / path).resolve() if not path.is_absolute() else path.resolve()
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Reference image does not exist or has unsupported extension: {path}")
        row.update(path=str(path), sha256=_digest_value(row["sha256"]))
        actual = sha256_file(path)
        if actual != row["sha256"]:
            raise ValueError(f"Reference SHA-256 mismatch: {path}")
        stat = path.stat()
        snapshots[str(path)] = (stat.st_size, stat.st_mtime_ns)
        if actual in blocked:
            excluded.append({"path": str(path), "sku": sku, "sha256": actual, "reason": "explicit_sha256_blacklist"})
            continue
        for field in ("capture_id", "source_group", "family_id"):
            if row.get(field) and str(row[field]) in forbidden[field]:
                raise ValueError(f"Query/reference {field} overlap: {path}")
        if actual in forbidden["sha256"] or _source_uuids(row) & forbidden["uuid"]:
            raise ValueError(f"Query/reference image or source UUID overlap: {path}")
        if actual in seen:
            previous = seen[actual]
            if previous["sku"] != sku:
                raise ValueError(f"Identical reference assigned different SKUs: {previous['path']} and {path}")
            excluded.append({"path": str(path), "sku": sku, "sha256": actual, "reason": "same_sku_exact_duplicate",
                             "retained_path": previous["path"]})
            continue
        row["source_uuids"] = sorted(_source_uuids(row))
        seen[actual] = row
        accepted.append(row)
    if not accepted:
        raise ValueError("No usable gallery references remain")
    missing = sorted(set(class_to_idx) - {row["sku"] for row in accepted})
    if require_complete and missing:
        raise ValueError(f"Gallery is missing checkpoint SKU coverage: {missing}")

    record_by_code = {row["item_code"]: row for row in identities}
    catalog_records = [{**row, "item_name": row["checkpoint_class_name"][8:].lstrip("_ -") or row["item_code"],
                        "brand": brands[row["item_code"]]} for row in identities]
    catalog_version = _fingerprint({"identity_source": "checkpoint_numeric_prefix_and_explicit_brand_map", "records": catalog_records})
    model_version = "sha256:" + checkpoint_sha
    mapping_version = _fingerprint({"model_version": model_version, "catalog_version": catalog_version, "classes": identities})
    preprocessing = {"image_size": image_size, "resize": "fit_with_black_pad_no_stretch",
                     "normalization": "ImageNet mean/std", "training_augmentation": False}
    preprocessing_version = _fingerprint(preprocessing)
    target_device = _resolve_device(device)
    if target_device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(threads)
    model = MobileNetV3EmbeddingClassifier(
        len(class_to_idx), 256, dropout=float(model_config.get("dropout", 0.2)), pretrained=False,
        cosine_scale=float(checkpoint["config"].get("training", {}).get("cosine_scale", 0.0)),
        mid_features=bool(model_config.get("mid_features", False)),
        gem_pooling=bool(model_config.get("gem_pooling", False)),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(target_device).eval()
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "build_state.json", {"status": "building", "source_images_modified": False})
    started = monotonic()
    try:
        metadata = []
        samples = []
        for row in accepted:
            source = Path(row["path"])
            if copy_images:
                image_path = output / "gallery" / row["sku"] / (row["sha256"][:16] + source.suffix.lower())
                image_path.parent.mkdir(parents=True, exist_ok=True)
                if image_path.exists():
                    raise ValueError(f"Short copied image filename collision: {image_path}")
                shutil.copyfile(source, image_path)
                if sha256_file(image_path) != row["sha256"]:
                    raise ValueError(f"Copied image SHA-256 mismatch: {image_path}")
            else:
                image_path = source
            identity = record_by_code[row["sku"]]
            label = identity["checkpoint_class_name"]
            meta = {**row, "gallery_index": len(metadata), "item_code": row["sku"],
                    "item_name": label[8:].lstrip("_ -") or row["sku"], "brand": brands[row["sku"]],
                    "class_name": label, "legacy_class_name": label,
                    "image_path": str(image_path), "image_sha256": "sha256:" + row["sha256"],
                    "source_image_path": str(source), "source_image_id": row.get("source_image_id", row["family_id"]),
                    "model_version": model_version, "catalog_version": catalog_version,
                    "mapping_version": mapping_version, "preprocessing_version": preprocessing_version}
            metadata.append(meta)
            samples.append(Sample(image_path, row["sku"], label))
        dataset = ImageDataset(samples, class_to_idx, False, image_size=image_size)
        matrix = np.empty((len(samples), 256), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(dataset), batch_size):
                batch = torch.stack([dataset[i][0] for i in range(start, min(start + batch_size, len(dataset)))])
                vectors = model.extract_embedding(batch.to(target_device)).float()
                if vectors.shape != (len(batch), 256) or not torch.isfinite(vectors).all():
                    raise ValueError("Model produced invalid embedding shape or nonfinite values")
                if (vectors.norm(dim=1) <= 1e-12).any():
                    raise ValueError("Model produced a zero-norm embedding")
                matrix[start:start + len(batch)] = F.normalize(vectors, p=2, dim=1).cpu().numpy()
                if start == 0 or (start // batch_size + 1) % 25 == 0 or start + len(batch) == len(dataset):
                    print(f"Gallery | {start + len(batch):,}/{len(dataset):,} references | {target_device}", flush=True)
        for source, before in snapshots.items():
            stat = Path(source).stat()
            if (stat.st_size, stat.st_mtime_ns) != before:
                raise ValueError(f"Source changed while building gallery: {source}")
        if sha256_file(checkpoint_path) != checkpoint_sha:
            raise ValueError("Checkpoint changed during gallery build")
        brand_index = _brand_rows(metadata)
        np.save(output / "embeddings.npy", matrix, allow_pickle=False)
        with (output / "metadata.jsonl").open("w", encoding="utf-8") as handle:
            for row in metadata:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        torch.save({brand: torch.tensor(rows, dtype=torch.long, device="cpu") for brand, rows in brand_index.items()}, output / "brand_index.pt")
        _write_json(output / "references.json", metadata)
        _write_json(output / "excluded_references.json", excluded)
        _write_json(output / "catalog_snapshot.json", {"status": STATUS, "catalog_version": catalog_version,
                    "identity_source": "checkpoint labels and user-provided brands; not an approved workbook catalog",
                    "records": catalog_records})
        _write_json(output / "checkpoint_item_codes.json", {"status": STATUS, "model_version": model_version,
                    "catalog_version": catalog_version, "mapping_version": mapping_version, "classes": identities})
        manifest = {
            "schema_version": 1, "status": STATUS, "entry_count": len(metadata),
            "item_count": len({row["item_code"] for row in metadata}), "checkpoint_item_count": len(class_to_idx),
            "brand_count": len(brand_index), "embedding_dimension": 256, "l2_normalized": True,
            "similarity": "cosine", "cosine_is_calibrated_probability": False,
            "model_version": model_version, "checkpoint_sha256": checkpoint_sha,
            "checkpoint_path": str(checkpoint_path), "checkpoint_epoch": checkpoint.get("epoch"),
            "model_config": model_config, "catalog_version": catalog_version, "mapping_version": mapping_version,
            "catalog_validation_status": STATUS, "preprocessing_version": preprocessing_version,
            "preprocessing": preprocessing, "source_manifest": str(references_path),
            "source_manifest_sha256": sha256_file(references_path), "brand_map_path": str(brand_map_path),
            "brand_map_sha256": sha256_file(brand_map_path),
            "query_manifest": str(Path(query_manifest_path).resolve()) if query_manifest_path else None,
            "query_manifest_sha256": sha256_file(Path(query_manifest_path)) if query_manifest_path else None,
            "query_overlap_checks": "provided SHA-256, source UUID, capture_id, source_group, family_id",
            "unknown_capture_overlap": "No claim beyond supplied source metadata; full original server train manifest may be unavailable.",
            "source_images_modified": False, "training_started": False, "device": str(target_device),
            "batch_size": batch_size, "threads": threads, "copy_images": copy_images,
            "inference_precision": "float32, no autocast, TF32 disabled on CUDA",
            "complete_checkpoint_coverage": not missing, "missing_skus": missing,
            "input_reference_count": len(input_rows), "excluded_reference_count": len(excluded),
            "excluded_by_reason": dict(Counter(row["reason"] for row in excluded)),
            "reference_counts_by_origin": dict(Counter(row["origin"] for row in metadata)),
            "embeddings_file": "embeddings.npy", "metadata_file": "metadata.jsonl",
            "brand_index_file": "brand_index.pt", "brand_filter": True, "full_gallery_search": False,
            "build_seconds": monotonic() - started,
        }
        manifest["artifact_sha256"] = {name: sha256_file(output / name) for name in ("embeddings.npy", "metadata.jsonl", "brand_index.pt")}
        _write_json(output / "gallery_manifest.json", manifest)
        _write_json(output / "build_state.json", {"status": "complete", "training_started": False, "source_images_modified": False})
        return manifest
    except Exception as error:
        _write_json(output / "build_state.json", {"status": "failed", "error_type": type(error).__name__, "message": str(error),
                    "training_started": False, "source_images_modified": False})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--references", required=True, type=Path, help="Explicit JSON list: path,sku,sha256,family_id,origin; optional capture/source fields.")
    parser.add_argument("--brand-map", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--query-manifest", type=Path, help="Forbidden query hashes/source UUIDs/capture groups; no query is added to gallery.")
    parser.add_argument("--excluded-sha256", type=Path, help="JSON list of known invalid/ambiguous image hashes to exclude.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--copy-images", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--allow-incomplete-gallery", action="store_true")
    args = parser.parse_args()
    try:
        manifest = build_gallery_index(checkpoint_path=args.checkpoint, references_path=args.references,
            brand_map_path=args.brand_map, output_dir=args.output_dir, query_manifest_path=args.query_manifest,
            excluded_sha256_path=args.excluded_sha256, batch_size=args.batch_size, device=args.device,
            copy_images=args.copy_images, require_complete=not args.allow_incomplete_gallery, threads=args.threads)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"Gallery build failed: {error}\n")
    print(json.dumps({"output_dir": str(args.output_dir.resolve()), **manifest}, ensure_ascii=False, indent=2))
