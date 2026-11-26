"""Train the encoder and select its checkpoint using SKU retrieval."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import BatchSampler, DataLoader, RandomSampler
from torchvision import transforms

from .dataset import Sample
from .evaluation import evaluate
from .files import write_json
from .lighting import LIGHTING_CONDITIONS
from .mobilenetv3_embedding import MobileNetV3EmbeddingClassifier
from .objectives import LookalikeBatchSampler, TrainingLoss
from .supervision import TrainingSupervision


IMAGE_SIZE = 224
EMBEDDING_DIM = 256
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
LIGHTING_TO_INDEX = {name: index for index, name in enumerate(LIGHTING_CONDITIONS)}


class ResizeWithPad:
    """Use the same aspect-preserving resize as the existing embedding runtime."""

    def __init__(self, image_size: int = IMAGE_SIZE) -> None:
        self.image_size = image_size

    def __call__(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        scale = min(self.image_size / width, self.image_size / height)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        resized = image.resize(size, Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (self.image_size, self.image_size))
        canvas.paste(resized, ((self.image_size - resized.width) // 2, (self.image_size - resized.height) // 2))
        return canvas


class MildColorCast:
    """Apply small RGB channel shifts as a training approximation of a color cast."""

    def __init__(self) -> None:
        gains = [(1.0, 1.0, 1.0), (1.06, 1.0, 0.94), (0.94, 1.0, 1.06),
                 (1.0, 1.04, 1.0), (1.0, 0.96, 1.0)]
        self.tables = [
            [min(255, round(value * gain)) for gain in profile for value in range(256)]
            for profile in gains
        ]

    def __call__(self, image: Image.Image) -> Image.Image:
        index = torch.randint(len(self.tables), ()).item()
        return image if index == 0 else image.point(self.tables[index])


class ImageDataset:
    def __init__(
        self, samples: list[Sample], class_to_idx: dict[str, int], training: bool,
        *, image_size: int = IMAGE_SIZE, led_augmentation: bool = False, return_lighting: bool = False,
    ) -> None:
        self.samples = samples
        self.class_to_idx = class_to_idx
        self.return_lighting = return_lighting
        operations = [ResizeWithPad(image_size)]
        if training:
            if led_augmentation:
                operations.append(MildColorCast())
            operations.extend([
                transforms.ColorJitter(
                    brightness=0.12, contrast=0.12, saturation=0.03 if led_augmentation else 0.08,
                    hue=0.0 if led_augmentation else 0.02,
                ),
                transforms.RandomRotation(degrees=5, fill=(0, 0, 0)),
            ])
        operations.extend([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        self.transform = transforms.Compose(operations)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int] | tuple[torch.Tensor, int, int]:
        sample = self.samples[index]
        with Image.open(sample.path) as image:
            tensor = self.transform(image.convert("RGB"))
        target = self.class_to_idx[sample.sku]
        if self.return_lighting:
            return tensor, target, LIGHTING_TO_INDEX[sample.lighting]
        return tensor, target


def make_loader(
    samples, class_to_idx, args, device, training=False, lookalike_groups=None, return_lighting=False,
    *, image_size: int = IMAGE_SIZE,
) -> DataLoader:
    dataset = ImageDataset(
        samples, class_to_idx, training, image_size=image_size,
        led_augmentation=args.led_augmentation, return_lighting=return_lighting,
    )
    batch_size = min(args.batch_size, len(dataset))
    worker_options = {
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
    }
    # BatchNorm in the projection head requires at least two training examples.
    drop_last = training and len(dataset) % batch_size == 1
    if training and batch_size >= 4 and lookalike_groups:
        regular = BatchSampler(RandomSampler(dataset), batch_size=batch_size, drop_last=drop_last)
        batches = LookalikeBatchSampler(regular, samples, lookalike_groups, args.seed)
        return DataLoader(dataset, batch_sampler=batches, **worker_options)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        drop_last=drop_last,
        **worker_options,
    )


def train_epoch(model, objective, loader, optimizer, scaler, device) -> dict[str, float]:
    model.train()
    objective.train()
    totals = {
        name: torch.zeros((), device=device)
        for name in ("loss", "sku_loss", "keyword_loss", "lookalike_loss")
    }
    samples = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, enabled=scaler.is_enabled()):
            logits, vectors = model(images)
        losses = objective(logits.float(), vectors.float(), targets)
        scaler.scale(losses["loss"]).backward()
        scaler.step(optimizer)
        scaler.update()
        for name, value in losses.items():
            totals[name] += value.detach().float() * len(targets)
        samples += len(targets)
    if not torch.isfinite(totals["loss"]):
        raise RuntimeError("Training loss became non-finite.")
    return {name: value.item() / samples for name, value in totals.items()}


def should_validate(epoch: int, epochs: int, interval: int) -> bool:
    return epoch in (1, epochs) or epoch % interval == 0


def train(
    args, run_dir: Path, splits: dict[str, list[Sample]], report: dict, supervision: TrainingSupervision,
) -> None:
    cuda_available = torch.cuda.is_available()
    if args.device == "cuda" and not cuda_available:
        raise SystemExit("CUDA is unavailable in this Python environment. Check the server's PyTorch GPU installation.")
    device = torch.device(("cuda" if cuda_available else "cpu") if args.device == "auto" else args.device)
    torch.manual_seed(args.seed)

    train_counts = report["train"]["images_per_sku"]
    item_code_to_idx = {sku: index for index, sku in enumerate(train_counts)}
    folder_labels: dict[str, str] = {}
    for sample in splits["train"]:
        folder_labels.setdefault(sample.sku, sample.label)
    class_to_idx = {folder_labels[sku]: index for sku, index in item_code_to_idx.items()}
    groups = supervision.active_groups(train_counts) if args.lookalike_weight else []
    gallery_skus = list(report["gallery"]["images_per_sku"])
    gallery_to_idx = {sku: index for index, sku in enumerate(gallery_skus)}
    covered_valid = [sample for sample in splits["valid"] if sample.sku in gallery_to_idx]
    hard_validation_skus = {
        sku for group in supervision.groups if len(gallery_to_idx.keys() & set(group)) >= 2 for sku in group
    }
    train_loader = make_loader(
        splits["train"], item_code_to_idx, args, device, training=True, lookalike_groups=groups,
        image_size=args.image_size,
    )
    gallery_loader = make_loader(splits["gallery"], gallery_to_idx, args, device, image_size=args.image_size)
    valid_loader = make_loader(
        covered_valid, gallery_to_idx, args, device, return_lighting=True, image_size=args.image_size,
    )

    pretrained = not args.from_scratch
    head_epochs = min(args.head_epochs, args.epochs) if pretrained else 0
    print(f"Device: {device} | Image size: {args.image_size} | Train SKUs: {len(class_to_idx)} | Gallery SKUs: {len(gallery_skus)} | "
          f"Covered validation queries: {len(covered_valid)}/{len(splits['valid'])}", flush=True)
    model = MobileNetV3EmbeddingClassifier(len(class_to_idx), EMBEDDING_DIM, pretrained=pretrained).to(device)
    objective = TrainingLoss(
        item_code_to_idx, EMBEDDING_DIM, supervision, groups, args.keyword_weight, args.lookalike_weight,
    ).to(device)
    if head_epochs:
        model.freeze_backbone()

    parameters = [
        {"params": model.backbone.parameters(), "lr": 0.0001},
        {"params": model.embedding_head.parameters(), "lr": 0.001},
        {"params": model.classifier.parameters(), "lr": 0.001},
    ]
    if objective.keyword_head is not None:
        parameters.append({"params": objective.keyword_head.parameters(), "lr": 0.001})
    optimizer = torch.optim.AdamW(parameters, weight_decay=0.0001)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    config = {
        "model": {"name": "mobilenet_v3_large", "embedding_dim": EMBEDDING_DIM, "dropout": 0.2,
                  "pretrained": pretrained},
        "dataset": {"image_size": args.image_size, "seed": args.seed,
                    "validation_policy": report["validation_policy"]},
        "training": {"epochs": args.epochs, "head_epochs": head_epochs, "batch_size": args.batch_size,
                     "device": str(device), "keyword_weight": args.keyword_weight,
                     "lookalike_weight": args.lookalike_weight, "led_augmentation": args.led_augmentation,
                     "validate_every": args.validate_every, "selection_lighting": args.select_on},
    }

    run_dir.mkdir(parents=True, exist_ok=False)
    mapping = {"class_to_idx": class_to_idx, "item_code_to_idx": item_code_to_idx}
    write_json(run_dir / "class_mapping.json", mapping)
    best_score = float("-inf")
    best_epoch = None
    history = []
    best_path = run_dir / "best_model.pth"
    for epoch in range(1, args.epochs + 1):
        if head_epochs and epoch == head_epochs + 1:
            model.unfreeze_last_blocks()
        losses = train_epoch(model, objective, train_loader, optimizer, scaler, device)
        metrics = None
        validation_log = ""
        if should_validate(epoch, args.epochs, args.validate_every):
            metrics = evaluate(model, gallery_loader, valid_loader, gallery_skus, device)
            metrics["total_valid_queries"] = len(splits["valid"])
            metrics["gallery_query_coverage"] = len(covered_valid) / len(splits["valid"])
            hard_recalls = [
                values["recall_at_1"] for sku, values in metrics["per_sku"].items() if sku in hard_validation_skus
            ]
            metrics["lookalike_skus_evaluated"] = len(hard_recalls)
            metrics["lookalike_macro_recall_at_1"] = sum(hard_recalls) / len(hard_recalls) if hard_recalls else None
            scope = metrics if args.select_on == "all" else metrics["by_lighting"][args.select_on]
            score = scope["macro_recall_at_1"]
            metrics["checkpoint_selection_score"] = score
            if score > best_score:
                best_score = score
                best_epoch = epoch
                temporary_checkpoint = best_path.with_suffix(".tmp")
                checkpoint = {
                    "model_state_dict": model.state_dict(),
                    **mapping,
                    "config": config,
                    "epoch": epoch,
                    "validation": metrics,
                }
                if objective.keyword_head is not None:
                    checkpoint["keyword_head_state_dict"] = objective.keyword_head.state_dict()
                    checkpoint["keyword_vocabulary"] = supervision.vocabulary
                torch.save(checkpoint, temporary_checkpoint)
                temporary_checkpoint.replace(best_path)
            validation_log = f" | Val macro R@1 {metrics['macro_recall_at_1']:.2%}"
            led_score = metrics["by_lighting"]["store_led"]["macro_recall_at_1"]
            if led_score is not None:
                validation_log += f" | LED R@1 {led_score:.2%}"
        history.append({"epoch": epoch, "train_loss": losses["loss"], "training": losses, "validation": metrics})
        write_json(run_dir / "metrics.json", {"data": report, "best_epoch": best_epoch, "epochs": history})
        print(f"Epoch {epoch}/{args.epochs} | Loss {losses['loss']:.4f} | "
              f"Keyword {losses['keyword_loss']:.4f} | Lookalike {losses['lookalike_loss']:.4f}"
              f"{validation_log}", flush=True)

    print(f"Best checkpoint: {best_path} (epoch {best_epoch})", flush=True)
