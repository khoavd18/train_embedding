"""Train the encoder and select its checkpoint using SKU retrieval."""

from __future__ import annotations

from copy import copy
from datetime import timedelta
from itertools import chain, islice
import math
from pathlib import Path
from time import monotonic

import torch
from PIL import Image
from torch.utils.data import BatchSampler, DataLoader, RandomSampler
from torchvision import transforms
from torchvision.transforms import functional as TF

from .checkpoints import (
    extract_scheduler_state,
    legacy_history,
    load_for_finetune,
    load_for_resume,
    restore_keyword_head,
    restore_optimizer_state,
    restore_scheduler_state,
    save_checkpoint,
)
from .console import terminal_bar
from .dataset import Sample
from .evaluation import evaluate
from .files import write_json
from .file_io import read_binary
from .host_memory import format_gib, host_memory_snapshot
from .lighting import LED_AUG_PROFILES, LIGHTING_TO_INDEX, resolve_led_aug_profile
from .loader_options import loader_worker_options
from .lr_schedule import (
    DEFAULT_BACKBONE_LR,
    DEFAULT_HEAD_LR,
    DEFAULT_MIN_LR_RATIO,
    LR_SCHEDULERS,
    cosine_lr_multiplier,
)
from .mobilenetv3_embedding import AvgGeMPool, MobileNetV3EmbeddingClassifier
from .objectives import LightingPairBatchSampler, LookalikeBatchSampler, TrainingLoss
from .supervision import TrainingSupervision


IMAGE_SIZE = 224
EMBEDDING_DIM = 256
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PROGRESS_LOSSES = ("loss", "sku_loss", "keyword_loss", "lookalike_loss")
PROGRESS_COLUMNS = "{:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>9} {:>5}"


def _sample_uniform(low: float, high: float, generator: torch.Generator | None = None) -> float:
    return low + (high - low) * torch.rand((), generator=generator).item()


class ResizeWithPad:
    """Use the same aspect-preserving resize as the existing embedding runtime."""

    def __init__(self, image_size: int = IMAGE_SIZE) -> None:
        self.image_size = image_size

    def resize_with_mask(self, image: Image.Image) -> tuple[Image.Image, torch.Tensor]:
        width, height = image.size
        scale = min(self.image_size / width, self.image_size / height)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        resized = image.resize(size, Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (self.image_size, self.image_size))
        left = (self.image_size - resized.width) // 2
        top = (self.image_size - resized.height) // 2
        canvas.paste(resized, (left, top))
        mask = torch.zeros((1, self.image_size, self.image_size), dtype=torch.float32)
        mask[:, top:top + resized.height, left:left + resized.width] = 1.0
        return canvas, mask

    def __call__(self, image: Image.Image) -> Image.Image:
        return self.resize_with_mask(image)[0]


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


class ShelfLedTransform:
    """Simulate store LED warm/cool casts, regional lighting gradients and bounded specular glare."""

    def __init__(self) -> None:
        self._grid_cache: dict[tuple[int, int, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def _coords(self, height: int, width: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (height, width, device, dtype)
        cached = self._grid_cache.get(key)
        if cached is None:
            yy = torch.linspace(-0.5, 0.5, height, device=device, dtype=dtype).view(height, 1)
            xx = torch.linspace(-0.5, 0.5, width, device=device, dtype=dtype).view(1, width)
            cached = (yy, xx)
            self._grid_cache[key] = cached
        return cached

    def __call__(
        self, image: torch.Tensor, mask: torch.Tensor | None = None, *, generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if mask is None:
            mask = torch.ones((1, image.shape[1], image.shape[2]), dtype=image.dtype, device=image.device)
        mode_pick = torch.rand((), generator=generator).item()
        if mode_pick < 0.45:
            # Warm amber/yellow store LED
            gains = (_sample_uniform(1.05, 1.24, generator), _sample_uniform(0.96, 1.07, generator), _sample_uniform(0.68, 0.88, generator))
            glare_color = (1.0, 0.96, 0.84)
        elif mode_pick < 0.90:
            # Cool blue-white store LED
            gains = (_sample_uniform(0.68, 0.88, generator), _sample_uniform(0.92, 1.06, generator), _sample_uniform(1.05, 1.24, generator))
            glare_color = (0.86, 0.95, 1.0)
        else:
            # Mild green-tinted fluorescent LED
            gains = (_sample_uniform(0.88, 0.98, generator), _sample_uniform(1.04, 1.14, generator), _sample_uniform(0.88, 0.98, generator))
            glare_color = (0.92, 1.0, 0.94)

        gamma = _sample_uniform(0.88, 1.16, generator)
        gain_tensor = torch.tensor(gains, dtype=image.dtype, device=image.device).view(3, 1, 1)
        x = image.clamp(1e-6, 1.0).pow(gamma) * gain_tensor

        # Hue-preserving saturation and bounded contrast jitter keep variant colors and print sharp.
        luma = 0.299 * x[0:1] + 0.587 * x[1:2] + 0.114 * x[2:3]
        saturation = _sample_uniform(0.82, 1.10, generator)
        x = luma + saturation * (x - luma)

        fg_pixels = mask.sum().clamp_min(1.0)
        channel_mean = (x * mask).sum(dim=(1, 2), keepdim=True) / fg_pixels
        contrast = _sample_uniform(0.82, 1.12, generator)
        x = channel_mean + contrast * (x - channel_mean)

        _, height, width = x.shape
        yy, xx = self._coords(height, width, x.device, x.dtype)
        theta = _sample_uniform(0.0, 2.0 * math.pi, generator)
        slope = _sample_uniform(0.10, 0.32, generator)
        gradient = 1.0 + slope * (yy * math.cos(theta) + xx * math.sin(theta))
        x = x * gradient.unsqueeze(0)

        if torch.rand((), generator=generator).item() < 0.85:
            active_coords = torch.nonzero(mask[0] > 0.5, as_tuple=False)
            if len(active_coords):
                y0 = active_coords[:, 0].min().item() / max(1, height) - 0.5
                y1 = active_coords[:, 0].max().item() / max(1, height) - 0.5
                x0 = active_coords[:, 1].min().item() / max(1, width) - 0.5
                x1 = active_coords[:, 1].max().item() / max(1, width) - 0.5
            else:
                y0, y1, x0, x1 = -0.5, 0.5, -0.5, 0.5
            span_y = max(0.2, y1 - y0)
            span_x = max(0.2, x1 - x0)
            cy = _sample_uniform(y0 + 0.15 * span_y, y0 + 0.85 * span_y, generator)
            cx = _sample_uniform(x0 + 0.18 * span_x, x0 + 0.82 * span_x, generator)
            sigma_y = _sample_uniform(0.10, 0.26, generator) * span_y
            sigma_x = _sample_uniform(0.06, 0.18, generator) * span_x
            phi = _sample_uniform(-0.45, 0.45, generator)
            dy = yy - cy
            dx = xx - cx
            ry = dy * math.cos(phi) - dx * math.sin(phi)
            rx = dy * math.sin(phi) + dx * math.cos(phi)
            lobe = torch.exp(-0.5 * ((ry / sigma_y).pow(2) + (rx / sigma_x).pow(2)))
            strength = _sample_uniform(0.12, 0.30, generator)
            tint = torch.tensor(glare_color, dtype=x.dtype, device=x.device).view(3, 1, 1)
            # Screen blend preserves dark label ink underneath the highlight streak.
            x = x + (strength * lobe.unsqueeze(0) * tint) * (1.0 - x.clamp(0.0, 1.0))

        return x.clamp(0.0, 1.0) * mask


class ImageDataset:
    def __init__(
        self, samples: list[Sample], class_to_idx: dict[str, int], training: bool,
        *, image_size: int = IMAGE_SIZE, led_augmentation: bool = False, led_aug_profile: str | None = None,
        dual_view: bool = False, return_lighting: bool = False,
        file_cache_policy: str = "normal",
    ) -> None:
        self.samples = samples
        self.class_to_idx = class_to_idx
        self.training = training
        self.led_aug_profile = resolve_led_aug_profile(led_augmentation, led_aug_profile)
        self.dual_view = training and dual_view
        self.return_lighting = return_lighting
        self.file_cache_policy = file_cache_policy
        self.resize_with_pad = ResizeWithPad(image_size)
        self.normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        self.mild_cast = MildColorCast()
        self.mild_jitter = transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.03, hue=0.0)
        self.shelf_led = ShelfLedTransform()

        is_mild = self.led_aug_profile == "mild"
        operations: list[object] = [self.resize_with_pad]
        if training:
            if is_mild:
                operations.append(self.mild_cast)
            operations.extend([
                transforms.ColorJitter(
                    brightness=0.12, contrast=0.12, saturation=0.03 if is_mild else 0.08,
                    hue=0.0 if is_mild else 0.02,
                ),
                transforms.RandomRotation(degrees=5, fill=(0, 0, 0)),
            ])
        operations.extend([transforms.ToTensor(), self.normalize])
        self.transform = transforms.Compose(operations)

    def __len__(self) -> int:
        return len(self.samples)

    def _dual_tensors(self, rgb_image: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        canvas, mask = self.resize_with_pad.resize_with_mask(rgb_image)
        angle = _sample_uniform(-5.0, 5.0)
        geo_image = TF.rotate(canvas, angle, interpolation=TF.InterpolationMode.BILINEAR, fill=(0, 0, 0))
        geo_mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST, fill=0)
        clean_raw = TF.to_tensor(geo_image)
        clean_tensor = self.normalize(clean_raw)
        if self.led_aug_profile == "shelf_led":
            led_raw = self.shelf_led(clean_raw, geo_mask)
        elif self.led_aug_profile == "mild":
            led_pil = self.mild_jitter(self.mild_cast(geo_image))
            led_raw = TF.to_tensor(led_pil) * geo_mask
        else:
            led_raw = clean_raw
        led_tensor = self.normalize(led_raw)
        return clean_tensor, led_tensor

    def __getitem__(self, index: int):
        sample = self.samples[index]
        with read_binary(sample.path, cache_policy=self.file_cache_policy) as handle, Image.open(handle) as image, image.convert("RGB") as rgb:
            if self.dual_view:
                data: object = self._dual_tensors(rgb)
            elif self.training and self.led_aug_profile == "shelf_led":
                canvas, mask = self.resize_with_pad.resize_with_mask(rgb)
                angle = _sample_uniform(-5.0, 5.0)
                geo_image = TF.rotate(canvas, angle, interpolation=TF.InterpolationMode.BILINEAR, fill=(0, 0, 0))
                geo_mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST, fill=0)
                data = self.normalize(self.shelf_led(TF.to_tensor(geo_image), geo_mask))
            else:
                data = self.transform(rgb)
        target = self.class_to_idx[sample.sku]
        if self.return_lighting:
            return data, target, LIGHTING_TO_INDEX[sample.lighting]
        return data, target


def make_loader(
    samples, class_to_idx, args, device, training=False, lookalike_groups=None, return_lighting=False,
    *, image_size: int = IMAGE_SIZE, cross_light_pairs: bool = False, completed_epochs: int = 0,
    dual_view: bool | None = None,
) -> DataLoader:
    use_cross_light_batches = training and cross_light_pairs
    profile = resolve_led_aug_profile(getattr(args, "led_augmentation", False), getattr(args, "led_aug_profile", None))
    consistency_weight = float(getattr(args, "synthetic_led_consistency_weight", 0.0))
    use_dual_view = training and (
        (profile == "shelf_led" or consistency_weight > 0) if dual_view is None else dual_view
    )
    dataset = ImageDataset(
        samples, class_to_idx, training, image_size=image_size,
        led_augmentation=profile != "none", led_aug_profile=profile, dual_view=use_dual_view,
        return_lighting=return_lighting or use_cross_light_batches,
        file_cache_policy=getattr(args, "file_cache_policy", "normal"),
    )
    batch_size = min(args.batch_size, len(dataset))
    worker_options = loader_worker_options(args, device, training=training)
    # BatchNorm in the projection head requires at least two training examples.
    drop_last = training and len(dataset) % batch_size == 1
    use_lookalike_batches = training and batch_size >= 4 and bool(lookalike_groups)
    if use_lookalike_batches or use_cross_light_batches:
        batches = BatchSampler(RandomSampler(dataset), batch_size=batch_size, drop_last=drop_last)
        if use_lookalike_batches:
            batches = LookalikeBatchSampler(batches, samples, lookalike_groups, args.seed)
            batches.epoch = completed_epochs
        if use_cross_light_batches:
            batches = LightingPairBatchSampler(batches, samples, batch_size, args.seed)
            batches.epoch = completed_epochs
        return DataLoader(dataset, batch_sampler=batches, **worker_options)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        drop_last=drop_last,
        **worker_options,
    )


def train_epoch(
    model, objective, loader, optimizer, scaler, device,
    *, progress_every: int = 0, epoch_number: str = "", image_size: int = IMAGE_SIZE,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.train()
    objective.train()
    pool = getattr(model, "avgpool", None)
    gem_mix = pool.mix if isinstance(pool, AvgGeMPool) else None
    totals = {
        name: torch.zeros((), device=device)
        for name in (*PROGRESS_LOSSES, "cross_light_loss", "synthetic_led_loss")
    }
    samples = 0
    if max_batches is not None and max_batches < 1:
        raise ValueError("max_batches must be positive.")
    batches = min(len(loader), max_batches) if max_batches is not None else len(loader)
    batch_iterator = islice(loader, max_batches) if max_batches is not None else loader
    progress_label = f"Epoch {epoch_number} | Train" if epoch_number else "Train"
    header = PROGRESS_COLUMNS.format("Epoch", "GPU_mem", "RAM_proc", "RAM_avl", "Loss", "SKU_loss", "Keyword", "Lookalike", "Size")
    initial_row = PROGRESS_COLUMNS.format(epoch_number or "-", "-", "-", "-", "-", "-", "-", "-", image_size)
    with terminal_bar(batches, initial_row, enabled=bool(progress_every), header=header) as bar:
        if progress_every and bar is None:
            print(f"{progress_label} | 0/{batches:,} batches", flush=True)
        started = monotonic()
        for step, (batch_images, targets, *lighting) in enumerate(batch_iterator, 1):
            dual_view = isinstance(batch_images, (tuple, list))
            if dual_view:
                clean_images, led_images = batch_images
                pair_count = len(targets)
                images = torch.cat((clean_images, led_images), dim=0).to(device, non_blocking=True)
                paired_targets = torch.cat((targets, targets), dim=0).to(device, non_blocking=True)
                if lighting:
                    raw_conditions = lighting[0].to(device, non_blocking=True)
                    synthetic_conditions = torch.full_like(raw_conditions, LIGHTING_TO_INDEX["unknown"])
                    conditions = torch.cat((raw_conditions, synthetic_conditions), dim=0)
                else:
                    conditions = None
            else:
                pair_count = 0
                images = batch_images.to(device, non_blocking=True)
                paired_targets = targets.to(device, non_blocking=True)
                conditions = lighting[0].to(device, non_blocking=True) if lighting else None
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=scaler.is_enabled()):
                logits, vectors = model(images)
            losses = objective(
                logits.float(), vectors.float(), paired_targets, conditions,
                synthetic_pair_count=pair_count,
            )
            scaler.scale(losses["loss"]).backward()
            scaler.step(optimizer)
            scaler.update()
            if gem_mix is not None:
                with torch.no_grad():
                    gem_mix.clamp_(0.0, 1.0)
            for name, value in losses.items():
                totals[name] += value.detach().float() * len(targets)
            samples += len(targets)

            if progress_every and (step % progress_every == 0 or step == batches or (bar is not None and step == 1)):
                if bar is not None:
                    memory = f"{torch.cuda.memory_reserved(device) / 2**30:.2f}G" if device.type == "cuda" else "-"
                    host_memory = host_memory_snapshot()
                    averages = torch.stack([totals[name] for name in PROGRESS_LOSSES]).div(samples).tolist()
                    columns = [f"{value:.4f}" for value in averages]
                    bar.set_description_str(
                        PROGRESS_COLUMNS.format(epoch_number or "-", memory,
                                                format_gib(host_memory["process_rss_bytes"]),
                                                format_gib(host_memory["system_available_bytes"]),
                                                *columns, image_size),
                        refresh=False,
                    )
                else:
                    average_loss = totals["loss"].item() / samples
                    seconds_left = (monotonic() - started) * (batches - step) / step
                    eta = timedelta(seconds=round(seconds_left))
                    print(
                        f"{progress_label} | {step:,}/{batches:,} batches ({step / batches:.1%}) "
                        f"| Loss {average_loss:.4f} | ETA {eta}",
                        flush=True,
                    )
            if bar is not None:
                bar.update()
    if not torch.isfinite(totals["loss"]):
        raise RuntimeError("Training loss became non-finite.")
    averages = {name: value.item() / samples for name, value in totals.items()}
    if gem_mix is not None:
        averages["gem_mix"] = gem_mix.item()
    return averages


def should_validate(epoch: int, epochs: int, interval: int) -> bool:
    return epoch in (1, epochs) or epoch % interval == 0


def format_recall(score: float | None) -> str:
    return "N/A" if score is None else f"{score:.2%}"


def print_validation_summary(metrics: dict, best_epoch: int, best_score: float, select_on: str) -> None:
    led = metrics["by_lighting"]["store_led"]
    led_queries = led["queries"]
    led_counts = "0 crops"
    if led_queries:
        led_correct = round(led["micro_recall_at_1"] * led_queries)
        led_counts = f"{led_correct:,}/{led_queries:,} crops correct at Top-1"
    best_scope = "LED" if select_on == "store_led" else "full gallery"
    print(
        f"  Valid     | {metrics['queries']:,}/{metrics['total_valid_queries']:,} crops"
        f" | {len(metrics['per_sku']):,} SKUs | Macro R@1 {format_recall(metrics['macro_recall_at_1'])}"
        f" | Macro R@3 {format_recall(metrics.get('macro_recall_at_3'))}"
        f" | Macro R@5 {format_recall(metrics['macro_recall_at_5'])}\n"
        f"  Lookalike | {metrics['lookalike_queries_evaluated']:,} crops"
        f" | {metrics['lookalike_skus_evaluated']:,} SKUs"
        f" | Macro R@1 {format_recall(metrics['lookalike_macro_recall_at_1'])}"
        f" | Macro R@3 {format_recall(metrics.get('lookalike_macro_recall_at_3'))}\n"
        f"  LED       | {led_counts} | Macro R@1 {format_recall(led['macro_recall_at_1'])}\n"
        f"  Best      | Epoch {best_epoch} | Macro R@1 {best_score:.2%} ({best_scope})",
        flush=True,
    )


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    lr_scheduler: str,
    epochs: int,
    head_epochs: int,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Build per-epoch multiplicative scheduler for unfrozen fine-tuning/training."""
    if lr_scheduler == "none":
        return None
    if lr_scheduler != "cosine":
        raise ValueError(f"Unsupported lr_scheduler: {lr_scheduler}")
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step_idx: cosine_lr_multiplier(
            step_idx, epochs=epochs, head_epochs=head_epochs, min_lr_ratio=min_lr_ratio,
        ),
    )


def _sync_scheduler_lr(
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    optimizer: torch.optim.Optimizer,
    *,
    step_idx: int,
    epochs: int,
    head_epochs: int,
    min_lr_ratio: float,
) -> None:
    factor = cosine_lr_multiplier(
        step_idx, epochs=epochs, head_epochs=head_epochs, min_lr_ratio=min_lr_ratio,
    )
    target_lrs = [float(base_lr) * factor for base_lr in scheduler.base_lrs]
    scheduler.last_epoch = int(step_idx)
    scheduler._last_lr = target_lrs
    for group, lr in zip(optimizer.param_groups, target_lrs):
        group["lr"] = lr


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
    mapping = {"class_to_idx": class_to_idx, "item_code_to_idx": item_code_to_idx}
    finetune_path = getattr(args, "finetune", None)
    is_finetune = finetune_path is not None
    initialization_path = finetune_path or args.resume
    resume = None
    if initialization_path is not None:
        try:
            if is_finetune:
                resume = load_for_finetune(initialization_path, mapping, image_size=args.image_size)
            else:
                resume = load_for_resume(
                    initialization_path, mapping, epochs=args.epochs, image_size=args.image_size,
                    validation_policy=report["validation_policy"],
                )
        except (OSError, ValueError) as error:
            raise SystemExit(f"Cannot initialize training: {error}") from error
    completed_epochs = resume["epoch"] if resume is not None and not is_finetune else 0
    saved_state = resume.get("training_state") if resume is not None and not is_finetune else None
    saved_model_config = resume["config"]["model"] if resume is not None else {}
    saved_training_config = resume["config"].get("training", {}) if resume is not None else {}
    saved_mid_features = saved_model_config.get("mid_features", False)
    mid_features = getattr(args, "mid_features", False) or saved_mid_features
    adding_mid_features = resume is not None and mid_features and not saved_mid_features
    saved_gem_pooling = saved_model_config.get("gem_pooling", False)
    gem_pooling = getattr(args, "gem_pooling", False) or saved_gem_pooling
    adding_gem_pooling = resume is not None and gem_pooling and not saved_gem_pooling
    provided_cli_options = getattr(args, "_provided_cli_options", None)
    backbone_lr = float(getattr(args, "backbone_lr", DEFAULT_BACKBONE_LR))
    head_lr = float(getattr(args, "head_lr", DEFAULT_HEAD_LR))
    lr_scheduler_name = str(getattr(args, "lr_scheduler", "none") or "none")
    min_lr_ratio = float(getattr(args, "min_lr_ratio", DEFAULT_MIN_LR_RATIO))
    if resume is not None and not is_finetune and isinstance(provided_cli_options, (set, frozenset)):
        if "--backbone-lr" not in provided_cli_options:
            backbone_lr = float(saved_training_config.get("backbone_lr", backbone_lr))
        if "--head-lr" not in provided_cli_options:
            head_lr = float(saved_training_config.get("head_lr", head_lr))
        if "--lr-scheduler" not in provided_cli_options:
            lr_scheduler_name = str(saved_training_config.get("lr_scheduler", lr_scheduler_name) or "none")
        if "--min-lr-ratio" not in provided_cli_options:
            min_lr_ratio = float(saved_training_config.get("min_lr_ratio", min_lr_ratio))
    if lr_scheduler_name not in LR_SCHEDULERS:
        raise ValueError(f"Unsupported lr_scheduler: {lr_scheduler_name}")
    cosine_scale = getattr(args, "cosine_scale", None)
    if cosine_scale is None:
        cosine_scale = resume["config"]["training"].get("cosine_scale", 0.0) if resume is not None else 0.0
    report.setdefault("supervision", {})["cosine_scale"] = cosine_scale

    groups = supervision.active_groups(train_counts) if args.lookalike_weight else []
    gallery_skus = list(report["gallery"]["images_per_sku"])
    gallery_to_idx = {sku: index for index, sku in enumerate(gallery_skus)}
    covered_valid = [sample for sample in splits["valid"] if sample.sku in gallery_to_idx]
    hard_validation_skus = {
        sku for group in supervision.groups if len(gallery_to_idx.keys() & set(group)) >= 2 for sku in group
    }
    led_aug_profile = resolve_led_aug_profile(
        getattr(args, "led_augmentation", False), getattr(args, "led_aug_profile", None),
    )
    consistency_weight = float(getattr(args, "synthetic_led_consistency_weight", 0.0))
    use_dual_led_views = led_aug_profile == "shelf_led" or consistency_weight > 0
    train_loader = make_loader(
        splits["train"], item_code_to_idx, args, device, training=True, lookalike_groups=groups,
        image_size=args.image_size, cross_light_pairs=args.cross_light_weight > 0, completed_epochs=completed_epochs,
        dual_view=use_dual_led_views,
    )
    gallery_loader = make_loader(splits["gallery"], gallery_to_idx, args, device, image_size=args.image_size)
    valid_loader = make_loader(
        covered_valid, gallery_to_idx, args, device, return_lighting=True, image_size=args.image_size,
    )

    pretrained = not args.from_scratch
    head_epochs = min(args.head_epochs, args.epochs) if pretrained else 0
    model_config = {"name": "mobilenet_v3_large", "embedding_dim": EMBEDDING_DIM, "dropout": 0.2,
                    "pretrained": pretrained, "mid_features": mid_features, "gem_pooling": gem_pooling}
    if resume is not None:
        model_config = {**saved_model_config, "mid_features": mid_features, "gem_pooling": gem_pooling}
        if not is_finetune and (
            not isinstance(provided_cli_options, (set, frozenset)) or "--head-epochs" not in provided_cli_options
        ):
            head_epochs = min(int(saved_training_config.get("head_epochs", 0) or 0), args.epochs)
    print(f"Device: {device} | Image size: {args.image_size} | Train SKUs: {len(class_to_idx)} | Gallery SKUs: {len(gallery_skus)} | "
          f"Covered validation queries: {len(covered_valid)}/{len(splits['valid'])}", flush=True)
    print(f"LED | Profile {led_aug_profile} | Dual-view {use_dual_led_views} | "
          f"Synthetic consistency weight {consistency_weight} | Cross-light weight {args.cross_light_weight}", flush=True)
    loader_config = {"train": loader_worker_options(args, device, training=True),
                     "eval": loader_worker_options(args, device, training=False)}
    print(f"Loader | Train workers {loader_config['train']['num_workers']}"
          f" | Eval workers {loader_config['eval']['num_workers']}"
          f" | Pin memory {loader_config['train']['pin_memory']}"
          f" | Persistent train workers {loader_config['train']['persistent_workers']}"
          f" | Prefetch {loader_config['train'].get('prefetch_factor', 'off')}", flush=True)
    print(f"File I/O | Cache policy {getattr(args, 'file_cache_policy', 'normal')}"
          " | RAM_proc = main process RSS; RAM_avl = Linux available memory", flush=True)
    if getattr(args, "max_train_batches", None) is not None:
        print(f"Smoke | At most {args.max_train_batches} training batches per epoch; not a full training epoch.", flush=True)
    sku_head = f"cosine (scale {cosine_scale:g})" if cosine_scale else "linear"
    print(f"SKU classifier | {sku_head}", flush=True)
    embedding_dim = model_config["embedding_dim"]
    model = MobileNetV3EmbeddingClassifier(
        len(class_to_idx), embedding_dim, dropout=model_config.get("dropout", 0.2),
        pretrained=pretrained and resume is None, cosine_scale=cosine_scale, mid_features=mid_features,
        gem_pooling=gem_pooling,
    ).to(device)
    feature_source = "AvgPool + GeM (p=3) on final block" if gem_pooling else "Average pooled final block"
    if mid_features:
        feature_source += " + average pooled block 12"
    print(f"Embedding | {feature_source} | {model.feature_dim} -> {embedding_dim}", flush=True)
    objective = TrainingLoss(
        item_code_to_idx, embedding_dim, supervision, groups, args.keyword_weight, args.lookalike_weight,
        cross_light_weight=args.cross_light_weight,
        synthetic_led_consistency_weight=consistency_weight,
    ).to(device)
    keyword_transfer = None
    if resume is not None:
        model_weights = resume["model_state_dict"]
        if adding_gem_pooling:
            model_weights = copy(model_weights)
            model_weights["avgpool.mix"] = torch.zeros(())
        if adding_mid_features:
            model.load_single_scale_weights(model_weights)
        else:
            model.load_state_dict(model_weights)
        try:
            keyword_transfer = restore_keyword_head(
                objective.keyword_head, resume, supervision.vocabulary, allow_expansion=is_finetune,
            )
        except (ValueError, RuntimeError) as error:
            raise SystemExit(f"Cannot initialize keyword head: {error}") from error
        print(
            f"Keywords | {keyword_transfer['mode']} | {keyword_transfer['old_size']} -> {keyword_transfer['new_size']}"
            f" | Copied rows {keyword_transfer['copied_rows']}", flush=True,
        )
    if head_epochs and completed_epochs < head_epochs:
        model.freeze_backbone()
    elif head_epochs:
        model.unfreeze_last_blocks()

    parameters = [
        {"params": model.backbone.parameters(), "lr": backbone_lr, "initial_lr": backbone_lr},
        {"params": chain(model.embedding_head.parameters(), model.avgpool.parameters()), "lr": head_lr, "initial_lr": head_lr},
        {"params": model.classifier.parameters(), "lr": head_lr, "initial_lr": head_lr},
    ]
    if objective.keyword_head is not None:
        parameters.append({"params": objective.keyword_head.parameters(), "lr": head_lr, "initial_lr": head_lr})
    optimizer = torch.optim.AdamW(parameters, weight_decay=0.0001)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    restore_optimizer = False
    optimizer_status = "initialized from scratch"
    scheduler_status = "disabled"
    if resume is not None and not is_finetune:
        restore_optimizer, optimizer_status = restore_optimizer_state(
            optimizer,
            resume,
            completed_epochs=completed_epochs,
            saved_head_epochs=int(saved_training_config.get("head_epochs", 0) or 0),
            target_head_epochs=head_epochs,
            architecture_expanded=adding_mid_features or adding_gem_pooling,
        )
        if restore_optimizer:
            saved_sched = extract_scheduler_state(resume)
            saved_base_lrs = saved_sched.get("base_lrs") if isinstance(saved_sched, dict) else None
            for idx, group in enumerate(optimizer.param_groups):
                if isinstance(saved_base_lrs, list) and len(saved_base_lrs) == len(optimizer.param_groups):
                    group["initial_lr"] = float(saved_base_lrs[idx])
                else:
                    group["initial_lr"] = float(group["lr"])
        if restore_optimizer and saved_state is not None:
            if scaler.is_enabled() and saved_state.get("scaler"):
                scaler.load_state_dict(saved_state["scaler"])
            torch.set_rng_state(saved_state["cpu_rng"])
            if device.type == "cuda" and saved_state.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(saved_state["cuda_rng"], device)

    scheduler = build_lr_scheduler(
        optimizer,
        lr_scheduler=lr_scheduler_name,
        epochs=args.epochs,
        head_epochs=head_epochs,
        min_lr_ratio=min_lr_ratio,
    )
    if scheduler is not None:
        scheduler_status = "initialized"
        if resume is not None and not is_finetune:
            if restore_optimizer:
                sched_restored, scheduler_status = restore_scheduler_state(scheduler, resume, optimizer)
                step_target = scheduler.last_epoch if sched_restored else completed_epochs
            else:
                scheduler_status = f"fast-forwarded to epoch {completed_epochs + 1} ({optimizer_status})"
                step_target = completed_epochs
            _sync_scheduler_lr(
                scheduler, optimizer,
                step_idx=step_target,
                epochs=args.epochs, head_epochs=head_epochs, min_lr_ratio=min_lr_ratio,
            )

    if resume is not None:
        label = "Fine-tune" if is_finetune else "Resume"
        sched_summary = f" | Scheduler {lr_scheduler_name} ({scheduler_status})" if scheduler is not None or lr_scheduler_name != "none" else ""
        print(
            f"{label} | {initialization_path.name} | Checkpoint epoch {resume['epoch']}"
            f" | Continue at {completed_epochs + 1}/{args.epochs}"
            f" | Optimizer {optimizer_status}{sched_summary}",
            flush=True,
        )
    print(f"LR | backbone {optimizer.param_groups[0]['lr']:.2e} | head {optimizer.param_groups[1]['lr']:.2e}"
          f" | scheduler {lr_scheduler_name} | min_lr_ratio {min_lr_ratio:g}", flush=True)

    config = {
        "model": model_config,
        "initialization": {
            "mode": "finetune" if is_finetune else ("resume" if resume is not None else "fresh"),
            "checkpoint": str(initialization_path) if initialization_path is not None else None,
            "source_epoch": resume["epoch"] if resume is not None else None,
            "keyword_transfer": keyword_transfer,
        },
        "dataset": {"image_size": args.image_size, "seed": args.seed,
                    "validation_policy": report["validation_policy"]},
        "training": {"epochs": args.epochs, "head_epochs": head_epochs, "batch_size": args.batch_size,
                     "device": str(device), "keyword_weight": args.keyword_weight,
                     "cosine_scale": cosine_scale,
                     "lookalike_weight": args.lookalike_weight, "led_augmentation": led_aug_profile != "none",
                     "led_aug_profile": led_aug_profile, "synthetic_led_dual_view": use_dual_led_views,
                     "synthetic_led_consistency_weight": consistency_weight,
                     "cross_light_weight": args.cross_light_weight,
                     "backbone_lr": backbone_lr, "head_lr": head_lr,
                     "lr_scheduler": lr_scheduler_name, "min_lr_ratio": min_lr_ratio,
                     "loader": loader_config,
                     "file_cache_policy": getattr(args, "file_cache_policy", "normal"),
                     "max_train_batches": getattr(args, "max_train_batches", None),
                     "validate_every": args.validate_every, "selection_lighting": args.select_on},
    }

    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / "class_mapping.json", mapping)
    best_score = float("-inf")
    best_epoch = None
    history = []
    best_path = run_dir / "best_model.pth"
    last_path = run_dir / "last_checkpoint.pth"
    best_checkpoint = None if is_finetune else (saved_state["best_checkpoint"] if saved_state is not None else resume)
    if resume is not None and not is_finetune:
        history = list(saved_state["history"]) if saved_state is not None else legacy_history(args.resume, resume)
    if best_checkpoint is not None:
        saved_validation = best_checkpoint.get("validation") or {}
        saved_scope = (
            saved_validation if args.select_on == "all"
            else saved_validation.get("by_lighting", {}).get(args.select_on, {})
        )
        recorded_score = saved_scope.get("macro_recall_at_1")
        if recorded_score is None:
            best_checkpoint = None
        else:
            best_score = recorded_score
            best_epoch = best_checkpoint["epoch"]
            save_checkpoint(best_path, best_checkpoint)

    for epoch in range(completed_epochs + 1, args.epochs + 1):
        epoch_started = monotonic()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        epoch_number = f"{epoch}/{args.epochs}"
        if head_epochs and epoch == head_epochs + 1:
            model.unfreeze_last_blocks()
        epoch_backbone_lr = float(optimizer.param_groups[0]["lr"])
        epoch_head_lr = float(optimizer.param_groups[1]["lr"])
        losses = train_epoch(
            model, objective, train_loader, optimizer, scaler, device,
            progress_every=args.log_every, epoch_number=epoch_number, image_size=args.image_size,
            max_batches=getattr(args, "max_train_batches", None),
        )
        losses["backbone_lr"] = epoch_backbone_lr
        losses["head_lr"] = epoch_head_lr
        losses["train_seconds"] = monotonic() - epoch_started
        losses["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        losses["host_memory"] = host_memory_snapshot()
        if scheduler is not None:
            scheduler.step()
        metrics = None
        if should_validate(epoch, args.epochs, args.validate_every):
            if args.log_every:
                print(f"Epoch {epoch_number} | Validation started", flush=True)
            metrics = evaluate(
                model, gallery_loader, valid_loader, gallery_skus, device,
                progress_every=args.log_every,
            )
            metrics["total_valid_queries"] = len(splits["valid"])
            metrics["gallery_query_coverage"] = len(covered_valid) / len(splits["valid"])
            hard_results = [values for sku, values in metrics["per_sku"].items() if sku in hard_validation_skus]
            metrics["lookalike_skus_evaluated"] = len(hard_results)
            metrics["lookalike_queries_evaluated"] = sum(result["queries"] for result in hard_results)
            metrics["lookalike_macro_recall_at_1"] = (
                sum(result["recall_at_1"] for result in hard_results) / len(hard_results) if hard_results else None
            )
            metrics["lookalike_macro_recall_at_3"] = (
                sum(result["recall_at_3"] for result in hard_results) / len(hard_results) if hard_results else None
            )
            scope = metrics if args.select_on == "all" else metrics["by_lighting"][args.select_on]
            metrics["checkpoint_selection_score"] = scope["macro_recall_at_1"]
        checkpoint = {
            "model_state_dict": model.state_dict(),
            **mapping,
            "config": config,
            "epoch": epoch,
            "validation": metrics if metrics is not None else {},
            "optimizer_state_dict": optimizer.state_dict(),
        }
        if scheduler is not None:
            checkpoint["scheduler_state_dict"] = scheduler.state_dict()
        if objective.keyword_head is not None:
            checkpoint["keyword_head_state_dict"] = objective.keyword_head.state_dict()
            checkpoint["keyword_vocabulary"] = supervision.vocabulary
        if metrics is not None and metrics["checkpoint_selection_score"] > best_score:
            best_score = metrics["checkpoint_selection_score"]
            best_epoch = epoch
            save_checkpoint(best_path, checkpoint)
            # Keep the best weights independent of model updates in later epochs.
            best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)

        history.append({"epoch": epoch, "train_loss": losses["loss"], "training": losses, "validation": metrics})
        save_checkpoint(last_path, {
            **checkpoint,
            "training_state": {
                "optimizer": checkpoint["optimizer_state_dict"],
                "scheduler": checkpoint.get("scheduler_state_dict"),
                "scaler": scaler.state_dict(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                "history": history,
                "best_checkpoint": best_checkpoint,
            },
        })
        write_json(run_dir / "metrics.json", {"config": config, "data": report, "best_epoch": best_epoch, "epochs": history})
        cross_light_log = f" | Cross-light {losses['cross_light_loss']:.4f}" if args.cross_light_weight else ""
        synth_led_log = (
            f" | Synth-LED {losses['synthetic_led_loss']:.4f}"
            if use_dual_led_views or consistency_weight
            else ""
        )
        gem_log = f" | GeM mix {losses['gem_mix']:.6f}" if gem_pooling else ""
        print(f"Epoch {epoch}/{args.epochs} | Loss {losses['loss']:.4f} | "
              f"SKU {losses['sku_loss']:.4f} | Keyword {losses['keyword_loss']:.4f} | "
              f"Lookalike {losses['lookalike_loss']:.4f}{cross_light_log}{synth_led_log}{gem_log} | "
              f"backbone_lr {epoch_backbone_lr:.2e} | head_lr {epoch_head_lr:.2e}", flush=True)
        if metrics is not None:
            print_validation_summary(metrics, best_epoch, best_score, args.select_on)

    print(f"Best checkpoint: {best_path} (epoch {best_epoch})", flush=True)
