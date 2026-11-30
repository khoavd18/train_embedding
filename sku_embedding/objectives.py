"""Train-time supervision for lookalike SKUs, attributes and lighting."""

from __future__ import annotations

import random
from collections import defaultdict
from itertools import combinations
from math import ceil

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import BatchSampler

from .dataset import Sample
from .lighting import LIGHTING_TO_INDEX
from .supervision import TrainingSupervision


class LookalikeBatchSampler:
    """Add a four-image batch from one lookalike group per four regular batches."""

    def __init__(self, base: BatchSampler, samples: list[Sample], groups: list[tuple[str, ...]], seed: int) -> None:
        self.base = base
        # Standalone callers may supply absent SKUs or one-image classes.
        # Only groups supporting two distinct SKUs with two images each are usable.
        self.groups = []
        self.seed = seed
        self.epoch = 0
        self.rows_by_sku: dict[str, list[int]] = defaultdict(list)
        self.rows_by_light: dict[tuple[str, str], list[int]] = defaultdict(list)
        for row, sample in enumerate(samples):
            self.rows_by_sku[sample.sku].append(row)
            if sample.lighting in ("neutral", "store_led"):
                self.rows_by_light[sample.sku, sample.lighting].append(row)
        for group in groups:
            usable = tuple(dict.fromkeys(sku for sku in group if len(self.rows_by_sku.get(sku, ())) >= 2))
            if len(usable) >= 2:
                self.groups.append(usable)

    def sample_sku(self, sku: str, rng: random.Random) -> list[int]:
        neutral = self.rows_by_light.get((sku, "neutral"))
        led = self.rows_by_light.get((sku, "store_led"))
        if neutral and led:
            return [rng.choice(neutral), rng.choice(led)]
        return rng.sample(self.rows_by_sku[sku], 2)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        groups = self.groups.copy()
        rng.shuffle(groups)
        for index, batch in enumerate(self.base):
            yield batch
            if groups and index % 4 == 0:
                pair = rng.sample(groups[(index // 4) % len(groups)], 2)
                yield [row for sku in pair for row in self.sample_sku(sku, rng)]

    def __len__(self) -> int:
        regular = len(self.base)
        return regular + (regular + 3) // 4 if self.groups else regular


class LightingPairBatchSampler:
    """Interleave neutral/LED pairs, using each row once at most in the extra batches."""

    def __init__(
        self, base: BatchSampler | LookalikeBatchSampler, samples: list[Sample], batch_size: int, seed: int,
    ) -> None:
        self.base = base
        self.pairs_per_batch = batch_size // 2
        self.seed = seed
        self.epoch = 0
        by_sku = defaultdict(lambda: {"neutral": [], "store_led": []})
        for index, sample in enumerate(samples):
            if sample.lighting in ("neutral", "store_led"):
                by_sku[sample.sku][sample.lighting].append(index)
        self.pools = [
            (rows["neutral"], rows["store_led"]) for rows in by_sku.values()
            if rows["neutral"] and rows["store_led"]
        ]
        self.pair_count = sum(min(len(neutral), len(led)) for neutral, led in self.pools)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        pairs = []
        for neutral, led in self.pools:
            count = min(len(neutral), len(led))
            pairs.extend(zip(rng.sample(neutral, count), rng.sample(led, count)))
        rng.shuffle(pairs)
        extra = [
            [row for pair in pairs[start:start + self.pairs_per_batch] for row in pair]
            for start in range(0, len(pairs), self.pairs_per_batch)
        ]
        regular_count = len(self.base)
        emitted = 0
        for step, batch in enumerate(self.base, 1):
            yield batch
            end = step * len(extra) // regular_count
            yield from extra[emitted:end]
            emitted = end

    def __len__(self) -> int:
        return len(self.base) + ceil(self.pair_count / self.pairs_per_batch)


class TrainingLoss(nn.Module):
    def __init__(
        self, class_to_idx: dict[str, int], embedding_dim: int, supervision: TrainingSupervision,
        groups: list[tuple[str, ...]], keyword_weight: float, lookalike_weight: float,
        *, cross_light_weight: float = 0.0, synthetic_led_consistency_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.keyword_weight = keyword_weight
        self.lookalike_weight = lookalike_weight
        self.cross_light_weight = cross_light_weight
        self.synthetic_led_consistency_weight = synthetic_led_consistency_weight
        self.use_lookalikes = bool(groups)
        class_count = len(class_to_idx)
        related = torch.zeros((class_count, class_count), dtype=torch.bool)
        for group in groups:
            for first, second in combinations(group, 2):
                i, j = class_to_idx[first], class_to_idx[second]
                related[i, j] = related[j, i] = True
        self.register_buffer("related", related)

        vocabulary = supervision.vocabulary
        word_to_idx = {word: index for index, word in enumerate(vocabulary)}
        targets = torch.zeros((class_count, len(vocabulary)))
        labeled = torch.zeros(class_count, dtype=torch.bool)
        for sku, index in class_to_idx.items():
            if sku in supervision.keywords:
                labeled[index] = True
                for word in supervision.keywords[sku]:
                    targets[index, word_to_idx[word]] = 1.0
        self.keyword_head = None
        if keyword_weight > 0 and vocabulary and labeled.any():
            self.keyword_head = nn.Linear(embedding_dim, len(vocabulary))
        positives = targets.sum(dim=0)
        positive_weights = ((labeled.sum() - positives) / positives.clamp_min(1)).clamp(1, 20)
        self.register_buffer("keyword_targets", targets)
        self.register_buffer("keyword_labeled", labeled)
        self.register_buffer("keyword_positive_weights", positive_weights)

    def forward(
        self, logits: torch.Tensor, embeddings: torch.Tensor, labels: torch.Tensor,
        lighting: torch.Tensor | None = None, *, synthetic_pair_count: int = 0,
    ) -> dict[str, torch.Tensor]:
        classification = F.cross_entropy(logits, labels)
        keyword = classification.new_zeros(())
        lookalike = classification.new_zeros(())
        cross_light = classification.new_zeros(())
        synthetic_led = classification.new_zeros(())
        if self.keyword_head is not None:
            labeled = self.keyword_labeled[labels]
            per_image = F.binary_cross_entropy_with_logits(
                self.keyword_head(embeddings), self.keyword_targets[labels],
                pos_weight=self.keyword_positive_weights, reduction="none",
            ).mean(dim=1)
            keyword = (per_image * labeled).sum() / labeled.sum().clamp_min(1)
        if self.use_lookalikes or self.cross_light_weight:
            vectors = embeddings.float()
            distances = 1.0 - vectors @ vectors.T
            same_sku = labels[:, None].eq(labels[None, :])
            if self.use_lookalikes:
                # Only different SKUs in a declared lookalike group enter this triplet loss.
                identity = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
                positives = same_sku & ~identity
                negatives = self.related[labels[:, None], labels[None, :]]
                usable = positives.any(dim=1) & negatives.any(dim=1)
                hardest_positive = distances.masked_fill(~positives, float("-inf")).amax(dim=1)
                hardest_negative = distances.masked_fill(~negatives, float("inf")).amin(dim=1)
                margins = (hardest_positive - hardest_negative + 0.2).masked_fill(~usable, 0)
                lookalike = margins.relu().sum() / usable.sum().clamp_min(1)
            if self.cross_light_weight:
                if lighting is None:
                    raise ValueError("Cross-light loss requires lighting labels in each training batch.")
                neutral = lighting == LIGHTING_TO_INDEX["neutral"]
                led = lighting == LIGHTING_TO_INDEX["store_led"]
                # Count each neutral-to-LED pair once and let SKU classification separate classes.
                pairs = same_sku & neutral[:, None] & led[None, :]
                cross_light = distances.clamp_min(0).masked_fill(~pairs, 0).sum() / pairs.sum().clamp_min(1)
        if self.synthetic_led_consistency_weight and synthetic_pair_count > 0:
            clean_vectors = F.normalize(embeddings[:synthetic_pair_count].float(), p=2, dim=1)
            led_vectors = F.normalize(embeddings[synthetic_pair_count:2 * synthetic_pair_count].float(), p=2, dim=1)
            synthetic_led = (1.0 - F.cosine_similarity(clean_vectors, led_vectors, dim=1)).clamp_min(0.0).mean()
        total = classification + self.keyword_weight * keyword + self.lookalike_weight * lookalike
        if self.cross_light_weight:
            total = total + self.cross_light_weight * cross_light
        if self.synthetic_led_consistency_weight:
            total = total + self.synthetic_led_consistency_weight * synthetic_led
        return {
            "loss": total, "sku_loss": classification, "keyword_loss": keyword,
            "lookalike_loss": lookalike, "cross_light_loss": cross_light,
            "synthetic_led_loss": synthetic_led,
        }
