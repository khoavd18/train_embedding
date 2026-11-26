"""Train-time supervision for lookalike SKUs and keyword labels."""

from __future__ import annotations

import random
from collections import defaultdict
from itertools import combinations

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import BatchSampler

from .dataset import Sample
from .supervision import TrainingSupervision


class LookalikeBatchSampler:
    """Add a four-image batch from one lookalike group per four regular batches."""

    def __init__(self, base: BatchSampler, samples: list[Sample], groups: list[tuple[str, ...]], seed: int) -> None:
        self.base = base
        self.groups = groups
        self.seed = seed
        self.epoch = 0
        self.rows_by_sku: dict[str, list[int]] = defaultdict(list)
        self.rows_by_light: dict[tuple[str, str], list[int]] = defaultdict(list)
        for row, sample in enumerate(samples):
            self.rows_by_sku[sample.sku].append(row)
            if sample.lighting in ("neutral", "store_led"):
                self.rows_by_light[sample.sku, sample.lighting].append(row)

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
            if index % 4 == 0:
                pair = rng.sample(groups[(index // 4) % len(groups)], 2)
                yield [row for sku in pair for row in self.sample_sku(sku, rng)]

    def __len__(self) -> int:
        regular = len(self.base)
        return regular + (regular + 3) // 4


class TrainingLoss(nn.Module):
    def __init__(
        self, class_to_idx: dict[str, int], embedding_dim: int, supervision: TrainingSupervision,
        groups: list[tuple[str, ...]], keyword_weight: float, lookalike_weight: float,
    ) -> None:
        super().__init__()
        self.keyword_weight = keyword_weight
        self.lookalike_weight = lookalike_weight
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

    def forward(self, logits: torch.Tensor, embeddings: torch.Tensor, labels: torch.Tensor) -> dict[str, torch.Tensor]:
        classification = F.cross_entropy(logits, labels)
        keyword = classification.new_zeros(())
        lookalike = classification.new_zeros(())
        if self.keyword_head is not None:
            labeled = self.keyword_labeled[labels]
            per_image = F.binary_cross_entropy_with_logits(
                self.keyword_head(embeddings), self.keyword_targets[labels],
                pos_weight=self.keyword_positive_weights, reduction="none",
            ).mean(dim=1)
            keyword = (per_image * labeled).sum() / labeled.sum().clamp_min(1)
        if self.use_lookalikes:
            # Only different SKUs in a declared lookalike group enter this triplet loss.
            vectors = embeddings.float()
            distances = 1.0 - vectors @ vectors.T
            same_sku = labels[:, None].eq(labels[None, :])
            identity = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
            positives = same_sku & ~identity
            negatives = self.related[labels[:, None], labels[None, :]]
            usable = positives.any(dim=1) & negatives.any(dim=1)
            hardest_positive = distances.masked_fill(~positives, float("-inf")).amax(dim=1)
            hardest_negative = distances.masked_fill(~negatives, float("inf")).amin(dim=1)
            margins = (hardest_positive - hardest_negative + 0.2).masked_fill(~usable, 0)
            lookalike = margins.relu().sum() / usable.sum().clamp_min(1)
        total = classification + self.keyword_weight * keyword + self.lookalike_weight * lookalike
        return {"loss": total, "sku_loss": classification, "keyword_loss": keyword, "lookalike_loss": lookalike}
