"""Cosine retrieval evaluation for SKU embeddings."""

from __future__ import annotations

from collections import Counter

import torch

from .console import batches_with_progress
from .lighting import LIGHTING_CONDITIONS


def recall_metrics(
    counts: torch.Tensor, hits_at_1: torch.Tensor, hits_at_3: torch.Tensor, hits_at_5: torch.Tensor,
) -> dict:
    queries = counts.sum().item()
    covered = counts > 0
    return {
        "queries": queries,
        "macro_recall_at_1": (hits_at_1[covered] / counts[covered]).mean().item() if queries else None,
        "macro_recall_at_3": (hits_at_3[covered] / counts[covered]).mean().item() if queries else None,
        "macro_recall_at_5": (hits_at_5[covered] / counts[covered]).mean().item() if queries else None,
        "micro_recall_at_1": hits_at_1.sum().item() / queries if queries else None,
        "micro_recall_at_3": hits_at_3.sum().item() / queries if queries else None,
        "micro_recall_at_5": hits_at_5.sum().item() / queries if queries else None,
    }


def retrieval_summary(gallery_skus, counts, hits_at_1, hits_at_3, hits_at_5) -> dict:
    num_skus = len(gallery_skus)
    by_condition = [
        values.reshape(len(LIGHTING_CONDITIONS), num_skus) for values in (counts, hits_at_1, hits_at_3, hits_at_5)
    ]
    counts, hits_at_1, hits_at_3, hits_at_5 = (values.sum(dim=0) for values in by_condition)
    return {
        **recall_metrics(counts, hits_at_1, hits_at_3, hits_at_5),
        "gallery_skus": num_skus,
        "effective_k_for_recall_at_3": min(3, num_skus),
        "effective_k_for_recall_at_5": min(5, num_skus),
        "per_sku": {
            sku: {
                "queries": counts[index].item(),
                "recall_at_1": hits_at_1[index].item() / counts[index].item(),
                "recall_at_3": hits_at_3[index].item() / counts[index].item(),
                "recall_at_5": hits_at_5[index].item() / counts[index].item(),
            }
            for index, sku in enumerate(gallery_skus)
            if counts[index] > 0
        },
        "by_lighting": {
            condition: recall_metrics(*(values[index] for values in by_condition))
            for index, condition in enumerate(LIGHTING_CONDITIONS)
        },
    }


@torch.inference_mode()
def evaluate(
    model, gallery_loader, valid_loader, gallery_skus, device, *, sku_brands=None, progress_every=0,
) -> dict:
    model.eval()
    gallery_vectors = []
    gallery_labels = []
    for images, targets in batches_with_progress(gallery_loader, "Gallery", progress_every):
        gallery_vectors.append(model.extract_embedding(images.to(device, non_blocking=True)))
        gallery_labels.append(targets)
    references = torch.cat(gallery_vectors)
    reference_labels = torch.cat(gallery_labels).to(device)

    num_skus = len(gallery_skus)
    k = min(5, num_skus)
    k3 = min(3, num_skus)
    bins = num_skus * len(LIGHTING_CONDITIONS)
    counts = torch.zeros(bins, dtype=torch.int64)
    hits_at_1 = torch.zeros_like(counts)
    hits_at_3 = torch.zeros_like(counts)
    hits_at_5 = torch.zeros_like(counts)
    brands = None
    if sku_brands is not None:
        brand_numbers = {name: number for number, name in enumerate(sorted(set(sku_brands.values())))}
        brands = torch.tensor([brand_numbers[sku_brands[sku]] for sku in gallery_skus], device=device)
        same_brand_hits_at_1 = torch.zeros_like(counts)
        same_brand_hits_at_3 = torch.zeros_like(counts)
        same_brand_hits_at_5 = torch.zeros_like(counts)
        confusion: Counter[tuple[int, int]] = Counter()
        recovered_at_1 = 0

    for images, targets, lighting in batches_with_progress(valid_loader, "Validation", progress_every):
        queries = model.extract_embedding(images.to(device, non_blocking=True))
        sku_scores = queries.new_full((len(queries), num_skus), float("-inf"))
        # Limit the similarity matrix and pool all gallery images of each SKU by their best score.
        for start in range(0, len(references), 4096):
            end = start + 4096
            similarities = queries @ references[start:end].T
            labels = reference_labels[start:end].expand(len(queries), -1)
            sku_scores.scatter_reduce_(1, labels, similarities, reduce="amax")
        ranked = torch.argsort(sku_scores, dim=1, descending=True, stable=True)[:, :k].cpu()
        matches = ranked.eq(targets[:, None])
        keys = lighting * num_skus + targets
        counts += torch.bincount(keys, minlength=bins)
        hits_at_1 += torch.bincount(keys[matches[:, 0]], minlength=bins)
        hits_at_3 += torch.bincount(keys[matches[:, :k3].any(dim=1)], minlength=bins)
        hits_at_5 += torch.bincount(keys[matches.any(dim=1)], minlength=bins)
        if brands is not None:
            query_brands = brands[targets.to(device)]
            same_brand_scores = sku_scores.masked_fill(query_brands[:, None] != brands, float("-inf"))
            same_brand_ranked = torch.argsort(same_brand_scores, dim=1, descending=True, stable=True)[:, :k].cpu()
            same_brand_matches = same_brand_ranked.eq(targets[:, None])
            same_brand_hits_at_1 += torch.bincount(keys[same_brand_matches[:, 0]], minlength=bins)
            same_brand_hits_at_3 += torch.bincount(keys[same_brand_matches[:, :k3].any(dim=1)], minlength=bins)
            same_brand_hits_at_5 += torch.bincount(keys[same_brand_matches.any(dim=1)], minlength=bins)
            recovered_at_1 += (same_brand_matches[:, 0] & ~matches[:, 0]).sum().item()
            wrong = ~same_brand_matches[:, 0]
            confusion.update(zip(targets[wrong].tolist(), same_brand_ranked[wrong, 0].tolist()))

    report = retrieval_summary(gallery_skus, counts, hits_at_1, hits_at_3, hits_at_5)
    if brands is not None:
        scoped = retrieval_summary(
            gallery_skus, counts, same_brand_hits_at_1, same_brand_hits_at_3, same_brand_hits_at_5,
        )
        scoped["brand_source"] = "ground_truth_item_code"
        scoped["recovered_at_1"] = recovered_at_1
        scoped["confusions_at_1"] = [
            {"true_sku": gallery_skus[actual], "predicted_sku": gallery_skus[predicted], "queries": count}
            for (actual, predicted), count in confusion.most_common()
        ]
        report["same_brand"] = scoped
    return report
