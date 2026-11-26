"""SKU groups and keyword labels supplied with the training data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .dataset import item_code


@dataclass(frozen=True)
class TrainingSupervision:
    groups: tuple[tuple[str, ...], ...]
    vocabulary: tuple[str, ...]
    keywords: dict[str, frozenset[str]]

    def active_groups(self, train_counts: dict[str, int]) -> list[tuple[str, ...]]:
        groups = [tuple(sku for sku in group if train_counts.get(sku, 0) >= 2) for group in self.groups]
        return [group for group in groups if len(group) >= 2]


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def unique_words(values: object) -> bool:
    return (
        isinstance(values, list)
        and all(isinstance(word, str) and word.strip() for word in values)
        and len(set(values)) == len(values)
    )


def load_supervision(lookalike_path: Path | None, keyword_path: Path | None) -> TrainingSupervision:
    groups = []
    if lookalike_path is not None:
        rows = read_json(lookalike_path).get("groups")
        if not isinstance(rows, list) or not all(unique_words(row) for row in rows):
            raise ValueError(f"Expected groups of SKU labels in {lookalike_path}")
        for row in rows:
            # A SKU may belong to more than one group. Keep the groups themselves.
            group = tuple(dict.fromkeys(item_code(label.strip()) for label in row))
            if len(group) >= 2:
                groups.append(group)

    vocab = []
    keywords: dict[str, frozenset[str]] = {}
    if keyword_path is not None:
        document = read_json(keyword_path)
        vocab = document.get("vocab")
        labels = document.get("class_to_keywords")
        if not unique_words(vocab) or not isinstance(labels, dict):
            raise ValueError(f"Expected vocab and class_to_keywords in {keyword_path}")
        vocabulary = set(vocab)
        for label, words in labels.items():
            if not label.strip() or not unique_words(words) or not set(words) <= vocabulary:
                raise ValueError(f"Invalid keyword labels for {label!r} in {keyword_path}")
            sku = item_code(label.strip())
            values = frozenset(words)
            if sku in keywords and keywords[sku] != values:
                raise ValueError(f"Conflicting keyword labels for item code {sku}")
            keywords[sku] = values
    return TrainingSupervision(tuple(groups), tuple(vocab), keywords)
