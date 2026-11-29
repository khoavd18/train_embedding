"""Save epoch checkpoints and load weights from current or legacy runs."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn


def save_checkpoint(path: Path, checkpoint: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def load_for_resume(
    path: Path, mapping: dict, *, epochs: int, image_size: int, validation_policy: dict,
) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    completed = checkpoint.get("epoch") if isinstance(checkpoint, dict) else None
    if not isinstance(completed, int) or completed < 1:
        raise ValueError("The checkpoint must record a completed training epoch.")
    if completed >= epochs:
        raise ValueError(f"--epochs is the total target and must be greater than checkpoint epoch {completed}.")
    if checkpoint["class_to_idx"] != mapping["class_to_idx"]:
        raise ValueError("Checkpoint SKU classes or their order differ from the training folders.")
    if checkpoint.get("item_code_to_idx", mapping["item_code_to_idx"]) != mapping["item_code_to_idx"]:
        raise ValueError("Checkpoint item-code mapping differs from the training dataset.")

    saved_config = checkpoint["config"]
    if saved_config["model"]["name"] != "mobilenet_v3_large":
        raise ValueError("The checkpoint must contain a MobileNetV3-Large embedding model.")
    if saved_config["dataset"]["image_size"] != image_size:
        raise ValueError("Use the checkpoint's original --image-size when resuming.")
    saved_policy = saved_config["dataset"].get("validation_policy")
    if saved_policy is not None and saved_policy != validation_policy:
        raise ValueError("Use the checkpoint's original validation source limit and --select-on scope.")
    saved_scope = saved_config["training"].get("selection_lighting")
    if saved_scope is not None and saved_scope != validation_policy["selection_lighting"]:
        raise ValueError("Use the checkpoint's original --select-on scope.")
    return checkpoint


def load_for_finetune(path: Path, mapping: dict, *, image_size: int) -> dict:
    """Load compatible weights for a new run without continuing its old schedule.

    The caller starts new epochs, optimizer state, history and model selection.
    Unlike an interrupted-run resume, a fine-tune can use a new validation policy.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("The checkpoint must contain a training checkpoint dictionary.")
    completed = checkpoint.get("epoch")
    if isinstance(completed, bool) or not isinstance(completed, int) or completed < 1:
        raise ValueError("The checkpoint must record a completed training epoch.")
    if checkpoint.get("class_to_idx") != mapping["class_to_idx"]:
        raise ValueError("Checkpoint SKU classes or their order differ from the training folders.")
    if checkpoint.get("item_code_to_idx", mapping["item_code_to_idx"]) != mapping["item_code_to_idx"]:
        raise ValueError("Checkpoint item-code mapping differs from the training dataset.")
    saved_config = checkpoint.get("config")
    if not isinstance(saved_config, dict):
        raise ValueError("The checkpoint must record its model and dataset configuration.")
    model_config = saved_config.get("model")
    if not isinstance(model_config, dict) or model_config.get("name") != "mobilenet_v3_large":
        raise ValueError("The checkpoint must contain a MobileNetV3-Large embedding model.")
    dataset_config = saved_config.get("dataset")
    if not isinstance(dataset_config, dict) or dataset_config.get("image_size") != image_size:
        raise ValueError("Use the checkpoint's original --image-size when fine-tuning.")
    return checkpoint


def restore_keyword_head(
    head: nn.Linear | None, checkpoint: dict, vocabulary: tuple[str, ...], *,
    allow_expansion: bool = False,
) -> dict:
    """Restore keyword rows, optionally appending fresh outputs for a fine-tune.

    Output indices retain their original meanings. Removing, renaming or
    reordering words is rejected even when expansion is enabled. The encoder and
    source checkpoint are untouched, and newly appended rows keep the head's
    original initialization.
    """
    state = checkpoint.get("keyword_head_state_dict")
    if (state is None) != (head is None):
        raise ValueError("Use the checkpoint's original keyword labels and keyword weight.")
    if head is None:
        return {"mode": "disabled", "old_size": 0, "new_size": 0,
                "copied_rows": 0, "new_words": []}
    if not isinstance(head, nn.Linear):
        raise ValueError("The keyword head must be a Linear layer.")
    saved_vocabulary = checkpoint.get("keyword_vocabulary")
    if not isinstance(saved_vocabulary, (tuple, list)):
        raise ValueError("The checkpoint must record its keyword vocabulary.")
    old_words = tuple(saved_vocabulary)
    new_words = tuple(vocabulary)
    for words in (old_words, new_words):
        if (any(not isinstance(word, str) or not word for word in words)
                or len(set(words)) != len(words)):
            raise ValueError("Keyword vocabulary must contain unique nonempty words.")
    if old_words != new_words:
        if not allow_expansion:
            raise ValueError("Keyword vocabulary differs from the checkpoint.")
        if len(new_words) < len(old_words) or new_words[:len(old_words)] != old_words:
            raise ValueError("Fine-tuning only supports appending keyword words; keep all original words in their original order.")
    if head.out_features != len(new_words):
        raise ValueError("Keyword head output size differs from the new keyword vocabulary.")
    expected_keys = {"weight", "bias"} if head.bias is not None else {"weight"}
    if not isinstance(state, dict) or set(state) != expected_keys:
        raise ValueError("Checkpoint keyword head parameters do not match the target Linear head.")
    old_size = len(old_words)
    weight = state["weight"]
    if not isinstance(weight, torch.Tensor) or tuple(weight.shape) != (old_size, head.in_features):
        raise ValueError("Checkpoint keyword head weight shape differs from its vocabulary or embedding dimension.")
    bias = state.get("bias")
    if head.bias is not None and (not isinstance(bias, torch.Tensor) or tuple(bias.shape) != (old_size,)):
        raise ValueError("Checkpoint keyword head bias shape differs from its vocabulary.")
    # Validate every parameter before mutating the target, including the bias.
    with torch.no_grad():
        head.weight[:old_size].copy_(weight)
        if head.bias is not None:
            head.bias[:old_size].copy_(bias)
    return {"mode": "expanded" if len(new_words) > old_size else "restored",
            "old_size": old_size, "new_size": len(new_words), "copied_rows": old_size,
            "new_words": list(new_words[old_size:])}


def legacy_history(path: Path, checkpoint: dict) -> list[dict]:
    """Keep the history up to the saved weights, including standalone checkpoints."""
    epoch = checkpoint["epoch"]
    validation = checkpoint.get("validation")
    try:
        old_report = json.loads(path.with_name("metrics.json").read_text(encoding="utf-8"))
        rows = old_report.get("epochs", []) if isinstance(old_report, dict) else []
    except (OSError, ValueError):
        rows = []
    for index, row in enumerate(rows):
        if row.get("epoch") == epoch and row.get("validation") == validation:
            return rows[:index + 1]
    return [{"epoch": epoch, "train_loss": None, "training": None, "validation": validation}]
