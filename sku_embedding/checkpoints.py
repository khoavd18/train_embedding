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


def extract_optimizer_state(checkpoint: dict) -> dict | None:
    """Return saved AdamW state_dict from top-level checkpoint or nested training_state."""
    state = checkpoint.get("optimizer_state_dict")
    if isinstance(state, dict):
        return state
    training_state = checkpoint.get("training_state")
    if isinstance(training_state, dict) and isinstance(training_state.get("optimizer"), dict):
        return training_state["optimizer"]
    return None


def extract_scheduler_state(checkpoint: dict) -> dict | None:
    """Return saved scheduler state_dict from top-level checkpoint or nested training_state."""
    state = checkpoint.get("scheduler_state_dict")
    if isinstance(state, dict):
        return state
    training_state = checkpoint.get("training_state")
    if isinstance(training_state, dict) and isinstance(training_state.get("scheduler"), dict):
        return training_state["scheduler"]
    return None


def optimizer_state_compatible(saved_state: dict, optimizer: torch.optim.Optimizer) -> tuple[bool, str]:
    """Verify param-group counts, group lengths, and tensor shapes match before restoring optimizer."""
    saved_groups = saved_state.get("param_groups")
    saved_params = saved_state.get("state")
    if not isinstance(saved_groups, list) or not isinstance(saved_params, dict):
        return False, "checkpoint optimizer state is malformed"
    saved_lens = [len(group.get("params", ())) if isinstance(group, dict) else -1 for group in saved_groups]
    current_lens = [len(group["params"]) for group in optimizer.param_groups]
    if saved_lens != current_lens:
        return False, f"param-group shape mismatch (saved={saved_lens}, expected={current_lens})"
    for saved_group, current_group in zip(saved_groups, optimizer.param_groups):
        for saved_id, param in zip(saved_group.get("params", ()), current_group["params"]):
            entry = saved_params.get(saved_id)
            if not isinstance(entry, dict):
                continue
            for value in entry.values():
                if isinstance(value, torch.Tensor) and value.ndim > 0 and tuple(value.shape) != tuple(param.shape):
                    return False, f"parameter state shape mismatch (saved={tuple(value.shape)}, expected={tuple(param.shape)})"
    return True, "compatible"


def restore_optimizer_state(
    optimizer: torch.optim.Optimizer,
    checkpoint: dict,
    *,
    completed_epochs: int,
    saved_head_epochs: int,
    target_head_epochs: int,
    architecture_expanded: bool = False,
) -> tuple[bool, str]:
    """Restore optimizer state on resume when compatible, otherwise explain fallback reason."""
    if architecture_expanded:
        return False, "initialized from scratch (architecture expanded)"
    saved_opt = extract_optimizer_state(checkpoint)
    if saved_opt is None:
        return False, "initialized from scratch (checkpoint missing optimizer state)"
    was_frozen = bool(saved_head_epochs and completed_epochs <= saved_head_epochs)
    next_is_unfrozen = not (target_head_epochs and completed_epochs + 1 <= target_head_epochs)
    if was_frozen and next_is_unfrozen:
        return False, f"initialized from scratch (phase change frozen -> unfrozen at epoch {completed_epochs + 1})"
    compatible, reason = optimizer_state_compatible(saved_opt, optimizer)
    if not compatible:
        return False, f"initialized from scratch ({reason})"
    try:
        optimizer.load_state_dict(saved_opt)
    except (ValueError, RuntimeError) as error:
        return False, f"initialized from scratch ({error})"
    return True, "restored"


def restore_scheduler_state(
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    checkpoint: dict,
    optimizer: torch.optim.Optimizer,
) -> tuple[bool, str]:
    """Restore scheduler state if saved state matches param groups."""
    saved_sched = extract_scheduler_state(checkpoint)
    if saved_sched is None:
        return False, "fast-forwarded (checkpoint missing scheduler state)"
    base_lrs = saved_sched.get("base_lrs")
    last_epoch = saved_sched.get("last_epoch")
    if (not isinstance(base_lrs, list) or len(base_lrs) != len(optimizer.param_groups)
            or isinstance(last_epoch, bool) or not isinstance(last_epoch, int) or last_epoch < 0):
        return False, "fast-forwarded (incompatible scheduler state)"
    try:
        scheduler.load_state_dict(saved_sched)
    except (ValueError, RuntimeError, TypeError) as error:
        return False, f"fast-forwarded ({error})"
    return True, "restored"
