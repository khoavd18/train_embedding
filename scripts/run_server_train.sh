#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
DATA_ROOT="${DATA_ROOT:-/home/pot/sku_detection_project}"
OUT_DIR="${OUT_DIR:-/home/pot/train_embedding/runs}"
CONFIG_DIR="${CONFIG_DIR:-$REPO_ROOT}"
BATCH_SIZE="${BATCH_SIZE:-32}"
WORKERS="${WORKERS:-0}"
EVAL_WORKERS="${EVAL_WORKERS:-0}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-1}"
FILE_CACHE_POLICY="${FILE_CACHE_POLICY:-drop-after-read}"
# Bound CPU thread/allocator overhead; callers may override these explicitly.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}" PYTHONUNBUFFERED=1
MODE="${1:-preflight}"
cd -- "$REPO_ROOT"

common=(--data-root "$DATA_ROOT" --config-dir "$CONFIG_DIR"
  --image-size 320 --batch-size "$BATCH_SIZE" --workers "$WORKERS"
  --eval-workers "$EVAL_WORKERS" --prefetch-factor "$PREFETCH_FACTOR" --no-pin-memory --no-persistent-workers
  --file-cache-policy "$FILE_CACHE_POLICY"
  --backbone-lr 1e-4 --head-lr 1e-3 --lr-scheduler cosine --min-lr-ratio 0.05
  --led-aug-profile shelf_led --synthetic-led-consistency-weight 0.2
  --cross-light-weight 0 --lookalike-weight 0.2 --keyword-weight 0.3
  --select-on all --max-valid-sources-per-sku 3 --validate-every 1 --seed 42)
case "$MODE" in
  preflight)
    command=("$PYTHON" -u -B train.py "${common[@]}" --preflight)
    ;;
  smoke|train_full|train_baseline)
    epochs=25; head_epochs=3
    if [[ "$MODE" == smoke ]]; then
      epochs=1; head_epochs=0
      common+=(--max-train-batches "${SMOKE_BATCHES:-50}")
    fi
    if [[ "$MODE" == train_baseline ]]; then common+=(--lookalike-weight 0 --keyword-weight 0); fi
    run_name="${RUN_NAME:-${MODE}_$(date +%Y%m%d_%H%M%S)}"
    command=("$PYTHON" -u -B train.py "${common[@]}"
      --output-dir "$OUT_DIR" --run-name "$run_name"
      --epochs "$epochs" --head-epochs "$head_epochs" --device cuda --log-every 25)
    # Default: a new MobileNetV3 run initialized with ImageNet weights.
    # Set FROM_SCRATCH=1 explicitly for random initialization instead.
    if [[ "${FROM_SCRATCH:-0}" == 1 ]]; then command+=(--from-scratch); fi
    ;;
  eval_full)
    if [[ $# -ne 2 ]]; then printf 'Usage: %s eval_full <checkpoint>\n' "$0" >&2; exit 2; fi
    report="${EVAL_OUTPUT:-$OUT_DIR/eval_full_$(date +%Y%m%d_%H%M%S).json}"
    command=("$PYTHON" -u -B evaluate_checkpoint.py --checkpoint "$2"
      --data-root "$DATA_ROOT" --config-dir "$CONFIG_DIR" --full-validation
      --batch-size "$BATCH_SIZE" --workers "$EVAL_WORKERS" --prefetch-factor "$PREFETCH_FACTOR"
      --no-pin-memory --no-persistent-workers --device cuda --output "$report")
    command+=(--file-cache-policy "$FILE_CACHE_POLICY")
    ;;
  *) printf 'Modes: preflight | smoke | train_full | train_baseline | eval_full <checkpoint>\n' >&2; exit 2 ;;
esac
if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '%q ' "${command[@]}"; printf '\n'; exit 0; fi
if [[ "$MODE" != preflight ]]; then
  "$PYTHON" -c 'import torch, torchvision, PIL, tqdm; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); print(torch.ones(2, device="cuda").sum().item())'
fi
exec "${command[@]}"
