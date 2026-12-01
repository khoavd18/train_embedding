"""Bound DataLoader buffering without requiring CUDA or changing model losses."""
import argparse

from .file_io import FILE_CACHE_POLICIES


def add_loader_options(parser, *, training=False):
    parser.add_argument("--file-cache-policy", choices=FILE_CACHE_POLICIES, default="normal",
                        help="Linux file-cache hint after hashing/decoding inputs; drop-after-read reduces cache retention at possible I/O cost.")
    parser.add_argument("--prefetch-factor", type=int, default=1,
                        help="Batches prefetched per worker; omitted from DataLoader when workers=0 (default: 1).")
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=False,
                        help="Pin host tensors for CUDA transfer; disabled by default to reduce host-memory pressure.")
    parser.add_argument("--persistent-workers", action=argparse.BooleanOptionalAction, default=False,
                        help="Keep training workers between epochs. Evaluation workers are always nonpersistent.")
    if training:
        parser.add_argument("--eval-workers", type=int, default=0,
                            help="Gallery/valid workers during training (default: 0, separate from --workers).")


def loader_worker_options(args, device, *, training):
    eval_workers = getattr(args, "eval_workers", None)
    workers = args.workers if training or eval_workers is None else eval_workers
    prefetch = getattr(args, "prefetch_factor", 1)
    if workers < 0 or prefetch < 1:
        raise ValueError("Loader workers must be nonnegative and prefetch-factor must be positive.")
    options = {
        "num_workers": workers,
        "pin_memory": device.type == "cuda" and bool(getattr(args, "pin_memory", False)),
        "persistent_workers": workers > 0 and training and bool(getattr(args, "persistent_workers", False)),
    }
    if workers > 0:
        options["prefetch_factor"] = prefetch
    return options
