"""Show live bars in terminals and periodic lines when capturing output."""

from contextlib import nullcontext
import sys


def terminal_bar(total: int, label: str, *, enabled: bool, header: str = ""):
    if not enabled or not sys.stdout.isatty():
        return nullcontext()
    try:
        from tqdm import tqdm
    except ImportError:
        return nullcontext()

    if header:
        print(header, flush=True)
    return tqdm(total=total, desc=label, file=sys.stdout, dynamic_ncols=True, unit="batch")


def batches_with_progress(loader, label: str, every: int):
    if not every:
        yield from loader
        return

    total = len(loader)
    with terminal_bar(total, label, enabled=True) as bar:
        for step, batch in enumerate(loader, 1):
            yield batch
            if bar is not None:
                bar.update()
            elif step % every == 0 or step == total:
                print(f"{label} batches: {step}/{total}", flush=True)
