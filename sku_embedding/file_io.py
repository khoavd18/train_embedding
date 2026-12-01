"""Read source files with optional, best-effort Linux page-cache advice."""

from contextlib import contextmanager
import os
from pathlib import Path
import warnings


FILE_CACHE_POLICIES = ("normal", "drop-after-read")


def cache_advice_available() -> bool:
    return callable(getattr(os, "posix_fadvise", None)) and hasattr(os, "POSIX_FADV_DONTNEED")


@contextmanager
def read_binary(path: Path, *, cache_policy: str = "normal"):
    """Never write to the source; discard only this file's cached pages if requested.

    DONTNEED is a kernel hint, not a memory limit. Unsupported platforms/filesystems
    retain normal read behavior and emit a warning rather than losing samples.
    """
    if cache_policy not in FILE_CACHE_POLICIES:
        raise ValueError(f"Unsupported file cache policy: {cache_policy}")
    with path.open("rb") as handle:
        try:
            yield handle
        finally:
            if cache_policy == "drop-after-read" and not handle.closed:
                if not cache_advice_available():
                    warnings.warn("File cache advice unavailable; using normal file reads.", RuntimeWarning)
                else:
                    try:
                        os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        warnings.warn("File cache advice rejected; using normal file reads.", RuntimeWarning)
