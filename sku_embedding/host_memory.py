"""Small Linux memory snapshots without subprocesses or extra dependencies."""

from pathlib import Path


def _kb_fields(path: Path) -> dict[str, int]:
    try:
        rows = path.read_text().splitlines()
    except OSError:
        return {}
    values = {}
    for row in rows:
        key, _, value = row.partition(":")
        parts = value.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1] == "kB":
            values[key] = int(parts[0]) * 1024
    return values


def host_memory_snapshot(proc_root: Path = Path("/proc")) -> dict[str, int | None]:
    """RSS is this process only; MemAvailable includes reclaimable Linux caches."""
    process = _kb_fields(proc_root / "self" / "status")
    system = _kb_fields(proc_root / "meminfo")
    return {
        "process_rss_bytes": process.get("VmRSS"),
        "system_available_bytes": system.get("MemAvailable"),
        "system_total_bytes": system.get("MemTotal"),
    }


def format_gib(value: int | None) -> str:
    return "-" if value is None else f"{value / 2**30:.2f}G"


def memory_log(stage: str) -> str:
    memory = host_memory_snapshot()
    return (f"Memory | {stage} | Process RSS {format_gib(memory['process_rss_bytes'])}"
            f" | Linux available {format_gib(memory['system_available_bytes'])}"
            f" / {format_gib(memory['system_total_bytes'])}")
