"""Shared-box etiquette for v2 DGX jobs: refuse to start when memory is tight (co-tenants: velarya, olmo)."""
import os


def mem_available_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    return float("inf")


def require_memory(min_gb: float = 20.0) -> None:
    gb = mem_available_gb()
    if gb < min_gb:
        raise SystemExit(f"refusing to start: only {gb:.1f} GB available (< {min_gb} GB) on the shared DGX")
    os.nice(10)
