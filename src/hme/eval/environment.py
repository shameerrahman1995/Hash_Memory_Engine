"""Environment capture for reproducible benchmark reports (plan section 3).

Records the machine and software versions a benchmark ran on, plus (optionally)
the salient knobs of the engine under test.  Everything here is best-effort:
:func:`capture_environment` must never raise, so unknown fields resolve to
``None`` or ``"unknown"`` rather than propagating an exception.

Only stdlib is imported eagerly; optional third-party versions are probed
defensively.
"""
from __future__ import annotations

import os
import platform
import subprocess
import sys
from typing import Optional

__all__ = ["capture_environment", "rss_bytes"]


def _safe(fn, default=None):
    """Call ``fn`` returning ``default`` on any exception."""
    try:
        return fn()
    except Exception:
        return default


def _cpu_model() -> str:
    """Best-effort human-readable CPU model string."""
    # macOS: platform.processor() is often empty, so ask sysctl.
    if sys.platform == "darwin":
        model = _safe(lambda: subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            stderr=subprocess.DEVNULL,
        ).decode().strip())
        if model:
            return model
    # Linux: parse /proc/cpuinfo for the model name.
    if sys.platform.startswith("linux"):
        def _from_cpuinfo():
            with open("/proc/cpuinfo") as fh:
                for line in fh:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
            return None
        model = _safe(_from_cpuinfo)
        if model:
            return model
    # Fallbacks.
    return _safe(platform.processor) or _safe(lambda: platform.machine()) \
        or "unknown"


def _total_ram_bytes() -> Optional[int]:
    """Best-effort total physical RAM in bytes, or ``None`` if unknown."""
    # POSIX (Linux and most Unix): pages * page size.
    ram = _safe(lambda: os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    if ram:
        return int(ram)
    # macOS: hw.memsize via sysctl (SC_PHYS_PAGES is absent there).
    if sys.platform == "darwin":
        out = _safe(lambda: subprocess.check_output(
            ["sysctl", "-n", "hw.memsize"], stderr=subprocess.DEVNULL,
        ).decode().strip())
        if out and out.isdigit():
            return int(out)
    return None


def _pkg_version(module_name: str) -> Optional[str]:
    """Return the installed version of ``module_name`` or ``None``."""
    def _get():
        mod = __import__(module_name)
        return getattr(mod, "__version__", None)
    return _safe(_get)


def capture_environment(engine=None) -> dict:
    """Capture the current hardware / software environment.

    Never raises: any field that cannot be determined is set to ``None`` or
    ``"unknown"``.

    Args:
        engine: Optional ``HashMemoryEngine`` whose salient configuration is
            recorded alongside the machine details.

    Returns:
        A dict describing CPU, RAM, OS, Python and key package versions, plus
        engine settings when an engine is supplied.
    """
    env = {
        "cpu_model": _safe(_cpu_model, "unknown"),
        "cpu_cores": _safe(os.cpu_count),
        "total_ram_bytes": _total_ram_bytes(),
        "os": _safe(platform.platform, "unknown"),
        "python": _safe(platform.python_version, "unknown"),
        "numpy": _pkg_version("numpy"),
        "blake3": _pkg_version("blake3"),
        "zstandard": _pkg_version("zstandard"),
    }

    if engine is not None:
        cfg = _safe(lambda: engine.config)
        env["engine"] = {
            "embedder": _safe(
                lambda: getattr(engine.embedder, "name",
                                type(engine.embedder).__name__)),
            "embedding_dim": _safe(lambda: engine.dim),
            "binary_bits": _safe(lambda: cfg.binary_bits),
            "chunk_size": _safe(lambda: cfg.chunk_size),
            "top_k": _safe(lambda: cfg.top_k),
        }

    return env


def rss_bytes() -> int:
    """Current process resident set size (RSS) in bytes.

    Uses ``resource.getrusage(RUSAGE_SELF).ru_maxrss``.  That field's unit is
    platform-dependent: macOS/BSD report *bytes* while Linux reports
    *kilobytes*.  We normalise to bytes based on :data:`sys.platform`.  Returns
    ``0`` if ``resource`` is unavailable (e.g. on Windows).
    """
    try:
        import resource
    except ImportError:
        return 0

    ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        # macOS reports ru_maxrss in bytes already.
        return int(ru_maxrss)
    # Linux (and other Unix) report kilobytes.
    return int(ru_maxrss) * 1024
