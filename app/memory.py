"""Give freed host memory back to the operating system.

glibc keeps pages that Python, numpy and torch have freed, so the process
RSS stays at its peak after a transcription ends. Later jobs then start on
that higher baseline, and a long one can cross the container memory limit.
`release_host_memory` runs a garbage collection and then `malloc_trim(0)`,
which returns the free pages of every malloc arena to the kernel.

This module has no ML imports, so the request queue can use it.
"""

import ctypes
import ctypes.util
import gc
import logging
import os

logger = logging.getLogger(__name__)

_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
_libc = None
_libc_checked = False


def _malloc_trim():
    """glibc's malloc_trim, or None on a libc without it (musl, macOS)."""
    global _libc, _libc_checked
    if not _libc_checked:
        _libc_checked = True
        try:
            _libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
            _libc.malloc_trim.argtypes = [ctypes.c_size_t]
            _libc.malloc_trim.restype = ctypes.c_int
        except (OSError, AttributeError):
            _libc = None
    return _libc.malloc_trim if _libc is not None else None


def _rss_bytes():
    """Resident set size from /proc, or None where /proc is missing."""
    try:
        with open("/proc/self/statm") as statm:
            return int(statm.read().split()[1]) * _PAGE_SIZE
    except (OSError, ValueError, IndexError):
        return None


def release_host_memory(reason: str) -> None:
    """Collect garbage and trim the malloc heap; never raises."""
    try:
        # Free unreachable Python objects first, so their memory is in the
        # malloc free lists before the trim.
        before = _rss_bytes()
        gc.collect()

        # Return the free pages to the kernel where glibc allows it.
        trim = _malloc_trim()
        if trim is not None:
            trim(0)

        # Log the effect, so the RSS drop can be checked in production.
        after = _rss_bytes()
        if before is not None and after is not None:
            logger.info(
                "Host memory released after %s: RSS %.0f MiB -> %.0f MiB",
                reason, before / 2**20, after / 2**20,
            )
    except Exception as error:  # noqa: BLE001 - cleanup must not fail a request
        logger.warning("Host memory release failed after %s: %s", reason, type(error).__name__)
