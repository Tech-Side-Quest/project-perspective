"""macOS memory probes with no third-party dependencies (usable from both environments).

phys_footprint   what Activity Monitor calls 'Memory' for a process; unlike RSS it includes the
                 Metal/MPS buffers of unified memory. lifetime_max = the peak since process start;
                 interval_max = the peak since the last reset (the worker resets it per job).
swap             sysctl vm.swapusage (bytes)
pressure         sysctl kern.memorystatus_vm_pressure_level: 1 normal, 2 warn, 4 critical
Read-only: nothing here changes a system setting.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys

_libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True) if sys.platform == "darwin" else None
_FIELDS = ["user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size", "resident_size",
           "phys_footprint", "proc_start_abstime", "proc_exit_abstime", "child_user_time", "child_system_time",
           "child_pkg_idle_wkups", "child_interrupt_wkups", "child_pageins", "child_elapsed_abstime",
           "diskio_bytesread", "diskio_byteswritten", "qos_default", "qos_maintenance", "qos_background",
           "qos_utility", "qos_legacy", "qos_user_initiated", "qos_user_interactive", "billed_system_time",
           "serviced_system_time", "logical_writes", "lifetime_max_phys_footprint", "instructions", "cycles",
           "billed_energy", "serviced_energy", "interval_max_phys_footprint", "runnable_time"]
PRESSURE_NAMES = {0: "unknown", 1: "normal", 2: "warn", 4: "critical"}


class _RUsageV4(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f, ctypes.c_uint64) for f in _FIELDS]


def footprint(pid: int | None = None) -> dict:
    """{'phys_footprint', 'lifetime_max_phys_footprint', 'interval_max_phys_footprint', 'resident_size'} in bytes
    ({} if unavailable). interval_max = peak since the last reset_interval_peak()."""
    if _libc is None:
        return {}
    buf = _RUsageV4()
    if _libc.proc_pid_rusage(pid or os.getpid(), 4, ctypes.byref(buf)) != 0:
        return {}
    return {"phys_footprint": buf.phys_footprint, "lifetime_max_phys_footprint": buf.lifetime_max_phys_footprint,
            "interval_max_phys_footprint": buf.interval_max_phys_footprint, "resident_size": buf.resident_size}


def reset_interval_peak(pid: int | None = None) -> bool:
    """Restart interval_max_phys_footprint (libproc proc_reset_footprint_interval) so the next reading is the
    peak of one job only; lifetime_max keeps counting from process start. Touches only this process's counter."""
    if _libc is None or not hasattr(_libc, "proc_reset_footprint_interval"):
        return False
    return _libc.proc_reset_footprint_interval(pid or os.getpid()) == 0


def _sysctl(name: str, ctype):
    if _libc is None:
        return None
    val = ctype()
    size = ctypes.c_size_t(ctypes.sizeof(val))
    if _libc.sysctlbyname(name.encode(), ctypes.byref(val), ctypes.byref(size), None, 0) != 0:
        return None
    return val


class _XswUsage(ctypes.Structure):
    _fields_ = [("total", ctypes.c_uint64), ("avail", ctypes.c_uint64), ("used", ctypes.c_uint64),
                ("pagesize", ctypes.c_uint32), ("encrypted", ctypes.c_int32)]


def swap_used() -> int | None:
    v = _sysctl("vm.swapusage", _XswUsage)
    return int(v.used) if v is not None else None


def pressure_level() -> int:
    v = _sysctl("kern.memorystatus_vm_pressure_level", ctypes.c_int)
    return int(v.value) if v is not None else 0


def total_memory() -> int | None:
    v = _sysctl("hw.memsize", ctypes.c_uint64)
    return int(v.value) if v is not None else None


def snapshot(pid: int | None = None) -> dict:
    lvl = pressure_level()
    return {**footprint(pid), "swap_used": swap_used(), "pressure_level": lvl, "pressure": PRESSURE_NAMES.get(lvl, str(lvl))}


def gb(x: int | None) -> float | None:
    return None if x is None else round(x / 1024 ** 3, 3)


class PressureGuard:
    """Raises `exc` when memory pressure is CRITICAL on `sustain` consecutive checks (one check per
    diffusion step). Never changes a system setting; it only stops our own job."""

    def __init__(self, exc: type[Exception], sustain: int = 3):
        self.exc, self.sustain, self.count, self.max_level, self.events = exc, sustain, 0, 0, []

    def __call__(self) -> None:
        lvl = pressure_level()
        self.max_level = max(self.max_level, lvl)
        self.count = self.count + 1 if lvl >= 4 else 0
        if self.count >= self.sustain:
            raise self.exc(f"memory pressure critical for {self.count} consecutive steps; job stopped to protect the system")
