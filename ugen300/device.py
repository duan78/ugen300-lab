"""ugen300.device - Singleton VDevice, cross-platform lock, live SoC telemetry & OOM guard.

Encodes all USB stability rules learned on Hailo-10H / HailoRT 5.5.0:
  - One host process owns the dongle (bench/.LOCK via msvcrt or fcntl).
  - Always use VDeviceParams.default() (ROUND_ROBIN scheduling).
  - Only retry transient USB/enumeration errors (fail fast on DLL/driver mismatches).
  - Pin HailoRT objects in _KEEP so Python GC never collects them mid-run.
  - Exit via os._exit() (exit_now) to skip HailoRT destructors that can wedge USB.
  - Support MOCKUGEN=1 for hardware-free CI and local development.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("HAILO_REQUEST_TIMEOUT_SECONDS", "120")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOCK_PATH = ROOT / "bench" / ".LOCK"

# DRAM footprint calibration (Hailo-10H, HailoRT 5.5.0, measured on module):
#   - Idle baseline: 351-511 MB used / 7408 MB total (M5 recalibration 2026-12-31: the earlier
#     282 MB estimate underestimated; kv_transfer_probe.json measured idle_ram_used_mb=511.0).
#   - optimize_memory_on_device=True (host-side tokenization) ≈ HEF size + ~30 MB:
#     Llama3.2-1B (1402 MB HEF) -> ~1405 MB used; Qwen3-4B (5656 MB HEF) -> ~5631 MB used.
#   - optimize_memory_on_device=False adds ~420-580 MB of device-side buffers.
#   - Resident KV contexts add the fixed-size whole-cache blob on top: 50.73 MB (Llama3.2-1B),
#     ~140 MB (Qwen2.5-1.5B), ~180 MB (Llama3.2-3B) — accounted via note_kv_context_mb().
# We intentionally stay conservative: the OOM guard may refuse borderline combos, never allow one
# that would OOM the SoC (an OOM can wedge the USB module, not just raise).
HEF_DRAM_MULTIPLIER = 1.0
HEF_DRAM_OVERHEAD_OPT_MB = 30.0   # optimize_memory_on_device=True
HEF_DRAM_OVERHEAD_STD_MB = 480.0  # optimize_memory_on_device=False (Llama +422, Qwen3-4B +580)
DRAM_SAFETY_MARGIN_MB = 128.0
IDLE_RESERVED_DRAM_MB = 512.0  # measured idle ceiling (see above)

_TRANSIENT_ERRORS = (
    "OUT_OF_PHYSICAL_DEVICES",
    "not enough free devices",
    "HAILO_TIMEOUT",
    "Received a timeout",
    "LIBUSB_FAILURE",
    "LIBUSB_ERROR_ACCESS",
    "LIBUSB_ERROR_IO",
    "LIBUSB_ERROR_NO_DEVICE",
    "LIBUSB_ERROR_PIPE",
    "LIBUSB_ERROR_BUSY",
    "LIBUSB_ERROR_TIMEOUT",
    "HAILO_DRIVER_OPERATION_FAILED",
    "COMMUNICATION_CLOSED",
    "HailoCommunicationClosedException",
    "Communication closed",
)


# 8-C12: HailoRT status codes after which the NPU worker must be respawned (engine/device unusable):
# 4 NOT_IMPLEMENTED, 6 INVALID_OPERATION (kills the LLM object), 69/70/72 *_NOT_ACTIVATED,
# 73 DEVICE_IN_USE, 83/84 (firmware/auto-destruct). Single source of truth, read by
# server._is_hailo_fatal; HailoRT 5.5.0's Python binding exposes no status enum to name them from.
HAILO_RESPAWN_CODES = frozenset({4, 6, 69, 70, 72, 73, 83, 84})


def is_mock() -> bool:
    return os.environ.get("MOCKUGEN", "0") == "1"


def is_transient_error(exc: BaseException) -> bool:
    sc = getattr(exc, "status_code", None)
    if isinstance(sc, int) and sc in (73, 77, 96, 97):
        return True
    msg = f"{type(exc).__name__}: {exc}"
    return any(tok in msg for tok in _TRANSIENT_ERRORS)


@dataclass
class Telemetry:
    ram_used_mb: float = 0.0
    ram_total_mb: float = 7408.2
    nnc_util_pct: float = 0.0
    cpu_util_pct: float = 0.0
    temp_ts0_c: Optional[float] = None
    temp_ts1_c: Optional[float] = None
    nnc_mhz: Optional[int] = None
    mock: bool = False
    ctrl_available: bool = True

    @property
    def ram_free_mb(self) -> float:
        return max(0.0, self.ram_total_mb - self.ram_used_mb)

    @property
    def temp_max_c(self) -> Optional[float]:
        vals = [v for v in (self.temp_ts0_c, self.temp_ts1_c) if v is not None]
        return max(vals) if vals else None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["ram_free_mb"] = round(self.ram_free_mb, 1)
        d["temp_max_c"] = self.temp_max_c
        return d


class UGenDevice:
    """Managed Hailo-10H USB VDevice with telemetry, OOM guard and safe teardown."""

    def __init__(
        self,
        lock_path: Optional[Path] = None,
        retries: int = 30,
        delay: float = 2.0,
        mock: Optional[bool] = None,
    ) -> None:
        self.mock = is_mock() if mock is None else mock
        self.lock_path = Path(lock_path) if lock_path else DEFAULT_LOCK_PATH
        self._lock_fh = None
        self._keep: list[Any] = []
        self._vdevice = None
        self._ctrl = None
        self._hef_reserved_mb = 0.0
        self._kv_reserved_mb = 0.0
        self._reserved_dram_mb = IDLE_RESERVED_DRAM_MB  # software fallback when _ctrl is unavailable
        self._retries = retries
        self._delay = delay

    def _recompute_reserved_dram_mb(self) -> None:
        self._reserved_dram_mb = IDLE_RESERVED_DRAM_MB + self._hef_reserved_mb + self._kv_reserved_mb

    def acquire_lock(self, timeout_s: Optional[float] = None) -> None:
        if self.mock or self._lock_fh is not None or os.environ.get("UGEN_NO_LOCK") == "1":
            return
        if timeout_s is None:
            timeout_s = float(os.environ.get("UGEN_LOCK_TIMEOUT", "900"))
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.lock_path, "a+")
        t0 = time.time()
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.time() - t0 > timeout_s:
                    fh.close()
                    raise RuntimeError(f"UGen300 busy: lock {self.lock_path} held by another process")
                time.sleep(1.0)
        self._lock_fh = fh
        self._keep.append(fh)

    def open(self) -> Any:
        if self._vdevice is not None:
            return self._vdevice
        if self.mock:
            self._vdevice = object()
            return self._vdevice

        self.acquire_lock()
        from hailo_platform import VDevice
        from hailo_platform.pyhailort import _pyhailort

        params = _pyhailort.VDeviceParams.default()
        group_id = os.environ.get("UGEN_GROUP_ID")
        if group_id:
            params.group_id = group_id
        last_err: Optional[Exception] = None
        for i in range(self._retries):
            try:
                self._vdevice = VDevice(params)
                self._keep.append(self._vdevice)
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                if not is_transient_error(e):
                    raise RuntimeError(f"Non-transient UGen300 open error: {e}") from e
                # stdout carries the JSON-lines IPC protocol in worker mode: log to stderr
                print(f"[ugen300] VDevice not ready ({i + 1}/{self._retries}): {e}", file=sys.stderr, flush=True)
                time.sleep(self._delay)
        if self._vdevice is None:
            raise RuntimeError(f"Failed to open UGen300 VDevice: {last_err}") from last_err

        try:
            devs = self._vdevice.get_physical_devices()
            self._keep.append(devs)
            if devs:
                self._ctrl = devs[0].control
                self._keep.append(self._ctrl)
        except Exception:  # noqa: BLE001
            self._ctrl = None
        return self._vdevice

    @property
    def vdevice(self) -> Any:
        return self.open()

    def keep(self, *objs: Any) -> None:
        self._keep.extend(objs)

    def note_loaded_hef(self, hef_path: Path | str, optimize_memory: bool = True) -> None:
        """Track software DRAM reservation as fallback when hardware ctrl is unavailable."""
        self._hef_reserved_mb += self.estimate_hef_dram_mb(hef_path, optimize_memory=optimize_memory)
        self._recompute_reserved_dram_mb()

    def note_kv_context_mb(self, size_mb: float) -> None:
        """Account a resident KV context blob (fixed-size whole-cache, lives in SoC DRAM)."""
        self._kv_reserved_mb += max(0.0, float(size_mb))
        self._recompute_reserved_dram_mb()

    def release_kv_context_mb(self, size_mb: float) -> None:
        """Mirror note_kv_context_mb() after clear_context(): never drops below the idle base."""
        self._kv_reserved_mb = max(0.0, self._kv_reserved_mb - max(0.0, float(size_mb)))
        self._recompute_reserved_dram_mb()

    def telemetry(self, sampling_period_ms: int = 50) -> Telemetry:
        if self.mock:
            # mock follows the software reservation so the OOM guard is exercisable without HW
            return Telemetry(
                ram_used_mb=round(self._reserved_dram_mb, 1),
                ram_total_mb=7408.2,
                nnc_util_pct=0.0,
                cpu_util_pct=0.0,
                temp_ts0_c=31.0,
                temp_ts1_c=31.2,
                nnc_mhz=600,
                mock=True,
                ctrl_available=True,
            )
        if self._vdevice is None:
            self.open()
        t = Telemetry(ctrl_available=self._ctrl is not None)
        ctrl = self._ctrl
        if ctrl is None:
            t.ram_used_mb = round(self._reserved_dram_mb, 1)
            return t
        try:
            st = ctrl.query_performance_stats(sampling_period_ms)
            t.ram_used_mb = round(st.ram_size_used / 1024.0, 1)
            t.ram_total_mb = round(st.ram_size_total / 1024.0, 1)
            t.nnc_util_pct = round(float(st.nnc_utilization), 1)
            t.cpu_util_pct = round(float(st.cpu_utilization), 1)
        except Exception:  # noqa: BLE001
            t.ctrl_available = False
            t.ram_used_mb = round(self._reserved_dram_mb, 1)
        try:
            temp = ctrl.get_chip_temperature()
            t.temp_ts0_c = round(float(temp.ts0_temperature), 1)
            t.temp_ts1_c = round(float(temp.ts1_temperature), 1)
        except Exception:  # noqa: BLE001
            pass
        try:
            from hailo_platform.pyhailort import _pyhailort
            t.nnc_mhz = int(ctrl.get_current_clock_frequency(_pyhailort.ClockDomain.NNC))
        except Exception:  # noqa: BLE001
            pass
        return t

    def estimate_hef_dram_mb(self, hef_path: Path | str, multiplier: float = HEF_DRAM_MULTIPLIER,
                             optimize_memory: bool = True) -> float:
        p = Path(hef_path)
        if not p.exists():
            return 0.0
        hef_mb = p.stat().st_size / (1024.0 * 1024.0)
        overhead = HEF_DRAM_OVERHEAD_OPT_MB if optimize_memory else HEF_DRAM_OVERHEAD_STD_MB
        return round(hef_mb * multiplier + overhead, 1)

    def free_dram_mb(self) -> float:
        """Fast SoC free DRAM query for OOM guard (skips temp/clock RPCs and 50 ms sampling sleep)."""
        if self.mock:
            return max(0.0, 7408.2 - self._reserved_dram_mb)
        if self._vdevice is None:
            self.open()
        ctrl = self._ctrl
        if ctrl is None:
            return max(0.0, 7408.2 - self._reserved_dram_mb)
        try:
            st = ctrl.query_performance_stats(1)
            return max(0.0, (st.ram_size_total - st.ram_size_used) / 1024.0)
        except Exception:  # noqa: BLE001
            return max(0.0, 7408.2 - self._reserved_dram_mb)

    def can_fit(self, hef_path: Path | str, margin_mb: float = DRAM_SAFETY_MARGIN_MB,
                optimize_memory: bool = True) -> tuple[bool, float, float]:
        """Check whether a HEF fits safely in remaining SoC DRAM."""
        needed = self.estimate_hef_dram_mb(hef_path, optimize_memory=optimize_memory)
        free = self.free_dram_mb()
        return (needed + margin_mb <= free), needed, free

    def check_oom_guard(self, hef_path: Path | str, margin_mb: float = DRAM_SAFETY_MARGIN_MB,
                        optimize_memory: bool = True) -> None:
        fits, needed, free = self.can_fit(hef_path, margin_mb=margin_mb, optimize_memory=optimize_memory)
        if not fits:
            raise MemoryError(
                f"UGen300 OOM guard: {Path(hef_path).name} needs ~{needed:.0f} MB "
                f"(+{margin_mb:.0f} MB margin), but only {free:.0f} MB SoC DRAM is free."
            )

    def set_nnc_clock_mhz(self, mhz: int) -> bool:
        """Set Hailo-10H NNC clock frequency (supported: 300, 450, 600 MHz)."""
        if self.mock:
            return mhz in (300, 450, 600)
        if self._ctrl is None:
            self.open()
        if self._ctrl is None:
            return False
        from hailo_platform.pyhailort import _pyhailort
        supported = self._ctrl.get_supported_clock_frequencies(_pyhailort.ClockDomain.NNC)
        if mhz not in supported:
            raise ValueError(f"Unsupported NNC clock {mhz} MHz; supported={supported}")
        self._ctrl.set_nominal_clock_frequency(_pyhailort.ClockDomain.NNC, mhz)
        return True

    def list_models(self, models_dir: Optional[Path] = None) -> dict[str, list[dict[str, Any]]]:
        """Discover available .hef models under models/ and custom_models/_downloads/**/build/."""
        base = Path(models_dir) if models_dir else (ROOT / "models")
        catalog: dict[str, list[dict[str, Any]]] = {"llm": [], "vlm": [], "stt": [], "vision": [], "other": []}
        paths: list[Path] = []
        if base.exists():
            paths.extend(sorted(base.rglob("*.hef")))
        if models_dir is None:
            custom_dl = ROOT / "custom_models" / "_downloads"
            if custom_dl.exists():
                paths.extend(sorted(custom_dl.rglob("build/*.hef")))
        for p in paths:
            rel = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
            sz_mb = round(p.stat().st_size / 1e6, 1)
            stem_l = p.stem.lower()
            if "whisper" in stem_l or "parakeet" in stem_l or "fluid" in stem_l or "wtsm_" in stem_l or "wturbo_" in stem_l:
                kind = "stt"
            elif "-vl" in stem_l or "vlm" in stem_l:
                kind = "vlm"
            elif any(k in stem_l for k in ("qwen", "llama", "gemma", "deepseek", "mistral", "smollm")):
                kind = "llm"
            elif "vision" in p.parts or "zoo_bench" in p.parts:
                kind = "vision"
            else:
                kind = "other"
            catalog[kind].append({"name": p.stem, "filename": p.name, "path": rel, "size_mb": sz_mb})
        return catalog


_DEFAULT_DEVICE: Optional[UGenDevice] = None


def get_device(**kwargs: Any) -> UGenDevice:
    global _DEFAULT_DEVICE
    if _DEFAULT_DEVICE is None:
        _DEFAULT_DEVICE = UGenDevice(**kwargs)
    return _DEFAULT_DEVICE


def exit_now(code: int = 0) -> None:
    """Terminate process immediately without invoking HailoRT USB destructors."""
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass
    os._exit(code)
