"""ugen300.ipc - Zero-copy payload channel over multiprocessing.shared_memory (V5).

Star topology: Supervisor <-> NPU worker <-> STT process. Large payloads (audio,
images, STT hidden states) cross processes as small JSON descriptors over the existing
JSON-lines pipes; the bytes themselves live once in a pre-allocated shared arena.

Ownership rule (single release point): the supervisor is the sole coordinator of all
traffic, so it always releases a descriptor once its last reader has consumed it;
children only ever get()/never release(). On worker or STT respawn the supervisor
frees the whole arena (free_all) — a dead child can no longer hold a reader.

Windows lifecycle: the supervisor creates the named mapping and holds the handle for
its whole life; children attach by name (SharedMemory(name=...), create=False) and only
close(). If multiprocessing.shared_memory is unavailable, creation fails, or the arena
is full past the wait budget, every call site transparently falls back to base64.
`UGEN_IPC_SHM=0` disables the arena entirely.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Optional

ALIGN = 4096  # block size granularity: sizes cluster per payload type, keeps the free list tidy


class ArenaFull(RuntimeError):
    """No free block of the requested size after the wait budget — caller falls back to base64."""


def _shm_class():
    try:
        from multiprocessing import shared_memory
        return shared_memory.SharedMemory
    except Exception:  # noqa: BLE001 — pragma: no cover (shared_memory exists on all supported Pythons)
        return None


def _as_flat_view(data) -> memoryview:
    """Flatten any buffer-supporting object to a 1-D bytes view (Z1, PERF_PLAN).

    The arena buffer is 1-D: without this, put(memoryview(ndarray)) raised
    `ValueError: memoryview assignment: lvalue and rvalue have different structures`.
    C-contiguous arrays flatten without a copy; bytes/bytearray pass through unchanged.
    """
    mv = memoryview(data)  # TypeError with a clear message below if unsupported
    if mv.format == "B" and mv.ndim == 1:
        return mv
    try:
        return mv.cast("B")
    except (TypeError, ValueError):
        raise TypeError(
            f"arena payload must be a C-contiguous buffer or bytes, got {type(data).__name__}; "
            "use np.ascontiguousarray(...) or .tobytes()") from None


class PayloadArena:
    """Pre-allocated shared arena with a first-fit, adjacent-merging slab allocator."""

    def __init__(self, size_mb: float = 96.0, name: Optional[str] = None, create: bool = True,
                 wait_s: float = 5.0) -> None:
        cls = _shm_class()
        if cls is None:
            raise RuntimeError("multiprocessing.shared_memory unavailable")
        self.wait_s = float(wait_s)
        self._is_creator = bool(create)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._free: list[tuple[int, int]] = []
        self._live: dict[int, tuple[int, int]] = {}  # offset -> (nbytes, gen)
        self._gen = 0
        self.stats = {"puts": 0, "put_mb": 0.0, "gets": 0, "releases": 0, "full_waits": 0, "fallbacks": 0}
        if create:
            self._shm = cls(create=True, size=int(size_mb * 1024 * 1024), name=name)
            self._buf = memoryview(self._shm.buf)
            self._free = [(0, self._shm.size)]
        else:
            # attach: size is taken from the existing mapping (creator keeps it alive)
            self._shm = cls(create=False, name=name)  # type: ignore[assignment]
            self._buf = memoryview(self._shm.buf)
            # POSIX resource_tracker: the SharedMemory constructor REGISTERs the
            # segment with *this process's* tracker daemon. If this (attaching)
            # process later dies — e.g. a worker killed during a model swap — that
            # daemon shm_unlink()s the segment out from under the still-alive
            # creator (observed on Linux 2027-01-01: /dev/shm/psm_* vanished on
            # worker death, the next worker's attach failed with FileNotFoundError
            # and every image request fell back to an empty base64 decode).
            # An attacher must not hold a cleanup claim on someone else's segment,
            # so we unregister immediately; the creator keeps its own registration
            # and the segment is still cleaned up when the creator dies.
            if os.name != "nt":
                try:
                    from multiprocessing import resource_tracker
                    resource_tracker.unregister(
                        getattr(self._shm, "_name", None) or self._shm.name,
                        "shared_memory")
                except Exception:  # noqa: BLE001
                    pass
        self.name = self._shm.name
        self.size = self._shm.size

    # -- allocation ----------------------------------------------------------
    def put(self, data) -> dict:
        """Copy a buffer (bytes, bytearray, memoryview, ndarray...) into the arena; return a descriptor."""
        if not getattr(self, "_is_creator", False):
            # Attached (non-creator) arenas have no cross-process allocator lock — fail fast
            # instead of waiting wait_s (5 s) on an empty _free list!
            with self._lock:
                self.stats["fallbacks"] += 1
            raise ArenaFull("cannot allocate in an attached (read-only) arena")
        mv = _as_flat_view(data)
        n = mv.nbytes
        need = max(ALIGN, ((n + ALIGN - 1) // ALIGN) * ALIGN)
        if need > self.size:
            with self._lock:
                self.stats["fallbacks"] += 1
            raise ArenaFull(f"payload too large for arena: need {need} bytes > size {self.size}")
        deadline = time.monotonic() + self.wait_s
        with self._cond:
            off = self._first_fit(need)
            while off is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.stats["fallbacks"] += 1
                    raise ArenaFull(f"arena full: need {need} bytes, largest free block "
                                    f"{max((s for _, s in self._free), default=0)}")
                self.stats["full_waits"] += 1
                self._cond.wait(timeout=remaining)
                off = self._first_fit(need)
            self._free.remove((off, need))
            gen = self._gen
            self._live[off] = (n, gen)
            self.stats["puts"] += 1
            self.stats["put_mb"] = round(self.stats["put_mb"] + n / 1048576.0, 3)
        try:
            self._buf[off:off + n] = mv
        except Exception:
            # R-14: roll back the slab allocation if the buffer copy fails
            with self._cond:
                if self._live.get(off) == (n, gen):
                    self._live.pop(off, None)
                    self._free.append((off, need))
                    self._merge_free()
                    self._cond.notify_all()
            raise
        return {"shm": self.name, "off": off, "n": n, "gen": gen}

    def get(self, desc: dict) -> memoryview:
        """Zero-copy read view of a descriptor's bytes (call .copy()/bytes() to own them)."""
        off, n = int(desc["off"]), int(desc["n"])
        if off < 0 or n < 0 or off + n > self.size:
            raise ValueError(f"arena descriptor out of bounds: off={off} n={n} size={self.size}")
        with self._lock:
            if self._is_creator:
                live = self._live.get(off)
                if live is None or live[0] != n or (desc.get("gen") is not None and live[1] != desc.get("gen")):
                    raise RuntimeError(f"stale or invalid arena descriptor: off={off} n={n} gen={desc.get('gen')}")
            self.stats["gets"] += 1
        return self._buf[off:off + n]

    def get_array(self, desc: dict, dtype, shape=None):
        """Zero-copy ndarray view of a descriptor (Z1). The view is INVALID after release().

        Only for consumers that finish reading before the supervisor releases the block —
        this is already the call order everywhere in the server.
        """
        import numpy as np

        arr = np.frombuffer(self.get(desc), dtype=np.dtype(dtype))
        return arr.reshape(shape) if shape is not None else arr

    def put_array(self, arr) -> dict:
        """Convenience alias: put() flattens C-contiguous arrays without an intermediate copy."""
        return self.put(arr)

    def release(self, desc: dict) -> None:
        off, n = int(desc["off"]), int(desc["n"])
        gen = desc.get("gen")
        need = max(ALIGN, ((n + ALIGN - 1) // ALIGN) * ALIGN)
        with self._cond:
            entry = self._live.get(off)
            if entry is None:
                return  # already released or invalidated by free_all()
            live_n, live_gen = entry
            if (gen is not None and gen != live_gen) or live_n != n:
                return  # stale descriptor from before free_all()
            del self._live[off]
            self._free.append((off, need))
            self._merge_free()
            self.stats["releases"] += 1
            self._cond.notify_all()

    def free_all(self) -> None:
        with self._cond:
            self._gen += 1
            self._live.clear()
            self._free = [(0, self.size)]
            self._cond.notify_all()

    def stats_snapshot(self) -> dict:
        with self._lock:
            s = dict(self.stats)
            s["live_blocks"] = len(self._live)
            s["live_mb"] = round(sum(n for n, _ in self._live.values()) / 1048576.0, 3)
            return s

    # -- internals -----------------------------------------------------------
    def _first_fit(self, need: int) -> Optional[int]:
        for i, (off, size) in enumerate(self._free):
            if size >= need:
                if size > need:
                    self._free[i] = (off, need)
                    self._free.insert(i + 1, (off + need, size - need))
                return off
        return None

    def _merge_free(self) -> None:
        merged: list[tuple[int, int]] = []
        for off, size in sorted(self._free):
            if merged and merged[-1][0] + merged[-1][1] == off:
                merged[-1] = (merged[-1][0], merged[-1][1] + size)
            else:
                merged.append((off, size))
        self._free = merged

    def close(self) -> None:
        buf = getattr(self, "_buf", None)
        if buf is not None:
            try:
                buf.release()
            except Exception:  # noqa: BLE001
                pass
            self._buf = None
        shm = getattr(self, "_shm", None)
        if shm is not None:
            try:
                shm.close()
            except Exception:  # noqa: BLE001
                pass
            if getattr(self, "_is_creator", False):
                try:
                    shm.unlink()
                except Exception:  # noqa: BLE001
                    pass
            self._shm = None


def make_arena(size_mb: float = 96.0, wait_s: float = 5.0) -> Optional[PayloadArena]:
    """Supervisor-side arena factory: None (with a warning-free fallback) when disabled."""
    if os.environ.get("UGEN_IPC_SHM", "1") == "0":
        return None
    try:
        return PayloadArena(size_mb=size_mb, wait_s=wait_s)
    except Exception as e:  # noqa: BLE001 — any failure means "no zero-copy today"
        print(f"[ugen300] shared-memory arena unavailable ({type(e).__name__}: {e}); "
              "payloads fall back to base64", flush=True)
        return None


def attach_arena(name: str) -> Optional[PayloadArena]:
    """Child-side attach: returns None if the mapping is gone (caller falls back)."""
    try:
        return PayloadArena(name=name, create=False)
    except Exception:  # noqa: BLE001
        return None
