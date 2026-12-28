"""NEXUS v32.0 AETHER — Production Universal FastAPI Server.

OpenAI- and Anthropic-compatible inference server with true token-by-token async
streaming, tool calling, Prometheus `/metrics`, Bearer auth, `X-Request-Id`,
and live Nexter/Mesh telemetry:
  - GET  /health
  - GET  /metrics                 (Prometheus text/plain; version=0.0.4)
  - GET  /v1/models
  - GET  /v1/nexus/stats
  - POST /v1/chat/completions     (tools, tool_choice, response_format, stop, top_p, seed, stream_options)
  - POST /v1/messages             (Anthropic tools/tool_use + SSE `event: ping` keepalive)
  - POST /v1/images/generations   (dispatches to attached diffusion backend, else 501)
  - POST /v1/audio/transcriptions (dispatches to attached audio backend, else 501)
"""

from __future__ import annotations

import asyncio
import hmac
import importlib.util
import inspect
import json
import os
import threading
import time
import uuid
import zlib
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, AsyncIterator, Sequence

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from .._version import CODENAME, VERSION_LABEL, __version__
from ..native_ffi import isa_name, native_available

try:
    import torch as _torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    _torch = None  # type: ignore[assignment]

_THRASH_STATE_MAP = {
    "NORMAL": 0,
    "SUSPECT": 1,
    "BYPASS_RAW": 2,
}

_FIDELITY_MODE_MAP = {
    "QUANTIZED_FAST": 0,
    "BOUNDED_CERTIFIED": 1,
    "LOSSLESS_BIT_EXACT": 2,
}


def _prom_escape(value: str) -> str:
    return str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _empty_device_caches() -> None:
    if _torch is None:
        return
    try:
        if _torch.cuda.is_available():
            _torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        mps_mod = getattr(_torch, "mps", None)
        if mps_mod is not None and hasattr(mps_mod, "empty_cache"):
            mps_be = getattr(_torch.backends, "mps", None)
            if mps_be is not None and mps_be.is_available():
                mps_mod.empty_cache()
    except Exception:
        pass
    try:
        xpu_mod = getattr(_torch, "xpu", None)
        if xpu_mod is not None and hasattr(xpu_mod, "is_available") and xpu_mod.is_available():
            xpu_mod.empty_cache()
    except Exception:
        pass


class ModelNotFoundError(KeyError):
    """Raised when an explicit model ID is not registered in NexusModelPool."""


class PoolExhaustedError(TimeoutError):
    """Raised when NexusModelPool cannot free capacity within wait_timeout_s."""


@dataclass
class ModelSpec:
    """Declarative specification for a model managed by `NexusModelPool`."""

    id: str
    modality: str = "llm"
    source: Any = None
    aliases: tuple[str, ...] = ()
    est_ram_bytes: int = 0
    est_vram_bytes: int = 0
    precision: str = "auto"
    kv_mode: str = "fwht_q4"
    quality: str = "auto"
    pinned: bool = False
    max_concurrency: int = 4
    lazy_load: bool = True
    tier_hint: str = "auto"
    disk_context: Any = None
    ram_pages: int = 0
    weight_group: str | None = None
    shared_key: str | None = None

    def __post_init__(self) -> None:
        self.id = str(self.id).strip()
        self.modality = str(self.modality or "llm").strip().lower()
        if isinstance(self.aliases, list):
            self.aliases = tuple(str(a).strip() for a in self.aliases if str(a).strip())
        self.max_concurrency = max(1, int(self.max_concurrency))
        self.est_ram_bytes = max(0, int(self.est_ram_bytes))
        self.est_vram_bytes = max(0, int(self.est_vram_bytes))
        if self.weight_group is not None:
            self.weight_group = str(self.weight_group).strip() or None
        if self.shared_key is not None:
            self.shared_key = str(self.shared_key).strip() or None


@dataclass
class ModelSlot:
    """Live state, locks, and telemetry for one pooled model."""

    spec: ModelSpec
    handle: Any = None
    state: str = "unloaded"  # unloaded | loading | loaded | evicting
    loaded_at: float = 0.0
    last_used_ns: int = 0
    active_refs: int = 0
    counters: dict[str, int] = field(
        default_factory=lambda: {
            "chat_requests": 0,
            "messages_requests": 0,
            "image_requests": 0,
            "audio_requests": 0,
            "onnx_requests": 0,
            "tokens_generated_total": 0,
            "degeneration_events_total": 0,
        }
    )
    ttft_s: deque[float] = field(default_factory=lambda: deque(maxlen=512))
    itl_s: deque[float] = field(default_factory=lambda: deque(maxlen=2048))
    fidelity_certificate: dict[str, Any] | None = None
    kv_disk_stats: dict[str, Any] | None = None
    backend_degen_events_total: int = 0
    evictions_total: int = 0
    load_seconds: float = 0.0
    _loop_id: int = 0
    _load_lock: asyncio.Lock | None = field(default=None, repr=False)
    _exec_sem: asyncio.Semaphore | None = field(default=None, repr=False)

    def _ensure_sync_primitives(self) -> tuple[asyncio.Lock, asyncio.Semaphore]:
        lid = id(asyncio.get_running_loop())
        if self._loop_id != lid or self._load_lock is None or self._exec_sem is None:
            self._loop_id = lid
            self._load_lock = asyncio.Lock()
            self._exec_sem = asyncio.Semaphore(self.spec.max_concurrency)
        return self._load_lock, self._exec_sem


@dataclass
class ModelLease:
    slot: ModelSlot
    handle: Any


class OnnxSessionWrapper:
    """Lazy onnxruntime wrapper exposing .infer()/.run()/.close()/.stats() for ModelPool."""

    def __init__(self, model_path: str | os.PathLike[str], *, providers: Sequence[str] | None = None) -> None:
        import numpy as _np
        import onnxruntime as _ort  # type: ignore[import-not-found]

        self._np = _np
        self.model_path = str(model_path)
        avail = list(_ort.get_available_providers()) if hasattr(_ort, "get_available_providers") else ["CPUExecutionProvider"]
        use_providers = [p for p in (providers or avail) if p in avail] or ["CPUExecutionProvider"]
        self.providers = use_providers
        self._session = _ort.InferenceSession(self.model_path, providers=use_providers)
        self._input_meta = {inp.name: inp for inp in self._session.get_inputs()}
        self._calls = 0

    def _coerce_input(self, name: str, val: Any) -> Any:
        np = self._np
        if isinstance(val, np.ndarray):
            return val
        meta = self._input_meta.get(name)
        type_str = str(getattr(meta, "type", ""))
        if "int64" in type_str:
            return np.asarray(val, dtype=np.int64)
        if "int32" in type_str:
            return np.asarray(val, dtype=np.int32)
        if "float16" in type_str:
            return np.asarray(val, dtype=np.float16)
        if "bool" in type_str:
            return np.asarray(val, dtype=np.bool_)
        return np.asarray(val, dtype=np.float32)

    def infer(
        self,
        inputs: dict[str, Any],
        *,
        output_names: Sequence[str] | None = None,
        providers: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        del providers
        feed = {str(k): self._coerce_input(str(k), v) for k, v in inputs.items()}
        out_names = list(output_names) if output_names is not None else [o.name for o in self._session.get_outputs()]
        outs = self._session.run(out_names, feed)
        self._calls += 1
        return {n: v for n, v in zip(out_names, outs)}

    def run(self, output_names: Sequence[str] | None, inputs: dict[str, Any]) -> list[Any]:
        feed = {str(k): self._coerce_input(str(k), v) for k, v in inputs.items()}
        self._calls += 1
        return self._session.run(list(output_names) if output_names is not None else None, feed)

    def stats(self) -> dict[str, Any]:
        return {"model_path": self.model_path, "providers": list(self.providers), "calls": self._calls}

    def close(self) -> None:
        self._session = None


class DynamicBatcher:
    """Opt-in request coalescer (`max_batch_size=1` bypasses queuing with zero overhead)."""

    def __init__(
        self,
        batch_fn: Any,
        *,
        max_batch_size: int = 1,
        max_wait_ms: float = 5.0,
    ) -> None:
        self.batch_fn = batch_fn
        self.max_batch_size = max(1, int(max_batch_size))
        self.max_wait_s = max(0.0, float(max_wait_ms) / 1000.0)
        self._queue: deque[tuple[Any, asyncio.Future[Any]]] = deque()
        self._flush_task: asyncio.Task[None] | None = None

    async def _call_batch(self, items: list[Any]) -> list[Any]:
        if inspect.iscoroutinefunction(self.batch_fn):
            res = await self.batch_fn(items)
        else:
            res = await asyncio.to_thread(self.batch_fn, items)
        if inspect.isawaitable(res):
            res = await res
        return list(res)

    async def _drain_after_wait(self) -> None:
        try:
            if self.max_wait_s > 0.0 and len(self._queue) < self.max_batch_size:
                await asyncio.sleep(self.max_wait_s)
            while self._queue:
                batch: list[tuple[Any, asyncio.Future[Any]]] = []
                while self._queue and len(batch) < self.max_batch_size:
                    batch.append(self._queue.popleft())
                items = [x for x, _ in batch]
                try:
                    results = await self._call_batch(items)
                    if len(results) != len(batch):
                        raise RuntimeError(f"DynamicBatcher expected {len(batch)} results, got {len(results)}")
                    for (_, fut), val in zip(batch, results):
                        if not fut.done():
                            fut.set_result(val)
                except Exception as exc:
                    for _, fut in batch:
                        if not fut.done():
                            fut.set_exception(exc)
        finally:
            self._flush_task = None
            if self._queue:
                self._flush_task = asyncio.get_running_loop().create_task(self._drain_after_wait())

    async def submit(self, item: Any) -> Any:
        if self.max_batch_size <= 1:
            return (await self._call_batch([item]))[0]
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        self._queue.append((item, fut))
        if len(self._queue) >= self.max_batch_size:
            batch = [self._queue.popleft() for _ in range(self.max_batch_size)]
            try:
                results = await self._call_batch([x for x, _ in batch])
                if len(results) != len(batch):
                    raise RuntimeError(f"DynamicBatcher expected {len(batch)} results, got {len(results)}")
                for (_, f), val in zip(batch, results):
                    if not f.done():
                        f.set_result(val)
            except Exception as exc:
                for _, f in batch:
                    if not f.done():
                        f.set_exception(exc)
        elif self._flush_task is None or self._flush_task.done():
            self._flush_task = loop.create_task(self._drain_after_wait())
        return await fut


def _instantiate_model_spec(spec: ModelSpec) -> Any:
    """Materialize a backend handle from `ModelSpec.source` (path, callable, or live object)."""
    src = spec.source
    if src is None:
        return None
    if isinstance(src, (str, os.PathLike)):
        p = Path(src)
        if p.suffix.lower() == ".onnx":
            return OnnxSessionWrapper(p)
        if spec.modality in ("llm", "text") and p.suffix.lower() in (".gguf", ".safetensors"):
            from ..engine import NexusEngine

            return NexusEngine.from_path(
                p,
                precision=spec.precision,
                kv_mode=spec.kv_mode,
                quality=spec.quality,
                disk_context=spec.disk_context,
                ram_pages=spec.ram_pages,
            )
        from ..accelerate import accelerate

        return accelerate(
            p,
            mode=spec.modality if spec.modality not in ("llm", "text") else "auto",
            precision=spec.precision,
            kv_mode=spec.kv_mode,
            quality=spec.quality,
            disk_context=spec.disk_context,
            ram_pages=spec.ram_pages,
        )
    if callable(src) and not any(
        hasattr(src, attr) for attr in ("generate_chat", "generate_stream", "generate_images", "transcribe")
    ):
        sig = inspect.signature(src)
        if len(sig.parameters) == 0:
            return src()
    return src


def _extract_handle_telemetry(handle: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "spec_acceptance_ratio": 0.0,
        "kv_memory_bytes": 0,
        "nxar_vault_bytes": 0,
        "thrash_guard_state": "NORMAL",
        "fidelity_mode": "QUANTIZED_FAST",
        "fidelity_certificate": None,
        "kv_disk": None,
        "kv_crc32_failures_total": 0,
        "backend_degen_events": 0,
        "nan_inf_logits_total": 0,
    }
    if handle is None or not hasattr(handle, "stats") or not callable(handle.stats):
        return out
    try:
        bs = handle.stats()
    except Exception:
        return out
    if not isinstance(bs, dict):
        return out
    out["spec_acceptance_ratio"] = float(bs.get("spec_acceptance_ratio", bs.get("acceptance_rate", 0.0)))
    out["kv_memory_bytes"] = int(bs.get("kv_memory_bytes", 0))
    out["nxar_vault_bytes"] = int(bs.get("nxar_vault_bytes", 0))
    out["thrash_guard_state"] = str(bs.get("thrash_guard_state", "NORMAL"))
    fc = bs.get("fidelity_certificate")
    if isinstance(fc, dict):
        out["fidelity_certificate"] = fc
        out["fidelity_mode"] = str(fc.get("mode", "QUANTIZED_FAST"))
    elif "fidelity_mode" in bs:
        out["fidelity_mode"] = str(bs.get("fidelity_mode", "QUANTIZED_FAST"))
    kvd = bs.get("kv_disk")
    if isinstance(kvd, dict):
        out["kv_disk"] = kvd
        out["kv_crc32_failures_total"] = int(
            kvd.get("crc32_failures_total", kvd.get("kv_crc32_failures", 0))
        )
    else:
        out["kv_crc32_failures_total"] = int(
            bs.get("kv_crc32_failures_total", bs.get("kv_crc32_failures", 0))
        )
    dg = bs.get("degeneration_guard")
    if not isinstance(dg, dict):
        dg = bs.get("guard")
    if isinstance(dg, dict):
        out["backend_degen_events"] = int(dg.get("events_total", dg.get("degeneration_events", 0)))
        out["nan_inf_logits_total"] = int(dg.get("nan_inf_logits_total", dg.get("nan_inf_events", 0)))
    else:
        out["backend_degen_events"] = int(bs.get("degeneration_events_total", bs.get("degeneration_events", 0)))
        out["nan_inf_logits_total"] = int(bs.get("nan_inf_logits_total", bs.get("nan_inf_events", 0)))
    return out


class NexusModelPool:
    """Bounded-memory multi-model pool with singleflight load, LRU eviction, and active-ref pinning."""

    def __init__(
        self,
        specs: Sequence[ModelSpec] = (),
        *,
        max_ram_bytes: int = 0,
        max_vram_bytes: int = 0,
        max_loaded: int = 0,
        default_model: str | None = None,
        eviction_policy: str = "lru",
        wait_timeout_s: float = 30.0,
    ) -> None:
        self.max_ram_bytes = max(0, int(max_ram_bytes))
        self.max_vram_bytes = max(0, int(max_vram_bytes))
        self.max_loaded = max(0, int(max_loaded))
        self.default_model = default_model
        self.eviction_policy = str(eviction_policy or "lru").strip().lower()
        self.wait_timeout_s = max(0.01, float(wait_timeout_s))
        self._slots: dict[str, ModelSlot] = {}
        self._aliases: dict[str, str] = {}
        self._loop_id: int = 0
        self._meta_lock: asyncio.Lock | None = None
        self._cond: asyncio.Condition | None = None
        self._rr_cursor: int = 0
        self._prefetch_tasks: dict[str, asyncio.Task[Any]] = {}

        for sp in specs:
            self.register(sp)

    def _ensure_cond(self) -> tuple[asyncio.Lock, asyncio.Condition]:
        lid = id(asyncio.get_running_loop())
        if self._loop_id != lid or self._meta_lock is None or self._cond is None:
            self._loop_id = lid
            self._meta_lock = asyncio.Lock()
            self._cond = asyncio.Condition(self._meta_lock)
        return self._meta_lock, self._cond

    def register(self, spec: ModelSpec) -> ModelSlot:
        slot = ModelSlot(spec=spec)
        self._slots[spec.id] = slot
        for alias in spec.aliases:
            self._aliases[alias] = spec.id
        if self.default_model is None:
            self.default_model = spec.id
        # If caller supplied a pre-instantiated live object (not path/factory), mark loaded when non-lazy.
        if (
            not spec.lazy_load
            and spec.source is not None
            and not isinstance(spec.source, (str, os.PathLike))
            and not (
                callable(spec.source)
                and not any(
                    hasattr(spec.source, attr)
                    for attr in ("generate_chat", "generate_stream", "generate_images", "transcribe")
                )
            )
        ):
            slot.handle = spec.source
            slot.state = "loaded"
            slot.loaded_at = time.time()
            slot.last_used_ns = time.monotonic_ns()
        return slot

    def specs(self) -> list[ModelSpec]:
        return [s.spec for s in self._slots.values()]

    def slots(self) -> list[ModelSlot]:
        return list(self._slots.values())

    def resolve(self, req_model: str | None, modality: str = "llm") -> ModelSlot:
        mod = str(modality or "llm").strip().lower()
        if req_model:
            key = str(req_model).strip()
            if key in self._slots:
                return self._slots[key]
            aliased = self._aliases.get(key)
            if aliased is not None and aliased in self._slots:
                return self._slots[aliased]
            raise ModelNotFoundError(f"Model {key!r} is not registered in NexusModelPool")

        if self.default_model and self.default_model in self._slots:
            ds = self._slots[self.default_model]
            if ds.spec.modality == mod or mod == "llm":
                return ds
        for sl in self._slots.values():
            if sl.spec.modality == mod:
                return sl
        if self.default_model and self.default_model in self._slots:
            return self._slots[self.default_model]
        if self._slots:
            return next(iter(self._slots.values()))
        raise ModelNotFoundError(f"No models registered for modality {mod!r}")

    @staticmethod
    def _weight_group_key(slot: ModelSlot) -> str | None:
        return slot.spec.weight_group or slot.spec.shared_key

    def used_ram_bytes(self) -> int:
        total = 0
        shared_max: dict[str, int] = {}
        for s in self._slots.values():
            if s.state not in ("loaded", "loading", "evicting"):
                continue
            gk = self._weight_group_key(s)
            if gk is None:
                total += s.spec.est_ram_bytes
            else:
                prev = shared_max.get(gk, 0)
                if s.spec.est_ram_bytes > prev:
                    shared_max[gk] = s.spec.est_ram_bytes
        return total + sum(shared_max.values())

    def used_vram_bytes(self) -> int:
        total = 0
        shared_max: dict[str, int] = {}
        for s in self._slots.values():
            if s.state not in ("loaded", "loading", "evicting"):
                continue
            gk = self._weight_group_key(s)
            if gk is None:
                total += s.spec.est_vram_bytes
            else:
                prev = shared_max.get(gk, 0)
                if s.spec.est_vram_bytes > prev:
                    shared_max[gk] = s.spec.est_vram_bytes
        return total + sum(shared_max.values())

    def loaded_count(self) -> int:
        return sum(1 for s in self._slots.values() if s.state in ("loaded", "loading", "evicting"))

    def _fits_budget_for(self, target: ModelSlot) -> bool:
        target_gk = self._weight_group_key(target)
        other_unshared_ram = 0
        other_unshared_vram = 0
        shared_ram_max: dict[str, int] = {}
        shared_vram_max: dict[str, int] = {}
        other_cnt = 0
        for s in self._slots.values():
            if s is target or s.state not in ("loaded", "loading", "evicting"):
                continue
            other_cnt += 1
            gk = self._weight_group_key(s)
            if gk is None:
                other_unshared_ram += s.spec.est_ram_bytes
                other_unshared_vram += s.spec.est_vram_bytes
            else:
                if s.spec.est_ram_bytes > shared_ram_max.get(gk, 0):
                    shared_ram_max[gk] = s.spec.est_ram_bytes
                if s.spec.est_vram_bytes > shared_vram_max.get(gk, 0):
                    shared_vram_max[gk] = s.spec.est_vram_bytes
        if target_gk is None:
            proj_ram = other_unshared_ram + sum(shared_ram_max.values()) + target.spec.est_ram_bytes
            proj_vram = other_unshared_vram + sum(shared_vram_max.values()) + target.spec.est_vram_bytes
        else:
            shared_ram_max[target_gk] = max(shared_ram_max.get(target_gk, 0), target.spec.est_ram_bytes)
            shared_vram_max[target_gk] = max(shared_vram_max.get(target_gk, 0), target.spec.est_vram_bytes)
            proj_ram = other_unshared_ram + sum(shared_ram_max.values())
            proj_vram = other_unshared_vram + sum(shared_vram_max.values())
        if self.max_ram_bytes > 0 and proj_ram > self.max_ram_bytes:
            return False
        if self.max_vram_bytes > 0 and proj_vram > self.max_vram_bytes:
            return False
        if self.max_loaded > 0 and (other_cnt + 1) > self.max_loaded:
            return False
        return True

    def _pick_evict_victim_locked(self, exclude: ModelSlot) -> ModelSlot | None:
        cands = [
            s
            for s in self._slots.values()
            if s is not exclude and s.state == "loaded" and s.active_refs == 0 and not s.spec.pinned
        ]
        if not cands:
            return None
        return min(cands, key=lambda s: s.last_used_ns)

    async def _close_handle(self, handle: Any) -> None:
        if handle is None:
            return
        close_fn = getattr(handle, "close", None)
        if callable(close_fn):
            try:
                if inspect.iscoroutinefunction(close_fn):
                    await close_fn()
                else:
                    await asyncio.to_thread(close_fn)
            except Exception:
                pass
        _empty_device_caches()

    async def _ensure_loaded(self, slot: ModelSlot) -> Any:
        load_lock, _exec_sem = slot._ensure_sync_primitives()
        _, cond = self._ensure_cond()
        async with load_lock:
            if slot.state == "loaded":
                slot.last_used_ns = time.monotonic_ns()
                return slot.handle

            deadline = time.monotonic() + self.wait_timeout_s
            while True:
                victim: ModelSlot | None = None
                v_handle: Any = None
                async with cond:
                    if self._fits_budget_for(slot):
                        slot.state = "loading"
                        break
                    victim = self._pick_evict_victim_locked(slot)
                    if victim is not None:
                        victim.state = "evicting"
                        v_handle = victim.handle
                        victim.handle = None
                        victim.evictions_total += 1
                    else:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0.0:
                            raise PoolExhaustedError(
                                f"Model pool capacity exhausted waiting to load {slot.spec.id!r}"
                            )
                        try:
                            await asyncio.wait_for(cond.wait(), timeout=remaining)
                        except asyncio.TimeoutError as exc:
                            raise PoolExhaustedError(
                                f"Model pool capacity exhausted waiting to load {slot.spec.id!r}"
                            ) from exc
                        continue
                await self._close_handle(v_handle)
                async with cond:
                    victim.state = "unloaded"
                    cond.notify_all()

            t0 = time.perf_counter()
            try:
                handle = await asyncio.to_thread(_instantiate_model_spec, slot.spec)
            except Exception:
                async with cond:
                    slot.state = "unloaded"
                    slot.handle = None
                    cond.notify_all()
                raise
            elapsed = max(0.0, time.perf_counter() - t0)
            tel = _extract_handle_telemetry(handle)
            async with cond:
                slot.handle = handle
                slot.state = "loaded"
                slot.loaded_at = time.time()
                slot.last_used_ns = time.monotonic_ns()
                slot.load_seconds = elapsed
                slot.fidelity_certificate = tel["fidelity_certificate"]
                slot.kv_disk_stats = tel["kv_disk"]
                cond.notify_all()
            return handle

    async def load_model(self, model_id: str) -> ModelSlot:
        slot = self.resolve(model_id)
        await self._ensure_loaded(slot)
        return slot

    def prefetch_model(self, model_id: str) -> dict[str, Any]:
        """Schedule non-blocking background warm-load for `model_id`."""
        slot = self.resolve(model_id)
        if slot.state == "loaded":
            return {"model": slot.spec.id, "status": "already_loaded"}
        existing = self._prefetch_tasks.get(slot.spec.id)
        if existing is not None and not existing.done():
            return {"model": slot.spec.id, "status": "prefetching"}
        task = asyncio.get_running_loop().create_task(self._ensure_loaded(slot))
        self._prefetch_tasks[slot.spec.id] = task

        def _cleanup(t: asyncio.Task[Any], mid: str = slot.spec.id) -> None:
            if self._prefetch_tasks.get(mid) is t:
                self._prefetch_tasks.pop(mid, None)
            try:
                t.exception()
            except Exception:
                pass

        task.add_done_callback(_cleanup)
        return {"model": slot.spec.id, "status": "scheduled"}

    async def unload_model(self, model_id: str, *, force: bool = False) -> bool:
        slot = self.resolve(model_id)
        _, cond = self._ensure_cond()
        handle_to_close: Any = None
        async with cond:
            if slot.state != "loaded":
                return False
            if slot.active_refs > 0 and not force:
                return False
            slot.state = "evicting"
            handle_to_close = slot.handle
            slot.handle = None
            slot.evictions_total += 1
        await self._close_handle(handle_to_close)
        async with cond:
            slot.state = "unloaded"
            cond.notify_all()
        return True

    @asynccontextmanager
    async def acquire(self, req_model: str | None = None, modality: str = "llm") -> AsyncIterator[ModelLease]:
        slot = self.resolve(req_model, modality)
        _, cond = self._ensure_cond()
        _, exec_sem = slot._ensure_sync_primitives()
        # Protect in-flight request/SSE stream BEFORE awaiting load or eviction.
        async with cond:
            slot.active_refs += 1
            slot.last_used_ns = time.monotonic_ns()
        sem_acquired = False
        try:
            handle = await self._ensure_loaded(slot)
            await exec_sem.acquire()
            sem_acquired = True
            yield ModelLease(slot=slot, handle=handle)
        finally:
            if sem_acquired:
                exec_sem.release()
            async with cond:
                slot.active_refs = max(0, slot.active_refs - 1)
                slot.last_used_ns = time.monotonic_ns()
                cond.notify_all()

    async def close(self) -> None:
        pf_tasks = list(self._prefetch_tasks.values())
        self._prefetch_tasks.clear()
        for t in pf_tasks:
            t.cancel()
        if pf_tasks:
            await asyncio.gather(*pf_tasks, return_exceptions=True)
        _, cond = self._ensure_cond()
        handles: list[Any] = []
        async with cond:
            for slot in self._slots.values():
                if slot.handle is not None:
                    handles.append(slot.handle)
                    slot.handle = None
                slot.state = "unloaded"
                slot.active_refs = 0
            cond.notify_all()
        for h in handles:
            await self._close_handle(h)

    def slot_info(self, slot: ModelSlot) -> dict[str, Any]:
        tel = _extract_handle_telemetry(slot.handle) if slot.state == "loaded" else {
            "fidelity_mode": (
                str(slot.fidelity_certificate.get("mode", "QUANTIZED_FAST"))
                if isinstance(slot.fidelity_certificate, dict)
                else "QUANTIZED_FAST"
            ),
            "fidelity_certificate": slot.fidelity_certificate,
            "kv_disk": slot.kv_disk_stats,
            "backend_degen_events": slot.backend_degen_events_total,
            "spec_acceptance_ratio": 0.0,
            "kv_memory_bytes": 0,
            "nxar_vault_bytes": 0,
            "kv_crc32_failures_total": 0,
            "nan_inf_logits_total": 0,
        }
        ttft_list = list(slot.ttft_s)
        itl_list = list(slot.itl_s)
        return {
            "id": slot.spec.id,
            "object": "model",
            "created": int(slot.loaded_at or time.time()),
            "owned_by": "nexus",
            "modality": slot.spec.modality,
            "aliases": list(slot.spec.aliases),
            "loaded": slot.state == "loaded",
            "state": slot.state,
            "pinned": slot.spec.pinned,
            "active_requests": slot.active_refs,
            "est_ram_bytes": slot.spec.est_ram_bytes,
            "est_vram_bytes": slot.spec.est_vram_bytes,
            "load_seconds": round(slot.load_seconds, 4),
            "evictions_total": slot.evictions_total,
            "fidelity_mode": tel["fidelity_mode"],
            "fidelity_certificate": tel["fidelity_certificate"] or {"available": False, "mode": tel["fidelity_mode"]},
            "kv_disk": tel["kv_disk"] or {"available": False, "crc32_failures_total": tel["kv_crc32_failures_total"]},
            "degeneration_guard": {
                "available": _degeneration_guard_available(),
                "events_total": int(tel["backend_degen_events"]) + int(slot.counters["degeneration_events_total"]),
            },
            "latency": {
                "ttft_p50_ms": round(_percentile(ttft_list, 50.0) * 1000.0, 3),
                "ttft_p95_ms": round(_percentile(ttft_list, 95.0) * 1000.0, 3),
                "itl_p50_ms": round(_percentile(itl_list, 50.0) * 1000.0, 3),
                "itl_p95_ms": round(_percentile(itl_list, 95.0) * 1000.0, 3),
            },
            "requests": dict(slot.counters),
            "runtime": tel,
        }


def _degeneration_guard_available() -> bool:
    try:
        from ..guard import DegenerationGuard  # type: ignore[import-not-found]
        return DegenerationGuard is not None
    except Exception:
        return False


def _try_create_degeneration_guard() -> Any | None:
    try:
        from ..guard import DegenerationGuard  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        return DegenerationGuard(recovery="stop")
    except Exception:
        try:
            return DegenerationGuard()
        except Exception:
            return None


_TEXT_CHUNK_RE = re.compile(r"\S+\s*|\s+")


def _synthetic_token_id(piece: str) -> int:
    return int(zlib.crc32(piece.encode("utf-8", errors="replace")) & 0x7FFFFFFF)


def _guard_observe_chunk(
    guard: Any | None,
    piece: str,
    *,
    token_id: int | None = None,
) -> tuple[bool, str, int]:
    """Feed one streaming piece to `DegenerationGuard`; return `(triggered, reason, trim_chars)`."""
    if guard is None or not piece:
        return False, "", 0
    observe_fn = getattr(guard, "observe", None)
    if callable(observe_fn):
        tid = int(token_id) if token_id is not None else _synthetic_token_id(piece)
        verdict = observe_fn(tid, piece)
        if verdict is not None and not getattr(verdict, "ok", True):
            return True, str(getattr(verdict, "reason", "") or "detected"), int(getattr(verdict, "trim_chars", 0) or 0)
        return False, "", 0
    return False, "", 0


def _guard_check_text(guard: Any | None, text: str) -> tuple[bool, str, str]:
    """Validate non-streaming text via `DegenerationGuard`, preserving valid prefix on trigger."""
    if guard is None or not text:
        return False, "", text
    observe_fn = getattr(guard, "observe", None)
    if not callable(observe_fn):
        return False, "", text
    prefix = ""
    for chunk in _TEXT_CHUNK_RE.findall(text):
        verdict = observe_fn(_synthetic_token_id(chunk), chunk)
        if verdict is not None and not getattr(verdict, "ok", True):
            reason = str(getattr(verdict, "reason", "") or "detected")
            trim_chars = int(getattr(verdict, "trim_chars", 0) or 0)
            if trim_chars > 0:
                combined = prefix + chunk
                safe = combined[: max(0, len(combined) - trim_chars)]
            else:
                safe = prefix
            return True, reason, safe
        prefix += chunk
    return False, "", text


def _format_messages_prompt(messages: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"{m.get('role', 'user')}: {_flatten_content(m.get('content', ''))}"
        for m in messages
    )


def _stream_fn_wants_prompt(fn: Any) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params = list(sig.parameters.values())
    if not params:
        return False
    return params[0].name in ("prompt_or_ids", "prompt")


def _coerce_stream_event(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return item
    if hasattr(item, "text") and not isinstance(item, (str, bytes)):
        ev: dict[str, Any] = {"token": str(getattr(item, "text", "") or "")}
        if hasattr(item, "token_id"):
            tid = getattr(item, "token_id", None)
            if tid is not None:
                ev["token_id"] = int(tid)
        fr = getattr(item, "finish_reason", None)
        if fr is not None:
            ev["finish_reason"] = str(fr)
        return ev
    return {"token": str(item)}


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------
class ChatMessage(BaseModel):
    role: str
    content: Any = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    max_tokens: int = Field(default=256, ge=1)
    temperature: float = Field(default=0.0, ge=0.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    seed: int | None = None
    stop: str | list[str] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    parallel_tool_calls: bool | None = None
    response_format: dict[str, Any] | None = None
    stream: bool = False
    stream_options: dict[str, Any] | None = None


class AnthropicMessagesRequest(BaseModel):
    model: str | None = None
    messages: list[dict[str, Any]]
    system: Any = None
    max_tokens: int = Field(default=256, ge=1)
    temperature: float = Field(default=0.0, ge=0.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    stop_sequences: list[str] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    stream: bool = False


class ImageGenerationRequest(BaseModel):
    model: str | None = None
    prompt: str
    n: int = Field(default=1, ge=1, le=8)
    size: str = "512x512"
    steps: int = Field(default=20, ge=1, le=200)
    guidance_scale: float = Field(default=7.5, ge=1.0)
    response_format: str = "b64_json"


class OnnxInferRequest(BaseModel):
    model: str | None = None
    inputs: dict[str, Any] = Field(default_factory=dict)
    output_names: list[str] | None = None
    providers: list[str] | None = None


# ---------------------------------------------------------------------------
# Latency & Metrics Helpers
# ---------------------------------------------------------------------------
def _percentile(samples: list[float], pct: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return float(ordered[idx])


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)
    return str(content) if content is not None else ""


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split())) if text else 0


def _apply_stop(text: str, stop: str | list[str] | None) -> tuple[str, str]:
    if not stop or not text:
        return text, "stop"
    stops = [stop] if isinstance(stop, str) else [str(s) for s in stop if s]
    cut_pos: int | None = None
    for s in stops:
        idx = text.find(s)
        if idx >= 0 and (cut_pos is None or idx < cut_pos):
            cut_pos = idx
    if cut_pos is not None:
        return text[:cut_pos], "stop"
    return text, "stop"


def _backend_has_guard(backend: Any) -> bool:
    """Return True when the backend already runs its own DegenerationGuard."""
    if backend is None:
        return False
    if bool(getattr(backend, "has_degeneration_guard", False)):
        return True
    if getattr(backend, "degeneration_guard", None) is not None:
        return True
    if callable(getattr(getattr(backend, "guard", None), "observe", None)):
        return True
    if hasattr(backend, "stats") and callable(backend.stats):
        try:
            bs = backend.stats()
            if isinstance(bs, dict):
                dg = bs.get("degeneration_guard")
                if not isinstance(dg, dict):
                    dg = bs.get("guard")
                if isinstance(dg, dict):
                    return bool(dg.get("enabled", True))
        except Exception:
            pass
    return False


def _normalize_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    if not raw_calls:
        return []
    out: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_calls):
        if not isinstance(tc, dict):
            continue
        tc_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:10]}")
        fn = tc.get("function")
        if isinstance(fn, dict):
            name = str(fn.get("name", ""))
            args = fn.get("arguments", "{}")
            args_str = args if isinstance(args, str) else json.dumps(args)
        else:
            name = str(tc.get("name", ""))
            args = tc.get("input", tc.get("arguments", "{}"))
            args_str = args if isinstance(args, str) else json.dumps(args)
        out.append(
            {
                "index": idx,
                "id": tc_id,
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
        )
    return out


def _openai_calls_to_anthropic_blocks(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for tc in tool_calls:
        fn = tc.get("function", {})
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                parsed_input = json.loads(raw_args) if raw_args.strip() else {}
            except Exception:
                parsed_input = {"raw": raw_args}
        else:
            parsed_input = raw_args
        blocks.append(
            {
                "type": "tool_use",
                "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:10]}",
                "name": fn.get("name", ""),
                "input": parsed_input,
            }
        )
    return blocks


def _filter_kwargs(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _extract_result(res: Any) -> dict[str, Any]:
    if isinstance(res, dict):
        return {
            "text": str(res.get("text", res.get("content", ""))),
            "tool_calls": _normalize_tool_calls(res.get("tool_calls")),
        }
    if hasattr(res, "text") and not isinstance(res, (str, bytes)):
        return {
            "text": str(getattr(res, "text", "") or ""),
            "tool_calls": _normalize_tool_calls(getattr(res, "tool_calls", None)),
        }
    return {"text": str(res), "tool_calls": []}


async def _call_text_backend(
    backend: Any,
    messages: list[dict[str, Any]],
    *,
    options: dict[str, Any],
) -> dict[str, Any]:
    """Invoke sync or async text backend without stalling the asyncio event loop."""
    if backend is None:
        last_user = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                last_user = _flatten_content(msg.get("content", ""))
                break
        return {
            "text": f"[nexus-universal mock] received {len(messages)} message(s): {last_user[:120]}",
            "tool_calls": [],
        }

    if hasattr(backend, "generate_chat"):
        fn = backend.generate_chat
        kw = _filter_kwargs(fn, options)
        if inspect.iscoroutinefunction(fn):
            res = await fn(messages, **kw)
        else:
            res = await asyncio.to_thread(fn, messages, **kw)
    elif hasattr(backend, "generate"):
        fn = backend.generate
        prompt = "\n".join(f"{m.get('role', 'user')}: {_flatten_content(m.get('content', ''))}" for m in messages)
        kw = _filter_kwargs(fn, options)
        if inspect.iscoroutinefunction(fn):
            res = await fn(prompt, **kw)
        else:
            res = await asyncio.to_thread(fn, prompt, **kw)
    elif callable(backend):
        kw = _filter_kwargs(backend, options)
        if inspect.iscoroutinefunction(backend):
            res = await backend(messages, **kw)
        else:
            res = await asyncio.to_thread(backend, messages, **kw)
    else:
        raise TypeError("Attached backend must implement generate_chat(), generate(), or __call__()")

    if inspect.isawaitable(res):
        res = await res
    return _extract_result(res)


async def _stream_backend_tokens(
    backend: Any,
    messages: list[dict[str, Any]],
    *,
    options: dict[str, Any],
) -> AsyncIterator[dict[str, Any]]:
    """Yield incremental token/tool_call events without buffering full completions."""
    if backend is not None and hasattr(backend, "generate_stream"):
        fn = backend.generate_stream
        if _stream_fn_wants_prompt(fn):
            stream_arg: Any = _format_messages_prompt(messages)
            stream_opts: dict[str, Any] = dict(options)
            try:
                sig_params = inspect.signature(fn).parameters
            except (TypeError, ValueError):
                sig_params = {}
            if "max_new_tokens" in sig_params and "max_tokens" not in sig_params and "max_tokens" in stream_opts:
                stream_opts["max_new_tokens"] = stream_opts.pop("max_tokens")
            if isinstance(stream_opts.get("stop"), str):
                stream_opts["stop"] = [stream_opts["stop"]]
            stream_opts = {k: v for k, v in stream_opts.items() if v is not None}
        else:
            stream_arg = messages
            stream_opts = options
        kw = _filter_kwargs(fn, stream_opts)
        stream_obj = fn(stream_arg, **kw)
        if inspect.isasyncgen(stream_obj) or hasattr(stream_obj, "__aiter__"):
            async for item in stream_obj:
                yield _coerce_stream_event(item)
            return
        if inspect.isgenerator(stream_obj) or hasattr(stream_obj, "__iter__"):
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=32)
            cancel_event = threading.Event()
            sentinel = object()

            def _put_with_backpressure(val: Any) -> bool:
                while not cancel_event.is_set():
                    fut = asyncio.run_coroutine_threadsafe(queue.put(val), loop)
                    while not cancel_event.is_set():
                        try:
                            fut.result(timeout=0.05)
                            return True
                        except TimeoutError:
                            continue
                        except Exception:
                            return False
                    fut.cancel()
                    return False
                return False

            def _pump() -> None:
                try:
                    for item in stream_obj:
                        if cancel_event.is_set():
                            break
                        if not _put_with_backpressure(item):
                            break
                except Exception as exc:
                    if not cancel_event.is_set():
                        _put_with_backpressure(exc)
                finally:
                    if hasattr(stream_obj, "close") and callable(stream_obj.close):
                        try:
                            stream_obj.close()
                        except Exception:
                            pass
                    try:
                        loop.call_soon_threadsafe(queue.put_nowait, sentinel)
                    except (asyncio.QueueFull, RuntimeError):
                        pass

            threading.Thread(target=_pump, daemon=True, name="nexus-stream-pump").start()
            try:
                while True:
                    item = await queue.get()
                    if item is sentinel:
                        break
                    if isinstance(item, Exception):
                        raise item
                    yield _coerce_stream_event(item)
            finally:
                cancel_event.set()
                if hasattr(stream_obj, "close") and callable(stream_obj.close):
                    try:
                        stream_obj.close()
                    except Exception:
                        pass
            return

    # Fallback for non-streaming backends (runs off the event loop via to_thread)
    res = await _call_text_backend(backend, messages, options=options)
    if res["text"]:
        text = res["text"]
        for i in range(0, len(text), 16):
            yield {"token": text[i : i + 16]}
    if res["tool_calls"]:
        yield {"tool_calls": res["tool_calls"]}


def create_app(
    backend: Any = None,
    *,
    model_name: str = "nexus-universal",
    diffusion_backend: Any = None,
    audio_backend: Any = None,
    vision_accelerator: Any = None,
    cloud_cube: Any = None,
    coordinator: Any = None,
    vault: Any = None,
    api_key: str | None = None,
    ping_interval_s: float = 15.0,
    pool: NexusModelPool | None = None,
    lifespan: Any = None,
) -> FastAPI:
    """Create a production model-agnostic FastAPI application for NEXUS (single or multi-model pool)."""
    app_kwargs: dict[str, Any] = {"title": f"{VERSION_LABEL} API", "version": __version__}
    if lifespan is not None:
        app_kwargs["lifespan"] = lifespan
    app = FastAPI(**app_kwargs)
    started_at = time.time()
    effective_api_key = os.environ.get("NEXUS_API_KEY", "") if api_key is None else str(api_key)

    counters: dict[str, int] = {
        "chat_requests": 0,
        "messages_requests": 0,
        "image_requests": 0,
        "audio_requests": 0,
        "onnx_requests": 0,
        "tokens_generated_total": 0,
        "degeneration_events_total": 0,
    }
    ttft_samples_s: deque[float] = deque(maxlen=512)
    itl_samples_s: deque[float] = deque(maxlen=2048)

    app.state.backend = backend
    app.state.diffusion_backend = diffusion_backend
    app.state.audio_backend = audio_backend
    app.state.vision_accelerator = vision_accelerator
    app.state.cloud_cube = cloud_cube
    app.state.coordinator = coordinator
    app.state.vault = vault
    app.state.model_name = model_name
    app.state.api_key = effective_api_key
    app.state.pool = pool

    @app.middleware("http")
    async def request_id_and_auth_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-Id") or f"req-{uuid.uuid4().hex[:16]}"
        path = request.url.path
        cfg_key = str(getattr(app.state, "api_key", "") or "")
        if cfg_key and path.startswith("/v1/"):
            auth_hdr = request.headers.get("Authorization", "")
            expected = f"Bearer {cfg_key}"
            if not auth_hdr or not hmac.compare_digest(auth_hdr, expected):
                return JSONResponse(
                    status_code=401,
                    content={"error": {"type": "authentication_error", "message": "Invalid or missing Bearer token"}},
                    headers={"X-Request-Id": req_id},
                )
        response = await call_next(request)
        response.headers["X-Request-Id"] = req_id
        return response

    def _collect_runtime_telemetry() -> dict[str, Any]:
        spec_acc = 0.0
        kv_bytes = 0
        nxar_bytes = 0
        thrash_state = "NORMAL"
        peers_alive = 0
        failovers = 0
        tier_migrations = 0
        fidelity_mode = "QUANTIZED_FAST"
        kv_crc32_failures = 0
        backend_degen_events = 0
        nan_inf_logits = 0

        be = app.state.backend
        if be is not None and hasattr(be, "stats") and callable(be.stats):
            try:
                bs = be.stats()
                if isinstance(bs, dict):
                    spec_acc = float(bs.get("spec_acceptance_ratio", bs.get("acceptance_rate", spec_acc)))
                    kv_bytes = int(bs.get("kv_memory_bytes", kv_bytes))
                    nxar_bytes = int(bs.get("nxar_vault_bytes", nxar_bytes))
                    thrash_state = str(bs.get("thrash_guard_state", thrash_state))
                    fc = bs.get("fidelity_certificate")
                    if isinstance(fc, dict):
                        fidelity_mode = str(fc.get("mode", fidelity_mode))
                    elif "fidelity_mode" in bs:
                        fidelity_mode = str(bs.get("fidelity_mode", fidelity_mode))
                    kvd = bs.get("kv_disk")
                    if isinstance(kvd, dict):
                        kv_crc32_failures = int(
                            kvd.get("crc32_failures_total", kvd.get("kv_crc32_failures", kv_crc32_failures))
                        )
                    else:
                        kv_crc32_failures = int(
                            bs.get("kv_crc32_failures_total", bs.get("kv_crc32_failures", kv_crc32_failures))
                        )
                    dg = bs.get("degeneration_guard")
                    if not isinstance(dg, dict):
                        dg = bs.get("guard")
                    if isinstance(dg, dict):
                        backend_degen_events = int(
                            dg.get("events_total", dg.get("degeneration_events", backend_degen_events))
                        )
                        nan_inf_logits = int(
                            dg.get("nan_inf_logits_total", dg.get("nan_inf_events", nan_inf_logits))
                        )
                    else:
                        backend_degen_events = int(
                            bs.get("degeneration_events_total", bs.get("degeneration_events", backend_degen_events))
                        )
                    nan_inf_logits = int(
                        bs.get("nan_inf_logits_total", bs.get("nan_inf_events", nan_inf_logits))
                    )
            except Exception:
                pass

        state_fc = getattr(app.state, "fidelity_certificate", None)
        if isinstance(state_fc, dict) and "mode" in state_fc:
            fidelity_mode = str(state_fc["mode"])
        elif hasattr(state_fc, "to_dict") and callable(state_fc.to_dict):
            try:
                fc_d = state_fc.to_dict()
                if isinstance(fc_d, dict) and "mode" in fc_d:
                    fidelity_mode = str(fc_d["mode"])
            except Exception:
                pass

        v = app.state.vault
        if v is not None and hasattr(v, "telemetry") and callable(v.telemetry):
            try:
                vt = v.telemetry()
                nxar_bytes = int(round(float(vt.get("vault_stored_mb", 0.0)) * 1024 * 1024))
                thrash_state = str(vt.get("thrash_guard_state", thrash_state))
                tier_migrations += int(vt.get("tier_migrations", 0))
            except Exception:
                pass

        coord = app.state.coordinator
        cube = app.state.cloud_cube
        if coord is None and cube is not None:
            coord = getattr(cube, "coordinator", None)
        if coord is not None and hasattr(coord, "wire_stats"):
            try:
                ws = coord.wire_stats()
                peers_alive = int(ws.get("alive_peers", 0))
                failovers = len(ws.get("failover_events", []))
            except Exception:
                pass
        if cube is not None and hasattr(cube, "pooled_nexter_unit"):
            try:
                pu = cube.pooled_nexter_unit()
                peers_alive = int(pu.get("alive_peers", peers_alive))
            except Exception:
                pass

        return {
            "spec_acceptance_ratio": spec_acc,
            "kv_memory_bytes": kv_bytes,
            "nxar_vault_bytes": nxar_bytes,
            "thrash_guard_state": thrash_state,
            "thrash_guard_state_num": _THRASH_STATE_MAP.get(thrash_state.upper(), 0),
            "mesh_peers_alive": peers_alive,
            "mesh_failovers_total": failovers,
            "tier_migrations_total": tier_migrations,
            "fidelity_mode": fidelity_mode,
            "fidelity_mode_num": _FIDELITY_MODE_MAP.get(fidelity_mode.upper(), 0),
            "kv_crc32_failures_total": kv_crc32_failures,
            "degeneration_events_total": backend_degen_events + counters["degeneration_events_total"],
            "nan_inf_logits_total": nan_inf_logits,
        }

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "engine": f"nexus-{CODENAME.lower()}",
            "version": __version__,
            "codename": CODENAME,
            "model": app.state.model_name,
            "native_lib": native_available,
            "isa": isa_name(),
            "auth_enabled": bool(app.state.api_key),
            "uptime_s": round(max(0.0, time.time() - started_at), 2),
        }

    @app.get("/metrics")
    async def prometheus_metrics() -> PlainTextResponse:
        rt = _collect_runtime_telemetry()
        total_reqs = (
            counters["chat_requests"]
            + counters["messages_requests"]
            + counters["image_requests"]
            + counters["audio_requests"]
            + counters["onnx_requests"]
        )
        ttft_p50 = _percentile(list(ttft_samples_s), 50.0)
        ttft_p95 = _percentile(list(ttft_samples_s), 95.0)
        itl_p50 = _percentile(list(itl_samples_s), 50.0)
        itl_p95 = _percentile(list(itl_samples_s), 95.0)

        lines = [
            "# HELP nexus_requests_total Total inference API requests handled.",
            "# TYPE nexus_requests_total counter",
            f"nexus_requests_total {total_reqs}",
            "# HELP nexus_tokens_generated_total Total generated tokens emitted.",
            "# TYPE nexus_tokens_generated_total counter",
            f"nexus_tokens_generated_total {counters['tokens_generated_total']}",
            "# HELP nexus_ttft_seconds Time to first token latency in seconds.",
            "# TYPE nexus_ttft_seconds gauge",
            f'nexus_ttft_seconds{{quantile="0.5"}} {ttft_p50:.6f}',
            f'nexus_ttft_seconds{{quantile="0.95"}} {ttft_p95:.6f}',
            "# HELP nexus_itl_seconds Inter-token latency in seconds.",
            "# TYPE nexus_itl_seconds gauge",
            f'nexus_itl_seconds{{quantile="0.5"}} {itl_p50:.6f}',
            f'nexus_itl_seconds{{quantile="0.95"}} {itl_p95:.6f}',
            "# HELP nexus_spec_acceptance_ratio Speculative decoding acceptance ratio.",
            "# TYPE nexus_spec_acceptance_ratio gauge",
            f"nexus_spec_acceptance_ratio {rt['spec_acceptance_ratio']:.6f}",
            "# HELP nexus_kv_memory_bytes KV cache memory footprint in bytes.",
            "# TYPE nexus_kv_memory_bytes gauge",
            f"nexus_kv_memory_bytes {rt['kv_memory_bytes']}",
            "# HELP nexus_nxar_vault_bytes Cold NXAR vault stored size in bytes.",
            "# TYPE nexus_nxar_vault_bytes gauge",
            f"nexus_nxar_vault_bytes {rt['nxar_vault_bytes']}",
            "# HELP nexus_thrash_guard_state ThrashGuardFSM state (0=NORMAL,1=SUSPECT,2=BYPASS_RAW).",
            "# TYPE nexus_thrash_guard_state gauge",
            f"nexus_thrash_guard_state {rt['thrash_guard_state_num']}",
            "# HELP nexus_mesh_peers_alive Alive mesh peer worker count.",
            "# TYPE nexus_mesh_peers_alive gauge",
            f"nexus_mesh_peers_alive {rt['mesh_peers_alive']}",
            "# HELP nexus_mesh_failovers_total Total mesh failover events.",
            "# TYPE nexus_mesh_failovers_total counter",
            f"nexus_mesh_failovers_total {rt['mesh_failovers_total']}",
            "# HELP nexus_tier_migrations_total Total vault tier migration operations.",
            "# TYPE nexus_tier_migrations_total counter",
            f"nexus_tier_migrations_total {rt['tier_migrations_total']}",
            "# HELP nexus_fidelity_mode Runtime fidelity certification mode (2=LOSSLESS_BIT_EXACT,1=BOUNDED_CERTIFIED,0=QUANTIZED_FAST).",
            "# TYPE nexus_fidelity_mode gauge",
            f"nexus_fidelity_mode {rt['fidelity_mode_num']}",
            "# HELP nexus_kv_crc32_failures_total Total disk KV cache CRC32 integrity failures.",
            "# TYPE nexus_kv_crc32_failures_total counter",
            f"nexus_kv_crc32_failures_total {rt['kv_crc32_failures_total']}",
            "# HELP nexus_degeneration_events_total Total degeneration guard termination events.",
            "# TYPE nexus_degeneration_events_total counter",
            f"nexus_degeneration_events_total {rt['degeneration_events_total']}",
            "# HELP nexus_nan_inf_logits_total Total non-finite NaN/Inf logit detections.",
            "# TYPE nexus_nan_inf_logits_total counter",
            f"nexus_nan_inf_logits_total {rt['nan_inf_logits_total']}",
        ]
        active_pool: NexusModelPool | None = app.state.pool
        if active_pool is not None:
            lines.extend([
                "# HELP nexus_pool_ram_used_bytes Estimated RAM used by loaded pooled models.",
                "# TYPE nexus_pool_ram_used_bytes gauge",
                f"nexus_pool_ram_used_bytes {active_pool.used_ram_bytes()}",
                "# HELP nexus_pool_vram_used_bytes Estimated VRAM used by loaded pooled models.",
                "# TYPE nexus_pool_vram_used_bytes gauge",
                f"nexus_pool_vram_used_bytes {active_pool.used_vram_bytes()}",
            ])
            for sl in active_pool.slots():
                ml = _prom_escape(sl.spec.id)
                mod_l = _prom_escape(sl.spec.modality)
                sinfo = active_pool.slot_info(sl)
                srt = sinfo["runtime"]
                sl_reqs = (
                    sl.counters["chat_requests"]
                    + sl.counters["messages_requests"]
                    + sl.counters["image_requests"]
                    + sl.counters["audio_requests"]
                    + sl.counters["onnx_requests"]
                )
                lines.extend([
                    f'nexus_requests_total{{model="{ml}",modality="{mod_l}"}} {sl_reqs}',
                    f'nexus_tokens_generated_total{{model="{ml}"}} {sl.counters["tokens_generated_total"]}',
                    f'nexus_ttft_seconds{{model="{ml}",quantile="0.5"}} {_percentile(list(sl.ttft_s), 50.0):.6f}',
                    f'nexus_ttft_seconds{{model="{ml}",quantile="0.95"}} {_percentile(list(sl.ttft_s), 95.0):.6f}',
                    f'nexus_itl_seconds{{model="{ml}",quantile="0.5"}} {_percentile(list(sl.itl_s), 50.0):.6f}',
                    f'nexus_itl_seconds{{model="{ml}",quantile="0.95"}} {_percentile(list(sl.itl_s), 95.0):.6f}',
                    f'nexus_spec_acceptance_ratio{{model="{ml}"}} {srt["spec_acceptance_ratio"]:.6f}',
                    f'nexus_kv_memory_bytes{{model="{ml}"}} {srt["kv_memory_bytes"]}',
                    f'nexus_nxar_vault_bytes{{model="{ml}"}} {srt["nxar_vault_bytes"]}',
                    f'nexus_fidelity_mode{{model="{ml}"}} {_FIDELITY_MODE_MAP.get(str(srt["fidelity_mode"]).upper(), 0)}',
                    f'nexus_kv_crc32_failures_total{{model="{ml}"}} {srt["kv_crc32_failures_total"]}',
                    f'nexus_degeneration_events_total{{model="{ml}"}} {sinfo["degeneration_guard"]["events_total"]}',
                    f'nexus_nan_inf_logits_total{{model="{ml}"}} {srt["nan_inf_logits_total"]}',
                    f'nexus_model_loaded{{model="{ml}"}} {1 if sl.state == "loaded" else 0}',
                    f'nexus_model_active_requests{{model="{ml}"}} {sl.active_refs}',
                    f'nexus_model_evictions_total{{model="{ml}"}} {sl.evictions_total}',
                    f'nexus_model_load_seconds{{model="{ml}"}} {sl.load_seconds:.6f}',
                ])
        else:
            ml = _prom_escape(app.state.model_name)
            lines.extend([
                f'nexus_requests_total{{model="{ml}",modality="llm"}} {total_reqs}',
                f'nexus_tokens_generated_total{{model="{ml}"}} {counters["tokens_generated_total"]}',
                f'nexus_model_loaded{{model="{ml}"}} {1 if app.state.backend is not None else 0}',
                f'nexus_model_active_requests{{model="{ml}"}} 0',
                f'nexus_model_evictions_total{{model="{ml}"}} 0',
                f'nexus_model_load_seconds{{model="{ml}"}} 0.000000',
            ])
        return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        active_pool: NexusModelPool | None = app.state.pool
        if active_pool is not None:
            models = [active_pool.slot_info(sl) for sl in active_pool.slots()]
            return {"object": "list", "data": models}
        now = int(time.time())
        rt = _collect_runtime_telemetry()
        models = [
            {
                "id": app.state.model_name,
                "object": "model",
                "created": now,
                "owned_by": "nexus",
                "loaded": app.state.backend is not None,
                "active_requests": 0,
                "fidelity_mode": rt["fidelity_mode"],
                "est_ram_bytes": 0,
                "est_vram_bytes": 0,
                "capabilities": {
                    "text": True,
                    "tools": True,
                    "vision": app.state.vision_accelerator is not None,
                    "image_generation": app.state.diffusion_backend is not None,
                    "audio_transcription": app.state.audio_backend is not None,
                },
            }
        ]
        return {"object": "list", "data": models}

    @app.post("/v1/models/load")
    async def admin_load_model(request: Request) -> Any:
        active_pool: NexusModelPool | None = app.state.pool
        if active_pool is None:
            return JSONResponse(
                status_code=501,
                content={"error": {"type": "not_implemented", "message": "No NexusModelPool attached."}},
            )
        body = await request.json()
        model_id = str(body.get("model") or body.get("id") or "").strip()
        try:
            slot = await active_pool.load_model(model_id)
        except ModelNotFoundError as exc:
            return JSONResponse(status_code=404, content={"error": {"type": "model_not_found", "message": str(exc)}})
        except PoolExhaustedError as exc:
            return JSONResponse(
                status_code=503,
                content={"error": {"type": "pool_exhausted", "message": str(exc)}},
                headers={"Retry-After": "1"},
            )
        return active_pool.slot_info(slot)

    @app.post("/v1/models/prefetch")
    async def admin_prefetch_model(request: Request) -> Any:
        active_pool: NexusModelPool | None = app.state.pool
        if active_pool is None:
            return JSONResponse(
                status_code=501,
                content={"error": {"type": "not_implemented", "message": "No NexusModelPool attached."}},
            )
        body = await request.json()
        model_id = str(body.get("model") or body.get("id") or "").strip()
        try:
            info = active_pool.prefetch_model(model_id)
        except ModelNotFoundError as exc:
            return JSONResponse(status_code=404, content={"error": {"type": "model_not_found", "message": str(exc)}})
        return JSONResponse(status_code=202, content=info)

    @app.post("/v1/models/unload")
    async def admin_unload_model(request: Request) -> Any:
        active_pool: NexusModelPool | None = app.state.pool
        if active_pool is None:
            return JSONResponse(
                status_code=501,
                content={"error": {"type": "not_implemented", "message": "No NexusModelPool attached."}},
            )
        body = await request.json()
        model_id = str(body.get("model") or body.get("id") or "").strip()
        force = bool(body.get("force", False))
        try:
            unloaded = await active_pool.unload_model(model_id, force=force)
        except ModelNotFoundError as exc:
            return JSONResponse(status_code=404, content={"error": {"type": "model_not_found", "message": str(exc)}})
        return {"model": model_id, "unloaded": unloaded}

    @app.get("/v1/models/{model_id}")
    async def get_model_detail(model_id: str) -> Any:
        active_pool: NexusModelPool | None = app.state.pool
        if active_pool is not None:
            try:
                slot = active_pool.resolve(model_id)
            except ModelNotFoundError as exc:
                return JSONResponse(status_code=404, content={"error": {"type": "model_not_found", "message": str(exc)}})
            return active_pool.slot_info(slot)
        if model_id != app.state.model_name:
            return JSONResponse(
                status_code=404,
                content={"error": {"type": "model_not_found", "message": f"Unknown model {model_id!r}"}},
            )
        rt = _collect_runtime_telemetry()
        return {
            "id": app.state.model_name,
            "object": "model",
            "owned_by": "nexus",
            "loaded": app.state.backend is not None,
            "active_requests": 0,
            "fidelity_mode": rt["fidelity_mode"],
        }

    @app.get("/v1/nexus/stats")
    async def nexus_stats() -> dict[str, Any]:
        ttft_list = list(ttft_samples_s)
        itl_list = list(itl_samples_s)
        out: dict[str, Any] = {
            "version": __version__,
            "codename": CODENAME,
            "model": app.state.model_name,
            "uptime_s": round(max(0.0, time.time() - started_at), 2),
            "native_lib": native_available,
            "isa": isa_name(),
            "requests": dict(counters),
            "latency": {
                "ttft_p50_ms": round(_percentile(ttft_list, 50.0) * 1000.0, 3),
                "ttft_p95_ms": round(_percentile(ttft_list, 95.0) * 1000.0, 3),
                "itl_p50_ms": round(_percentile(itl_list, 50.0) * 1000.0, 3),
                "itl_p95_ms": round(_percentile(itl_list, 95.0) * 1000.0, 3),
            },
            "runtime": _collect_runtime_telemetry(),
        }
        for label, obj in (
            ("text_backend", app.state.backend),
            ("diffusion", app.state.diffusion_backend),
            ("audio", app.state.audio_backend),
            ("vision", app.state.vision_accelerator),
        ):
            if obj is not None and hasattr(obj, "stats") and callable(obj.stats):
                try:
                    out[label] = obj.stats()
                except Exception as exc:
                    out[label] = {"error": str(exc)}
            else:
                out[label] = {"attached": obj is not None}

        if app.state.vault is not None and hasattr(app.state.vault, "telemetry"):
            try:
                out["vault"] = app.state.vault.telemetry()
            except Exception as exc:
                out["vault"] = {"error": str(exc)}
        if app.state.cloud_cube is not None and hasattr(app.state.cloud_cube, "snapshot"):
            try:
                out["mesh"] = app.state.cloud_cube.snapshot()
            except Exception as exc:
                out["mesh"] = {"error": str(exc)}
        elif app.state.coordinator is not None and hasattr(app.state.coordinator, "wire_stats"):
            try:
                out["mesh"] = app.state.coordinator.wire_stats()
            except Exception as exc:
                out["mesh"] = {"error": str(exc)}

        be_stats = out.get("text_backend") if isinstance(out.get("text_backend"), dict) else {}
        fc_out = be_stats.get("fidelity_certificate")
        if fc_out is None:
            state_fc = getattr(app.state, "fidelity_certificate", None) or getattr(app.state.backend, "fidelity_certificate", None)
            if isinstance(state_fc, dict):
                fc_out = state_fc
            elif hasattr(state_fc, "to_dict") and callable(state_fc.to_dict):
                try:
                    fc_out = state_fc.to_dict()
                except Exception as exc:
                    fc_out = {"error": str(exc)}
            else:
                fc_out = {"available": False, "mode": out["runtime"]["fidelity_mode"]}
        out["fidelity_certificate"] = fc_out

        kv_disk_out = be_stats.get("kv_disk")
        if kv_disk_out is None:
            state_kvd = getattr(app.state, "kv_disk", None)
            if isinstance(state_kvd, dict):
                kv_disk_out = state_kvd
            elif state_kvd is not None and hasattr(state_kvd, "stats") and callable(state_kvd.stats):
                try:
                    kv_disk_out = state_kvd.stats()
                except Exception as exc:
                    kv_disk_out = {"error": str(exc)}
            else:
                kv_disk_out = {"available": False, "crc32_failures_total": out["runtime"]["kv_crc32_failures_total"]}
        out["kv_disk"] = kv_disk_out

        dg_raw = be_stats.get("degeneration_guard")
        if not isinstance(dg_raw, dict):
            dg_raw = be_stats.get("guard")
        dg_be = dg_raw if isinstance(dg_raw, dict) else {}
        dg_out = dict(dg_be)
        dg_out.setdefault("available", _degeneration_guard_available())
        dg_out["events_total"] = out["runtime"]["degeneration_events_total"]
        out["degeneration_guard"] = dg_out
        active_pool: NexusModelPool | None = app.state.pool
        if active_pool is not None:
            out["models"] = {sl.spec.id: active_pool.slot_info(sl) for sl in active_pool.slots()}
            out["pool"] = {
                "max_ram_bytes": active_pool.max_ram_bytes,
                "used_ram_bytes": active_pool.used_ram_bytes(),
                "max_vram_bytes": active_pool.max_vram_bytes,
                "used_vram_bytes": active_pool.used_vram_bytes(),
                "max_loaded": active_pool.max_loaded,
                "loaded_count": active_pool.loaded_count(),
                "eviction_policy": active_pool.eviction_policy,
            }
        return out

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest) -> Any:
        active_pool: NexusModelPool | None = app.state.pool
        target_slot: ModelSlot | None = None
        if active_pool is not None:
            try:
                target_slot = active_pool.resolve(req.model, "llm")
            except ModelNotFoundError as exc:
                return JSONResponse(status_code=404, content={"error": {"type": "model_not_found", "message": str(exc)}})
            model_id = target_slot.spec.id
            target_slot.counters["chat_requests"] += 1
        else:
            model_id = req.model or app.state.model_name
        counters["chat_requests"] += 1
        msgs = [m.model_dump(exclude_none=True) for m in req.messages]
        created = int(time.time())
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        prompt_tok = _estimate_tokens(" ".join(_flatten_content(m.get("content", "")) for m in msgs))
        options: dict[str, Any] = {
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "top_p": req.top_p,
            "seed": req.seed,
            "stop": req.stop,
            "tools": req.tools,
            "tool_choice": req.tool_choice,
            "parallel_tool_calls": req.parallel_tool_calls,
            "response_format": req.response_format,
        }
        include_usage = bool((req.stream_options or {}).get("include_usage", False))

        if req.stream:
            sse_headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
            stops_list = (
                [req.stop]
                if isinstance(req.stop, str) and req.stop
                else [str(s) for s in (req.stop or []) if s]
            )
            max_stop_len = max((len(s) for s in stops_list), default=0)

            lease_cm = active_pool.acquire(model_id, "llm") if active_pool is not None else None
            lease = None
            if lease_cm is not None:
                try:
                    lease = await lease_cm.__aenter__()
                except PoolExhaustedError as exc:
                    return JSONResponse(
                        status_code=503,
                        content={"error": {"type": "pool_exhausted", "message": str(exc)}},
                        headers={"Retry-After": "1"},
                    )

            async def _sse_openai() -> AsyncIterator[str]:
                t_start = time.perf_counter()
                t_prev: float | None = None
                emitted_text = ""
                emitted_calls: list[dict[str, Any]] = []
                comp_tok = 0
                finish_reason = "stop"
                backend_finish_reason: str | None = None
                stop_hit = False
                pending = ""

                try:
                    eff_be = lease.handle if lease is not None else app.state.backend
                    use_server_guard = not _backend_has_guard(eff_be)
                    guard = _try_create_degeneration_guard() if use_server_guard else None

                    first_chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(first_chunk)}\n\n"

                    async for ev in _stream_backend_tokens(eff_be, msgs, options=options):
                        now = time.perf_counter()
                        if t_prev is None:
                            dt = max(0.0, now - t_start)
                            ttft_samples_s.append(dt)
                            if lease is not None:
                                lease.slot.ttft_s.append(dt)
                        else:
                            dt = max(0.0, now - t_prev)
                            itl_samples_s.append(dt)
                            if lease is not None:
                                lease.slot.itl_s.append(dt)
                        t_prev = now

                        ev_fr = ev.get("finish_reason")
                        if ev_fr:
                            backend_finish_reason = str(ev_fr)

                        tok = ev.get("token")
                        if tok:
                            piece = str(tok)
                            if use_server_guard:
                                triggered, reason, _trim = _guard_observe_chunk(
                                    guard, piece, token_id=ev.get("token_id")
                                )
                                if triggered:
                                    counters["degeneration_events_total"] += 1
                                    if lease is not None:
                                        lease.slot.counters["degeneration_events_total"] += 1
                                    finish_reason = f"degeneration_guard:{reason}"
                                    break
                            if stops_list:
                                pending += piece
                                cut_pos: int | None = None
                                for s in stops_list:
                                    idx = pending.find(s)
                                    if idx >= 0 and (cut_pos is None or idx < cut_pos):
                                        cut_pos = idx
                                if cut_pos is not None:
                                    flush_piece = pending[:cut_pos]
                                    pending = ""
                                    stop_hit = True
                                elif len(pending) >= max_stop_len:
                                    keep = max(0, max_stop_len - 1)
                                    flush_piece = pending[: len(pending) - keep]
                                    pending = pending[len(pending) - keep :]
                                else:
                                    flush_piece = ""
                            else:
                                flush_piece = piece
                            if flush_piece:
                                emitted_text += flush_piece
                                comp_tok += 1
                                payload = {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_id,
                                    "choices": [{"index": 0, "delta": {"content": flush_piece}, "finish_reason": None}],
                                }
                                yield f"data: {json.dumps(payload)}\n\n"
                            if stop_hit:
                                finish_reason = "stop"
                                break

                        if ev.get("tool_calls"):
                            calls = _normalize_tool_calls(ev["tool_calls"])
                            emitted_calls.extend(calls)
                            payload = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": {"tool_calls": calls}, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(payload)}\n\n"

                    if pending and not stop_hit and not finish_reason.startswith("degeneration_guard:"):
                        emitted_text += pending
                        comp_tok += 1
                        payload = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {"content": pending}, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(payload)}\n\n"

                    counters["tokens_generated_total"] += comp_tok
                    if lease is not None:
                        lease.slot.counters["tokens_generated_total"] += comp_tok
                    if not finish_reason.startswith("degeneration_guard:") and not stop_hit:
                        if backend_finish_reason:
                            finish_reason = backend_finish_reason
                        elif emitted_calls:
                            finish_reason = "tool_calls"
                        else:
                            finish_reason = "stop"
                    end_chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    }
                    yield f"data: {json.dumps(end_chunk)}\n\n"

                    if include_usage:
                        usage_chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": prompt_tok,
                                "completion_tokens": max(comp_tok, _estimate_tokens(emitted_text)),
                                "total_tokens": prompt_tok + max(comp_tok, _estimate_tokens(emitted_text)),
                            },
                        }
                        yield f"data: {json.dumps(usage_chunk)}\n\n"
                    yield "data: [DONE]\n\n"
                finally:
                    if lease_cm is not None:
                        await lease_cm.__aexit__(None, None, None)

            return StreamingResponse(_sse_openai(), media_type="text/event-stream", headers=sse_headers)

        t0 = time.perf_counter()
        if active_pool is not None:
            try:
                async with active_pool.acquire(model_id, "llm") as lease:
                    eff_be = lease.handle
                    result = await _call_text_backend(eff_be, msgs, options=options)
                    dt0 = max(0.0, time.perf_counter() - t0)
                    ttft_samples_s.append(dt0)
                    lease.slot.ttft_s.append(dt0)
                    text, finish_reason = _apply_stop(result["text"], req.stop)
                    if not _backend_has_guard(eff_be):
                        guard = _try_create_degeneration_guard()
                        triggered, reason, safe_text = _guard_check_text(guard, text)
                        if triggered:
                            counters["degeneration_events_total"] += 1
                            lease.slot.counters["degeneration_events_total"] += 1
                            text = safe_text
                            finish_reason = f"degeneration_guard:{reason}"
                    tool_calls = result["tool_calls"]
                    comp_tok = _estimate_tokens(text) + len(tool_calls)
                    lease.slot.counters["tokens_generated_total"] += comp_tok
            except PoolExhaustedError as exc:
                return JSONResponse(
                    status_code=503,
                    content={"error": {"type": "pool_exhausted", "message": str(exc)}},
                    headers={"Retry-After": "1"},
                )
        else:
            result = await _call_text_backend(app.state.backend, msgs, options=options)
            ttft_samples_s.append(max(0.0, time.perf_counter() - t0))
            text, finish_reason = _apply_stop(result["text"], req.stop)
            if not _backend_has_guard(app.state.backend):
                guard = _try_create_degeneration_guard()
                triggered, reason, safe_text = _guard_check_text(guard, text)
                if triggered:
                    counters["degeneration_events_total"] += 1
                    text = safe_text
                    finish_reason = f"degeneration_guard:{reason}"
            tool_calls = result["tool_calls"]
            comp_tok = _estimate_tokens(text) + len(tool_calls)

        message: dict[str, Any] = {"role": "assistant", "content": text if (text or not tool_calls) else None}
        if tool_calls:
            message["tool_calls"] = [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": tc["function"],
                }
                for tc in tool_calls
            ]
            if not finish_reason.startswith("degeneration_guard:"):
                finish_reason = "tool_calls"

        counters["tokens_generated_total"] += comp_tok
        return {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tok,
                "completion_tokens": comp_tok,
                "total_tokens": prompt_tok + comp_tok,
            },
        }

    @app.post("/v1/messages")
    async def anthropic_messages(req: AnthropicMessagesRequest) -> Any:
        active_pool: NexusModelPool | None = app.state.pool
        if active_pool is not None:
            try:
                target_slot = active_pool.resolve(req.model, "llm")
            except ModelNotFoundError as exc:
                return JSONResponse(status_code=404, content={"error": {"type": "model_not_found", "message": str(exc)}})
            model_id = target_slot.spec.id
            target_slot.counters["messages_requests"] += 1
        else:
            model_id = req.model or app.state.model_name
        counters["messages_requests"] += 1
        msgs: list[dict[str, Any]] = []
        if req.system:
            msgs.append({"role": "system", "content": _flatten_content(req.system)})
        msgs.extend(req.messages)
        msg_id = f"msg_{uuid.uuid4().hex[:16]}"
        prompt_tok = _estimate_tokens(" ".join(_flatten_content(m.get("content", "")) for m in msgs))
        options: dict[str, Any] = {
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "top_p": req.top_p,
            "stop": req.stop_sequences,
            "tools": req.tools,
            "tool_choice": req.tool_choice,
        }

        if req.stream:
            sse_headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
            stops_list = [str(s) for s in (req.stop_sequences or []) if s]
            max_stop_len = max((len(s) for s in stops_list), default=0)

            lease_cm = active_pool.acquire(model_id, "llm") if active_pool is not None else None
            lease = None
            if lease_cm is not None:
                try:
                    lease = await lease_cm.__aenter__()
                except PoolExhaustedError as exc:
                    return JSONResponse(
                        status_code=503,
                        content={"error": {"type": "pool_exhausted", "message": str(exc)}},
                        headers={"Retry-After": "1"},
                    )

            async def _sse_anthropic() -> AsyncIterator[str]:
                t_start = time.perf_counter()
                t_prev: float | None = None
                start_ev = {
                    "type": "message_start",
                    "message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": model_id,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": prompt_tok, "output_tokens": 0},
                    },
                }
                yield f"event: message_start\ndata: {json.dumps(start_ev)}\n\n"
                yield f"event: ping\ndata: {json.dumps({'type': 'ping'})}\n\n"

                eff_be = lease.handle if lease is not None else app.state.backend
                stream_iter = _stream_backend_tokens(eff_be, msgs, options=options).__aiter__()
                emitted_text = ""
                tool_calls_acc: list[dict[str, Any]] = []
                text_block_open = False
                blk_idx = 0
                comp_tok = 0
                use_server_guard = not _backend_has_guard(eff_be)
                guard = _try_create_degeneration_guard() if use_server_guard else None
                degen_stop_reason: str | None = None
                backend_finish_reason: str | None = None
                stop_seq_hit: str | None = None
                pending = ""

                _END = object()

                async def _next_ev() -> Any:
                    try:
                        return await stream_iter.__anext__()
                    except StopAsyncIteration:
                        return _END

                next_task: asyncio.Task[Any] | None = None
                ping_wait_s = max(0.1, float(ping_interval_s))
                try:
                    while True:
                        if next_task is None:
                            next_task = asyncio.create_task(_next_ev())
                        done_set, _ = await asyncio.wait({next_task}, timeout=ping_wait_s)
                        if not done_set:
                            yield f"event: ping\ndata: {json.dumps({'type': 'ping'})}\n\n"
                            continue
                        ev = next_task.result()
                        next_task = None
                        if ev is _END:
                            break

                        now = time.perf_counter()
                        if t_prev is None:
                            dt = max(0.0, now - t_start)
                            ttft_samples_s.append(dt)
                            if lease is not None:
                                lease.slot.ttft_s.append(dt)
                        else:
                            dt = max(0.0, now - t_prev)
                            itl_samples_s.append(dt)
                            if lease is not None:
                                lease.slot.itl_s.append(dt)
                        t_prev = now

                        ev_fr = ev.get("finish_reason")
                        if ev_fr:
                            backend_finish_reason = str(ev_fr)

                        tok = ev.get("token")
                        if tok:
                            piece = str(tok)
                            if use_server_guard:
                                triggered, reason, _trim = _guard_observe_chunk(
                                    guard, piece, token_id=ev.get("token_id")
                                )
                                if triggered:
                                    counters["degeneration_events_total"] += 1
                                    if lease is not None:
                                        lease.slot.counters["degeneration_events_total"] += 1
                                    degen_stop_reason = f"degeneration_guard:{reason}"
                                    break
                            if stops_list:
                                pending += piece
                                cut_pos: int | None = None
                                matched_s: str | None = None
                                for s in stops_list:
                                    idx = pending.find(s)
                                    if idx >= 0 and (cut_pos is None or idx < cut_pos):
                                        cut_pos = idx
                                        matched_s = s
                                if cut_pos is not None:
                                    flush_piece = pending[:cut_pos]
                                    pending = ""
                                    stop_seq_hit = matched_s
                                elif len(pending) >= max_stop_len:
                                    keep = max(0, max_stop_len - 1)
                                    flush_piece = pending[: len(pending) - keep]
                                    pending = pending[len(pending) - keep :]
                                else:
                                    flush_piece = ""
                            else:
                                flush_piece = piece
                            if flush_piece:
                                if not text_block_open:
                                    cb_start = {
                                        "type": "content_block_start",
                                        "index": blk_idx,
                                        "content_block": {"type": "text", "text": ""},
                                    }
                                    yield f"event: content_block_start\ndata: {json.dumps(cb_start)}\n\n"
                                    text_block_open = True
                                emitted_text += flush_piece
                                comp_tok += 1
                                cb_delta = {
                                    "type": "content_block_delta",
                                    "index": blk_idx,
                                    "delta": {"type": "text_delta", "text": flush_piece},
                                }
                                yield f"event: content_block_delta\ndata: {json.dumps(cb_delta)}\n\n"
                            if stop_seq_hit is not None:
                                break

                        if ev.get("tool_calls"):
                            tool_calls_acc.extend(_normalize_tool_calls(ev["tool_calls"]))

                    if pending and stop_seq_hit is None and degen_stop_reason is None:
                        if not text_block_open:
                            cb_start = {
                                "type": "content_block_start",
                                "index": blk_idx,
                                "content_block": {"type": "text", "text": ""},
                            }
                            yield f"event: content_block_start\ndata: {json.dumps(cb_start)}\n\n"
                            text_block_open = True
                        emitted_text += pending
                        comp_tok += 1
                        cb_delta = {
                            "type": "content_block_delta",
                            "index": blk_idx,
                            "delta": {"type": "text_delta", "text": pending},
                        }
                        yield f"event: content_block_delta\ndata: {json.dumps(cb_delta)}\n\n"
                finally:
                    if next_task is not None and not next_task.done():
                        next_task.cancel()
                        try:
                            await next_task
                        except (asyncio.CancelledError, StopAsyncIteration, Exception):
                            pass
                    aclose = getattr(stream_iter, "aclose", None)
                    if callable(aclose):
                        try:
                            await aclose()
                        except Exception:
                            pass
                    if lease_cm is not None:
                        await lease_cm.__aexit__(None, None, None)

                if text_block_open:
                    yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': blk_idx})}\n\n"
                    blk_idx += 1

                tool_blocks = _openai_calls_to_anthropic_blocks(tool_calls_acc)
                if not text_block_open and not tool_blocks:
                    cb_start = {
                        "type": "content_block_start",
                        "index": blk_idx,
                        "content_block": {"type": "text", "text": ""},
                    }
                    yield f"event: content_block_start\ndata: {json.dumps(cb_start)}\n\n"
                    yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': blk_idx})}\n\n"
                    blk_idx += 1

                for tb in tool_blocks:
                    comp_tok += 1
                    cb_start = {
                        "type": "content_block_start",
                        "index": blk_idx,
                        "content_block": {"type": "tool_use", "id": tb["id"], "name": tb["name"], "input": {}},
                    }
                    yield f"event: content_block_start\ndata: {json.dumps(cb_start)}\n\n"
                    cb_delta = {
                        "type": "content_block_delta",
                        "index": blk_idx,
                        "delta": {"type": "input_json_delta", "partial_json": json.dumps(tb["input"])},
                    }
                    yield f"event: content_block_delta\ndata: {json.dumps(cb_delta)}\n\n"
                    yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': blk_idx})}\n\n"
                    blk_idx += 1

                counters["tokens_generated_total"] += comp_tok
                if lease is not None:
                    lease.slot.counters["tokens_generated_total"] += comp_tok
                if degen_stop_reason is not None:
                    stop_reason = degen_stop_reason
                elif stop_seq_hit is not None:
                    stop_reason = "stop_sequence"
                elif backend_finish_reason is not None:
                    stop_reason = "max_tokens" if backend_finish_reason == "length" else backend_finish_reason
                else:
                    stop_reason = "tool_use" if tool_blocks else "end_turn"
                msg_delta = {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": stop_seq_hit},
                    "usage": {"output_tokens": comp_tok},
                }
                yield f"event: message_delta\ndata: {json.dumps(msg_delta)}\n\n"
                yield f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"

            return StreamingResponse(_sse_anthropic(), media_type="text/event-stream", headers=sse_headers)

        t0 = time.perf_counter()
        if active_pool is not None:
            try:
                async with active_pool.acquire(model_id, "llm") as lease:
                    eff_be = lease.handle
                    res = await _call_text_backend(eff_be, msgs, options=options)
                    dt0 = max(0.0, time.perf_counter() - t0)
                    ttft_samples_s.append(dt0)
                    lease.slot.ttft_s.append(dt0)
                    text, _ = _apply_stop(res["text"], req.stop_sequences)
                    stop_reason_ns: str | None = None
                    if not _backend_has_guard(eff_be):
                        guard = _try_create_degeneration_guard()
                        triggered, reason, safe_text = _guard_check_text(guard, text)
                        if triggered:
                            counters["degeneration_events_total"] += 1
                            lease.slot.counters["degeneration_events_total"] += 1
                            text = safe_text
                            stop_reason_ns = f"degeneration_guard:{reason}"
                    tool_blocks = _openai_calls_to_anthropic_blocks(res["tool_calls"])
                    comp_tok = _estimate_tokens(text) + len(tool_blocks)
                    lease.slot.counters["tokens_generated_total"] += comp_tok
            except PoolExhaustedError as exc:
                return JSONResponse(
                    status_code=503,
                    content={"error": {"type": "pool_exhausted", "message": str(exc)}},
                    headers={"Retry-After": "1"},
                )
        else:
            res = await _call_text_backend(app.state.backend, msgs, options=options)
            ttft_samples_s.append(max(0.0, time.perf_counter() - t0))
            text, _ = _apply_stop(res["text"], req.stop_sequences)
            stop_reason_ns = None
            if not _backend_has_guard(app.state.backend):
                guard = _try_create_degeneration_guard()
                triggered, reason, safe_text = _guard_check_text(guard, text)
                if triggered:
                    counters["degeneration_events_total"] += 1
                    text = safe_text
                    stop_reason_ns = f"degeneration_guard:{reason}"
            tool_blocks = _openai_calls_to_anthropic_blocks(res["tool_calls"])
            comp_tok = _estimate_tokens(text) + len(tool_blocks)
        content_blocks: list[dict[str, Any]] = []
        if text or not tool_blocks:
            content_blocks.append({"type": "text", "text": text})
        content_blocks.extend(tool_blocks)
        counters["tokens_generated_total"] += comp_tok
        return {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model_id,
            "content": content_blocks,
            "stop_reason": stop_reason_ns or ("tool_use" if tool_blocks else "end_turn"),
            "stop_sequence": None,
            "usage": {"input_tokens": prompt_tok, "output_tokens": comp_tok},
        }

    @app.post("/v1/images/generations")
    async def image_generations(req: ImageGenerationRequest) -> Any:
        counters["image_requests"] += 1
        active_pool: NexusModelPool | None = app.state.pool

        async def _invoke_diff(diff_be: Any) -> Any:
            if hasattr(diff_be, "generate_images"):
                fn = diff_be.generate_images
                kw = {
                    "prompt": req.prompt,
                    "n": req.n,
                    "size": req.size,
                    "steps": req.steps,
                    "guidance_scale": req.guidance_scale,
                    "response_format": req.response_format,
                }
                res = await fn(**kw) if inspect.iscoroutinefunction(fn) else await asyncio.to_thread(fn, **kw)
            elif callable(diff_be):
                res = await diff_be(req.model_dump()) if inspect.iscoroutinefunction(diff_be) else await asyncio.to_thread(diff_be, req.model_dump())
            else:
                return JSONResponse(
                    status_code=501,
                    content={"error": {"type": "invalid_backend", "message": "Diffusion backend is not callable."}},
                )
            if inspect.isawaitable(res):
                res = await res
            return res if isinstance(res, dict) else {"created": int(time.time()), "data": res}

        if active_pool is not None and (req.model is not None or app.state.diffusion_backend is None):
            try:
                slot = active_pool.resolve(req.model, "diffusion")
            except ModelNotFoundError as exc:
                if req.model is not None:
                    return JSONResponse(status_code=404, content={"error": {"type": "model_not_found", "message": str(exc)}})
                slot = None
            if slot is not None and slot.spec.modality == "diffusion":
                slot.counters["image_requests"] += 1
                try:
                    async with active_pool.acquire(slot.spec.id, "diffusion") as lease:
                        return await _invoke_diff(lease.handle)
                except PoolExhaustedError as exc:
                    return JSONResponse(
                        status_code=503,
                        content={"error": {"type": "pool_exhausted", "message": str(exc)}},
                        headers={"Retry-After": "1"},
                    )

        diff_be = app.state.diffusion_backend
        if diff_be is None:
            return JSONResponse(
                status_code=501,
                content={
                    "error": {
                        "type": "not_implemented",
                        "message": "No diffusion backend attached to this NEXUS server.",
                    }
                },
            )
        return await _invoke_diff(diff_be)

    @app.post("/v1/audio/transcriptions")
    async def audio_transcriptions(request: Request) -> Any:
        counters["audio_requests"] += 1
        active_pool: NexusModelPool | None = app.state.pool
        ct = (request.headers.get("content-type") or "").lower()
        file_obj: Any = None
        model: str | None = request.query_params.get("model")
        language: str | None = request.query_params.get("language")
        filename = request.query_params.get("filename") or "audio.wav"
        if "multipart/form-data" in ct or "application/x-www-form-urlencoded" in ct:
            try:
                form = await request.form()
            except (RuntimeError, ImportError, AssertionError):
                return JSONResponse(
                    status_code=501,
                    content={
                        "error": {
                            "type": "missing_dependency",
                            "message": "Multipart form upload requires python-multipart (`pip install python-multipart`).",
                        }
                    },
                )
            file_obj = form.get("file")
            if form.get("model") is not None:
                model = str(form.get("model"))
            if form.get("language") is not None:
                language = str(form.get("language"))
        if file_obj is not None and hasattr(file_obj, "read"):
            raw_audio = await file_obj.read()
            if getattr(file_obj, "filename", None):
                filename = str(file_obj.filename)
        elif isinstance(file_obj, (bytes, bytearray)):
            raw_audio = bytes(file_obj)
        else:
            raw_audio = await request.body()

        async def _invoke_aud(aud_be: Any) -> Any:
            if hasattr(aud_be, "transcribe"):
                fn = aud_be.transcribe
                kw = {"filename": filename, "model": model, "language": language}
                res = await fn(raw_audio, **kw) if inspect.iscoroutinefunction(fn) else await asyncio.to_thread(fn, raw_audio, **kw)
            elif callable(aud_be):
                kw = {"filename": filename, "model": model, "language": language}
                res = await aud_be(raw_audio, **kw) if inspect.iscoroutinefunction(aud_be) else await asyncio.to_thread(aud_be, raw_audio, **kw)
            else:
                return JSONResponse(
                    status_code=501,
                    content={"error": {"type": "invalid_backend", "message": "Audio backend is not callable."}},
                )
            if inspect.isawaitable(res):
                res = await res
            return res if isinstance(res, dict) else {"text": str(res)}

        if active_pool is not None and (model is not None or app.state.audio_backend is None):
            try:
                slot = active_pool.resolve(model, "audio")
            except ModelNotFoundError as exc:
                if model is not None:
                    return JSONResponse(status_code=404, content={"error": {"type": "model_not_found", "message": str(exc)}})
                slot = None
            if slot is not None and slot.spec.modality == "audio":
                slot.counters["audio_requests"] += 1
                try:
                    async with active_pool.acquire(slot.spec.id, "audio") as lease:
                        return await _invoke_aud(lease.handle)
                except PoolExhaustedError as exc:
                    return JSONResponse(
                        status_code=503,
                        content={"error": {"type": "pool_exhausted", "message": str(exc)}},
                        headers={"Retry-After": "1"},
                    )

        aud_be = app.state.audio_backend
        if aud_be is None:
            return JSONResponse(
                status_code=501,
                content={
                    "error": {
                        "type": "not_implemented",
                        "message": "No audio transcription backend attached to this NEXUS server.",
                    }
                },
            )
        return await _invoke_aud(aud_be)

    @app.post("/v1/onnx/infer")
    async def onnx_infer(req: OnnxInferRequest) -> Any:
        counters["onnx_requests"] += 1
        active_pool: NexusModelPool | None = app.state.pool
        has_ort = importlib.util.find_spec("onnxruntime") is not None

        def _jsonable(val: Any) -> Any:
            if hasattr(val, "tolist") and callable(val.tolist):
                return val.tolist()
            if isinstance(val, dict):
                return {str(k): _jsonable(v) for k, v in val.items()}
            if isinstance(val, (list, tuple)):
                return [_jsonable(v) for v in val]
            return val

        if active_pool is None:
            if not has_ort:
                return JSONResponse(
                    status_code=503,
                    content={
                        "error": {
                            "type": "missing_dependency",
                            "message": "onnxruntime is not installed.",
                        }
                    },
                )
            return JSONResponse(
                status_code=501,
                content={"error": {"type": "not_implemented", "message": "No NexusModelPool attached."}},
            )

        try:
            slot = active_pool.resolve(req.model, "onnx")
        except ModelNotFoundError as exc:
            if not has_ort:
                return JSONResponse(
                    status_code=503,
                    content={
                        "error": {
                            "type": "missing_dependency",
                            "message": "onnxruntime is not installed.",
                        }
                    },
                )
            return JSONResponse(
                status_code=404,
                content={"error": {"type": "model_not_found", "message": str(exc)}},
            )

        slot.counters["onnx_requests"] += 1
        try:
            async with active_pool.acquire(req.model, "onnx") as lease:
                handle = lease.handle
                if handle is None:
                    if not has_ort:
                        return JSONResponse(
                            status_code=503,
                            content={
                                "error": {
                                    "type": "missing_dependency",
                                    "message": "onnxruntime is not installed.",
                                }
                            },
                        )
                    return JSONResponse(
                        status_code=501,
                        content={"error": {"type": "invalid_backend", "message": "ONNX model handle is empty."}},
                    )
                if hasattr(handle, "infer"):
                    fn = handle.infer
                    kw = _filter_kwargs(
                        fn,
                        {
                            "inputs": req.inputs,
                            "output_names": req.output_names,
                            "providers": req.providers,
                        },
                    )
                    if "inputs" in kw or (
                        any(p.kind == inspect.Parameter.VAR_KEYWORD for p in inspect.signature(fn).parameters.values())
                    ):
                        res = await fn(**kw) if inspect.iscoroutinefunction(fn) else await asyncio.to_thread(fn, **kw)
                    else:
                        res = await fn(req.inputs) if inspect.iscoroutinefunction(fn) else await asyncio.to_thread(fn, req.inputs)
                elif hasattr(handle, "run"):
                    fn = handle.run
                    res = (
                        await fn(req.output_names, req.inputs)
                        if inspect.iscoroutinefunction(fn)
                        else await asyncio.to_thread(fn, req.output_names, req.inputs)
                    )
                elif callable(handle):
                    res = await handle(req.inputs) if inspect.iscoroutinefunction(handle) else await asyncio.to_thread(handle, req.inputs)
                else:
                    return JSONResponse(
                        status_code=501,
                        content={"error": {"type": "invalid_backend", "message": "ONNX backend is not callable."}},
                    )
                if inspect.isawaitable(res):
                    res = await res
                return {
                    "model": lease.slot.spec.id,
                    "outputs": _jsonable(res),
                }
        except (ImportError, ModuleNotFoundError) as exc:
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "type": "missing_dependency",
                        "message": f"onnxruntime unavailable: {exc}",
                    }
                },
            )
        except PoolExhaustedError as exc:
            return JSONResponse(
                status_code=503,
                content={"error": {"type": "pool_exhausted", "message": str(exc)}},
                headers={"Retry-After": "1"},
            )

    return app


__all__ = [
    "DynamicBatcher",
    "ModelLease",
    "ModelNotFoundError",
    "ModelSlot",
    "ModelSpec",
    "NexusModelPool",
    "OnnxSessionWrapper",
    "PoolExhaustedError",
    "create_app",
]
