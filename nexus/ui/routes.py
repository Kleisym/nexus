"""FastAPI route registration for the NEXUS v51.0 INFINITY Embedded Studio UI & API (14-proof refutation)."""
from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import time
from collections import deque
from pathlib import Path
from typing import Any, AsyncIterator, Mapping

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .._version import CODENAME, VERSION_LABEL, __version__
from ..native_ffi import cloud_available, get_num_threads, isa_name, native_available
from .quant_lab import run_quant_comparison
from .refutation import PROOF_METADATA, run_refutation_suite
from .resources import apply_resource_preset, detect_host, get_resource_status
from .studio import render_studio_html

_STUDIO_CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "connect-src 'self'; "
    "font-src 'self'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'"
)

_SECURITY_HEADERS: dict[str, str] = {
    "Content-Security-Policy": _STUDIO_CSP,
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}


class QuantCompareRequest(BaseModel):
    rows: int = Field(default=128, ge=32, le=1024)
    cols: int = Field(default=512, ge=256, le=2048)
    seed: int = Field(default=42)
    outlier_frac: float = Field(default=0.01, ge=0.0, le=0.1)
    outlier_scale: float = Field(default=15.0, ge=1.0, le=100.0)
    gemm_iters: int = Field(default=3, ge=1, le=20)
    formats: list[str] | None = None

    @field_validator("cols")
    @classmethod
    def _cols_mult_256(cls, v: int) -> int:
        if (int(v) % 256) != 0:
            raise ValueError("cols must be a multiple of 256")
        return int(v)


class RefutationRunRequest(BaseModel):
    seed: int = Field(default=46)
    quick: bool = Field(default=True)
    proofs: list[str] | None = None


class ResourceApplyRequest(BaseModel):
    preset: str | None = None
    cpu_pct: float | None = None
    cpu_threads: int | None = None
    ram_mb: int | None = None
    vram_mb: int | None = None
    gpu_mode: str | None = None
    gpu_split: str | None = None
    priority: str | None = None
    core_policy: str | None = None
    zero_ram_kv: bool | None = None
    dry_run: bool = False
    apply_os_limits: bool = False


class LoraLoadRequest(BaseModel):
    path: str = Field(..., min_length=1)
    scale: float = Field(default=1.0, gt=0.0, le=16.0)
    adapter_id: str | None = None


class AutoPlanRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_path: str = Field(..., min_length=1)
    ram_mb: int | None = Field(default=None, ge=0)
    vram_mb: int | None = Field(default=None, ge=0)
    disk_dir: str | None = Field(default=None)


def _safe_call(obj: Any, attr: str) -> Any | None:
    if obj is None:
        return None
    fn = getattr(obj, attr, None)
    if not callable(fn):
        return None
    try:
        return fn()
    except Exception as exc:
        return {"error": str(exc)}


def _active_lora_backend(app: FastAPI) -> Any | None:
    be = getattr(app.state, "backend", None)
    if be is not None and (hasattr(be, "list_loras") or hasattr(be, "load_lora")):
        return be
    pool = getattr(app.state, "pool", None)
    if pool is not None and hasattr(pool, "slots"):
        try:
            for sl in pool.slots():
                h = getattr(sl, "handle", None)
                if h is not None and (hasattr(h, "list_loras") or hasattr(h, "load_lora")):
                    return h
        except Exception:
            pass
    return None


def _list_loras_info(app: FastAPI) -> dict[str, Any]:
    be = _active_lora_backend(app)
    lora_dir = os.environ.get("NEXUS_LORA_DIR", "").strip()
    if be is None or not callable(getattr(be, "list_loras", None)):
        return {
            "supported": False,
            "loras": [],
            "count": 0,
            "lora_dir_configured": bool(lora_dir),
        }
    try:
        items = list(be.list_loras())
    except Exception as exc:
        return {
            "supported": True,
            "loras": [],
            "count": 0,
            "error": str(exc),
            "lora_dir_configured": bool(lora_dir),
        }
    return {
        "supported": True,
        "loras": items,
        "count": len(items),
        "lora_dir_configured": bool(lora_dir),
    }


def _collect_slots(app: FastAPI) -> list[dict[str, Any]]:
    pool = getattr(app.state, "pool", None)
    if pool is not None and hasattr(pool, "slots"):
        out: list[dict[str, Any]] = []
        try:
            for sl in pool.slots():
                s_info: dict[str, Any] = {
                    "id": sl.spec.id,
                    "modality": sl.spec.modality,
                    "state": sl.state,
                    "active_requests": sl.active_refs,
                    "is_processing": sl.active_refs > 0,
                    "est_ram_bytes": int(sl.spec.est_ram_bytes),
                    "est_vram_bytes": int(sl.spec.est_vram_bytes),
                }
                if getattr(sl, "scheduler", None) is not None:
                    ss = _safe_call(sl.scheduler, "stats")
                    if isinstance(ss, dict):
                        s_info.update(ss)
                out.append(s_info)
        except Exception:
            pass
        return out
    return [
        {
            "id": str(getattr(app.state, "model_name", "nexus-universal")),
            "modality": "llm",
            "state": "loaded" if getattr(app.state, "backend", None) is not None else "mock",
            "active_requests": 0,
            "running_seqs": 0,
            "waiting_seqs": 0,
            "kv_util": 0.0,
            "prefix_hit_ratio": 0.0,
            "is_processing": False,
        }
    ]


def _collect_disk_context_info(app: FastAPI) -> dict[str, Any]:
    be = getattr(app.state, "backend", None)
    dc = getattr(app.state, "kv_disk", None) or getattr(be, "disk_context", None)
    if dc is None:
        return {"attached": False}
    if isinstance(dc, dict):
        return {"attached": True, **dc}
    st = _safe_call(dc, "stats")
    if isinstance(st, dict):
        return {"attached": True, **st}
    return {"attached": True}


def _build_overview_snapshot(app: FastAPI, ctx: Mapping[str, Any]) -> dict[str, Any]:
    started_at = float(ctx.get("started_at", time.time()))
    counters: dict[str, int] = dict(ctx.get("counters") or {})
    ttft_list = list(ctx.get("ttft_samples_s") or ())
    itl_list = list(ctx.get("itl_samples_s") or ())
    pct_fn = ctx.get("percentile")
    if callable(pct_fn):
        ttft_p50 = round(float(pct_fn(ttft_list, 50.0)) * 1000.0, 3)
        ttft_p95 = round(float(pct_fn(ttft_list, 95.0)) * 1000.0, 3)
        itl_p50 = round(float(pct_fn(itl_list, 50.0)) * 1000.0, 3)
        itl_p95 = round(float(pct_fn(itl_list, 95.0)) * 1000.0, 3)
    else:
        ttft_p50 = ttft_p95 = itl_p50 = itl_p95 = 0.0

    rt = _safe_call(ctx.get("collect_runtime_telemetry"), "__call__")
    rt_stats = dict(rt) if isinstance(rt, dict) else {}
    pf_raw = ctx.get("collect_prefill_stats")
    prefill = dict(pf_raw()) if callable(pf_raw) else {"status": "idle"}
    sc_raw = ctx.get("collect_supercluster_status")
    supercluster = dict(sc_raw()) if callable(sc_raw) else {"status": "idle"}

    host = detect_host()
    pool = getattr(app.state, "pool", None)
    pool_info: dict[str, Any] | None = None
    if pool is not None:
        pool_info = {
            "max_ram_bytes": int(pool.max_ram_bytes),
            "used_ram_bytes": int(pool.used_ram_bytes()),
            "max_vram_bytes": int(pool.max_vram_bytes),
            "used_vram_bytes": int(pool.used_vram_bytes()),
            "max_loaded": int(pool.max_loaded),
            "loaded_count": int(pool.loaded_count()),
            "eviction_policy": str(pool.eviction_policy),
        }

    history: deque[dict[str, Any]] = getattr(app.state, "telemetry_history", None)
    if history is None:
        history = deque(maxlen=120)
        app.state.telemetry_history = history

    now = time.time()
    total_tokens = int(counters.get("tokens_generated_total", 0))
    tok_per_s = 0.0
    if history:
        prev = history[-1]
        dt = now - float(prev.get("ts", now))
        d_tok = total_tokens - int(prev.get("tokens_total", total_tokens))
        if dt >= 0.05 and d_tok >= 0:
            tok_per_s = round(float(d_tok) / dt, 2)
    elif itl_p50 > 0.0:
        tok_per_s = round(1000.0 / itl_p50, 2)

    ram_used_mb = max(0, int(host.get("ram_total_mb", 0)) - int(host.get("ram_avail_mb", 0)))
    vram_used_mb = round(float((pool_info or {}).get("used_vram_bytes", 0)) / (1024.0 * 1024.0), 1)

    sample = {
        "ts": round(now, 3),
        "tok_s": tok_per_s,
        "ttft_ms": ttft_p50,
        "itl_ms": itl_p50,
        "ram_used_mb": ram_used_mb,
        "vram_used_mb": vram_used_mb,
        "tokens_total": total_tokens,
        "requests_total": sum(
            int(counters.get(k, 0))
            for k in ("chat_requests", "messages_requests", "responses_requests", "image_requests", "audio_requests", "onnx_requests")
        ),
    }
    history.append(sample)

    vault_obj = getattr(app.state, "vault", None)
    vault_info = _safe_call(vault_obj, "telemetry") if vault_obj is not None else {"attached": False}
    pv_obj = getattr(app.state, "prefix_vault", None)
    pv_info = _safe_call(pv_obj, "stats") if pv_obj is not None else {"available": False}

    out: dict[str, Any] = {
        "version": __version__,
        "codename": CODENAME,
        "version_label": VERSION_LABEL,
        "model": str(getattr(app.state, "model_name", "nexus-universal")),
        "auth_enabled": bool(getattr(app.state, "api_key", "")),
        "uptime_s": round(max(0.0, now - started_at), 2),
        "hardware": {
            "platform": host.get("platform", ""),
            "isa": isa_name(),
            "native_available": bool(native_available),
            "cloud_available": bool(cloud_available),
            "threads": int(get_num_threads()),
            "cpu_count": int(host.get("cpu_count", 1)),
            "ram_total_mb": int(host.get("ram_total_mb", 0)),
            "ram_avail_mb": int(host.get("ram_avail_mb", 0)),
            "ram_used_mb": ram_used_mb,
            "free_disk_bytes": int(host.get("free_disk_bytes", 0)),
        },
        "counters": counters,
        "latency": {
            "ttft_p50_ms": ttft_p50,
            "ttft_p95_ms": ttft_p95,
            "itl_p50_ms": itl_p50,
            "itl_p95_ms": itl_p95,
        },
        "runtime": rt_stats,
        "prefill": prefill,
        "supercluster": supercluster,
        "slots": _collect_slots(app),
        "pool": pool_info,
        "prefix_vault": pv_info if isinstance(pv_info, dict) else {"available": False},
        "vault": vault_info if isinstance(vault_info, dict) else {"attached": False},
        "disk_context": _collect_disk_context_info(app),
        "loras": _list_loras_info(app),
        "resources": {
            "active_preset": getattr(app.state, "active_resource_preset", None),
            "active_budget": getattr(app.state, "active_resource_budget", None),
            "active_report": getattr(app.state, "active_resource_report", None),
        },
        "latest": sample,
        "history": list(history),
    }

    nr = getattr(app.state, "nexter_runtime", None)
    if nr is not None:
        ns_fn = getattr(nr, "telemetry_snapshot", None) or getattr(nr, "status", None)
        if callable(ns_fn):
            try:
                out["nexter"] = ns_fn()
            except Exception as exc:
                out["nexter"] = {"error": str(exc)}
        else:
            out["nexter"] = {"attached": True}
    return out


def register_studio_routes(
    app: FastAPI,
    ctx: Mapping[str, Any],
    *,
    enable_ui: bool = True,
) -> None:
    """Register Embedded Studio UI routes and `/v1/nexus/*` control-plane endpoints."""
    if enable_ui:
        async def _serve_studio_html() -> HTMLResponse:
            html_doc = render_studio_html(
                version=__version__,
                codename=CODENAME,
                model_name=str(getattr(app.state, "model_name", "nexus-universal")),
                auth_enabled=bool(getattr(app.state, "api_key", "")),
            )
            return HTMLResponse(content=html_doc, status_code=200, headers=_SECURITY_HEADERS)

        app.add_api_route("/", _serve_studio_html, methods=["GET"], include_in_schema=False)
        app.add_api_route("/ui", _serve_studio_html, methods=["GET"], include_in_schema=False)

    @app.get("/v1/nexus/studio/overview")
    async def studio_overview() -> dict[str, Any]:
        return _build_overview_snapshot(app, ctx)

    @app.get("/v1/nexus/events")
    async def studio_events(
        request: Request,
        interval_ms: int = Query(default=1000, ge=50, le=10000),
        max_events: int = Query(default=0, ge=0, le=100000),
    ) -> StreamingResponse:
        sse_headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        wait_s = float(interval_ms) / 1000.0

        async def _event_gen() -> AsyncIterator[str]:
            sent = 0
            while True:
                if await request.is_disconnected():
                    break
                snap = _build_overview_snapshot(app, ctx)
                slim = {
                    "ts": snap["latest"]["ts"],
                    "latest": snap["latest"],
                    "uptime_s": snap["uptime_s"],
                    "counters": snap["counters"],
                    "latency": snap["latency"],
                    "runtime": snap["runtime"],
                    "prefill": snap["prefill"],
                    "supercluster": snap["supercluster"],
                    "slots": snap["slots"],
                    "pool": snap["pool"],
                    "hardware": snap["hardware"],
                    "prefix_vault": snap["prefix_vault"],
                    "vault": snap["vault"],
                    "disk_context": snap["disk_context"],
                    "loras": snap["loras"],
                    "resources": snap["resources"],
                }
                if "nexter" in snap:
                    slim["nexter"] = snap["nexter"]
                yield f"event: telemetry\ndata: {json.dumps(slim)}\n\n"
                sent += 1
                if max_events > 0 and sent >= max_events:
                    break
                slept = 0.0
                step = min(0.05, wait_s)
                while slept < wait_s:
                    if await request.is_disconnected():
                        return
                    await asyncio.sleep(step)
                    slept += step

        return StreamingResponse(_event_gen(), media_type="text/event-stream", headers=sse_headers)

    @app.post("/v1/nexus/quant/compare")
    async def studio_quant_compare(req: QuantCompareRequest) -> Any:
        try:
            result = await asyncio.to_thread(
                run_quant_comparison,
                rows=req.rows,
                cols=req.cols,
                seed=req.seed,
                outlier_frac=req.outlier_frac,
                outlier_scale=req.outlier_scale,
                gemm_iters=req.gemm_iters,
                formats=req.formats,
            )
            return result
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": str(exc)}},
            )

    @app.get("/v1/nexus/refutation/proofs")
    async def studio_refutation_proofs() -> dict[str, Any]:
        items = list(PROOF_METADATA)
        return {
            "count": len(items),
            "proofs": items,
            "default": [m["id"] for m in items],
        }

    @app.post("/v1/nexus/auto-plan")
    async def studio_auto_plan(req: AutoPlanRequest) -> Any:
        raw_path = str(req.model_path).strip()
        if not raw_path or "\x00" in raw_path:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": "model_path must be a non-empty valid path."}},
            )
        disk_dir_clean: str | None = None
        if req.disk_dir is not None:
            cand_dir = str(req.disk_dir).strip()
            if "\x00" in cand_dir:
                return JSONResponse(
                    status_code=400,
                    content={"error": {"type": "invalid_request_error", "message": "disk_dir contains invalid characters."}},
                )
            disk_dir_clean = cand_dir or None

        target = Path(raw_path).expanduser().resolve(strict=False)
        if not target.exists():
            return JSONResponse(
                status_code=404,
                content={"error": {"type": "not_found", "message": f"Model path not found: {target.name}"}},
            )

        try:
            from ..core.auto_tuner import HardwareBudget, UniversalHardwareAutoTuner  # type: ignore[import-not-found]
        except Exception as exc:
            return JSONResponse(
                status_code=501,
                content={"error": {"type": "not_implemented", "message": f"UniversalHardwareAutoTuner unavailable: {exc}"}},
            )

        def _compute_plan() -> dict[str, Any]:
            budget = HardwareBudget.detect(
                ram_mb=(float(req.ram_mb) if req.ram_mb is not None else None),
                vram_mb=(float(req.vram_mb) if req.vram_mb is not None else None),
                disk_dir=disk_dir_clean,
            )
            res = UniversalHardwareAutoTuner.plan(str(target), budget=budget)
            if hasattr(res, "to_dict") and callable(res.to_dict):
                out = dict(res.to_dict())
            elif dataclasses.is_dataclass(res):
                out = dict(dataclasses.asdict(res))
            elif isinstance(res, Mapping):
                out = dict(res)
            else:
                out = {"plan": res}
            out["budget"] = budget.to_dict() if hasattr(budget, "to_dict") else {"ram_mb": budget.ram_mb, "vram_mb": budget.vram_mb, "disk_dir": budget.disk_dir}
            return out

        try:
            plan_payload = await asyncio.to_thread(_compute_plan)
            return {"ok": True, "model_path": str(target), **plan_payload}
        except FileNotFoundError as exc:
            return JSONResponse(
                status_code=404,
                content={"error": {"type": "not_found", "message": str(exc)}},
            )
        except (ValueError, TypeError) as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": str(exc)}},
            )
        except Exception as exc:
            return JSONResponse(
                status_code=500,
                content={"error": {"type": "auto_plan_error", "message": str(exc)}},
            )

    @app.post("/v1/nexus/refutation/run")
    async def studio_refutation_run(req: RefutationRunRequest) -> Any:
        try:
            result = await asyncio.to_thread(
                run_refutation_suite,
                seed=req.seed,
                quick=req.quick,
                proofs=req.proofs,
            )
            return result
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": str(exc)}},
            )

    @app.get("/v1/nexus/resources")
    async def studio_resources_get() -> dict[str, Any]:
        return get_resource_status(app.state)

    @app.post("/v1/nexus/resources")
    async def studio_resources_post(req: ResourceApplyRequest) -> Any:
        overrides = {
            "cpu_pct": req.cpu_pct,
            "cpu_threads": req.cpu_threads,
            "ram_mb": req.ram_mb,
            "vram_mb": req.vram_mb,
            "gpu_mode": req.gpu_mode,
            "gpu_split": req.gpu_split,
            "priority": req.priority,
            "core_policy": req.core_policy,
            "zero_ram_kv": req.zero_ram_kv,
        }
        try:
            report = await asyncio.to_thread(
                apply_resource_preset,
                preset=req.preset,
                overrides=overrides,
                dry_run=req.dry_run,
                apply_os_limits=req.apply_os_limits,
                app_state=app.state,
            )
            return report
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": str(exc)}},
            )

    @app.get("/v1/nexus/loras")
    async def studio_loras_list() -> dict[str, Any]:
        return _list_loras_info(app)

    @app.post("/v1/nexus/loras")
    async def studio_loras_load(req: LoraLoadRequest) -> Any:
        be = _active_lora_backend(app)
        if be is None or not callable(getattr(be, "load_lora", None)):
            return JSONResponse(
                status_code=501,
                content={"error": {"type": "not_implemented", "message": "Attached backend does not support LoRA hot-swap."}},
            )
        raw_path = str(req.path).strip()
        target = Path(raw_path).expanduser().resolve(strict=False)
        if target.suffix.lower() not in (".gguf", ".safetensors"):
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": "LoRA path must end in .gguf or .safetensors."}},
            )
        lora_dir = os.environ.get("NEXUS_LORA_DIR", "").strip()
        if lora_dir:
            base = Path(lora_dir).expanduser().resolve(strict=False)
            try:
                target.relative_to(base)
            except ValueError:
                return JSONResponse(
                    status_code=403,
                    content={"error": {"type": "forbidden", "message": "LoRA path is outside configured NEXUS_LORA_DIR."}},
                )
        if not target.is_file():
            return JSONResponse(
                status_code=404,
                content={"error": {"type": "not_found", "message": f"LoRA adapter file not found: {target.name}"}},
            )
        try:
            matched = await asyncio.to_thread(
                be.load_lora,
                target,
                scale=float(req.scale),
                adapter_id=req.adapter_id,
            )
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "lora_load_error", "message": str(exc)}},
            )
        info = _list_loras_info(app)
        return {
            "ok": True,
            "adapter_id": req.adapter_id or target.stem,
            "matched_targets": int(matched),
            **info,
        }

    @app.delete("/v1/nexus/loras/{adapter_id}")
    async def studio_loras_delete(adapter_id: str) -> Any:
        be = _active_lora_backend(app)
        if be is None or not callable(getattr(be, "unload_lora", None)):
            return JSONResponse(
                status_code=501,
                content={"error": {"type": "not_implemented", "message": "Attached backend does not support LoRA unloading."}},
            )
        removed = bool(be.unload_lora(adapter_id))
        if not removed:
            return JSONResponse(
                status_code=404,
                content={"error": {"type": "not_found", "message": f"LoRA adapter {adapter_id!r} not found."}},
            )
        info = _list_loras_info(app)
        return {"ok": True, "deleted": True, "adapter_id": adapter_id, **info}


__all__ = ["register_studio_routes"]
