"""NEXUS v25.0 Omni-Core — Universal Model-Agnostic FastAPI Server.

Provides OpenAI- and Anthropic-compatible endpoints plus multimodal hooks:
  - GET  /health
  - GET  /v1/models
  - GET  /v1/nexus/stats
  - POST /v1/chat/completions     (OpenAI-compatible, streaming SSE & JSON)
  - POST /v1/messages             (Anthropic-compatible with SSE `event: ping` keepalive)
  - POST /v1/images/generations   (dispatches to attached diffusion backend, else 501)
  - POST /v1/audio/transcriptions (dispatches to attached audio backend, else 501)
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, AsyncIterator

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from ..native_ffi import isa_name, native_available


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------
class ChatMessage(BaseModel):
    role: str
    content: Any


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    max_tokens: int = Field(default=256, ge=1)
    temperature: float = Field(default=0.0, ge=0.0)
    stream: bool = False


class AnthropicMessagesRequest(BaseModel):
    model: str | None = None
    messages: list[dict[str, Any]]
    system: Any = None
    max_tokens: int = Field(default=256, ge=1)
    temperature: float = Field(default=0.0, ge=0.0)
    stream: bool = False


class ImageGenerationRequest(BaseModel):
    model: str | None = None
    prompt: str
    n: int = Field(default=1, ge=1, le=8)
    size: str = "512x512"
    steps: int = Field(default=20, ge=1, le=200)
    guidance_scale: float = Field(default=7.5, ge=1.0)
    response_format: str = "b64_json"


# ---------------------------------------------------------------------------
# Internal content extraction & backend dispatch helpers
# ---------------------------------------------------------------------------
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
    return max(1, len(text.split()))


async def _call_text_backend(
    backend: Any,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    temperature: float,
) -> str:
    """Invoke an attached text backend (sync or async) or emit deterministic echo fallback."""
    if backend is None:
        last_user = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                last_user = _flatten_content(msg.get("content", ""))
                break
        return f"[nexus-universal mock] received {len(messages)} message(s): {last_user[:120]}"

    if hasattr(backend, "generate_chat"):
        res = backend.generate_chat(messages, max_tokens=max_tokens, temperature=temperature)
    elif hasattr(backend, "generate"):
        prompt = "\n".join(f"{m.get('role', 'user')}: {_flatten_content(m.get('content', ''))}" for m in messages)
        res = backend.generate(prompt, max_tokens=max_tokens, temperature=temperature)
    elif callable(backend):
        res = backend(messages, max_tokens=max_tokens, temperature=temperature)
    else:
        raise TypeError("Attached backend must implement generate_chat(), generate(), or __call__()")

    if asyncio.iscoroutine(res):
        res = await res
    if isinstance(res, dict):
        return str(res.get("text", res.get("content", "")))
    return str(res)


def _iter_chunks(text: str, chunk_size: int = 16) -> list[str]:
    if not text:
        return [""]
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def create_app(
    backend: Any = None,
    *,
    model_name: str = "nexus-universal",
    diffusion_backend: Any = None,
    audio_backend: Any = None,
    vision_accelerator: Any = None,
    ping_interval_s: float = 15.0,
) -> FastAPI:
    """Create a configured model-agnostic FastAPI application for NEXUS v25.0."""
    app = FastAPI(title="NEXUS v25.0 Omni-Core API", version="25.0.0")
    started_at = time.time()
    counters: dict[str, Any] = {
        "chat_requests": 0,
        "messages_requests": 0,
        "image_requests": 0,
        "audio_requests": 0,
    }

    app.state.backend = backend
    app.state.diffusion_backend = diffusion_backend
    app.state.audio_backend = audio_backend
    app.state.vision_accelerator = vision_accelerator
    app.state.model_name = model_name

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "engine": "nexus-omni-core",
            "version": "25.0.0",
            "model": app.state.model_name,
            "native_lib": native_available,
            "isa": isa_name(),
            "uptime_s": round(max(0.0, time.time() - started_at), 2),
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        now = int(time.time())
        models = [
            {
                "id": app.state.model_name,
                "object": "model",
                "created": now,
                "owned_by": "nexus",
                "capabilities": {
                    "text": True,
                    "vision": app.state.vision_accelerator is not None,
                    "image_generation": app.state.diffusion_backend is not None,
                    "audio_transcription": app.state.audio_backend is not None,
                },
            }
        ]
        return {"object": "list", "data": models}

    @app.get("/v1/nexus/stats")
    async def nexus_stats() -> dict[str, Any]:
        out: dict[str, Any] = {
            "version": "25.0.0",
            "model": app.state.model_name,
            "uptime_s": round(max(0.0, time.time() - started_at), 2),
            "native_lib": native_available,
            "isa": isa_name(),
            "requests": dict(counters),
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
        return out

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest) -> Any:
        counters["chat_requests"] += 1
        model_id = req.model or app.state.model_name
        msgs = [{"role": m.role, "content": m.content} for m in req.messages]
        created = int(time.time())
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

        if req.stream:
            async def _sse_openai() -> AsyncIterator[str]:
                text = await _call_text_backend(
                    app.state.backend,
                    msgs,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                )
                first_chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(first_chunk)}\n\n"
                for piece in _iter_chunks(text):
                    payload = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
                end_chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(end_chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(_sse_openai(), media_type="text/event-stream")

        text = await _call_text_backend(
            app.state.backend,
            msgs,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
        )
        prompt_tok = _estimate_tokens(" ".join(_flatten_content(m.get("content", "")) for m in msgs))
        comp_tok = _estimate_tokens(text)
        return {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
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
        counters["messages_requests"] += 1
        model_id = req.model or app.state.model_name
        msgs: list[dict[str, Any]] = []
        if req.system:
            msgs.append({"role": "system", "content": _flatten_content(req.system)})
        msgs.extend(req.messages)
        msg_id = f"msg_{uuid.uuid4().hex[:16]}"
        prompt_tok = _estimate_tokens(" ".join(_flatten_content(m.get("content", "")) for m in msgs))

        if req.stream:
            async def _sse_anthropic() -> AsyncIterator[str]:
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

                gen_task = asyncio.create_task(
                    _call_text_backend(
                        app.state.backend,
                        msgs,
                        max_tokens=req.max_tokens,
                        temperature=req.temperature,
                    )
                )
                while not gen_task.done():
                    try:
                        await asyncio.wait_for(asyncio.shield(gen_task), timeout=max(0.1, float(ping_interval_s)))
                    except asyncio.TimeoutError:
                        yield f"event: ping\ndata: {json.dumps({'type': 'ping'})}\n\n"

                text = await gen_task
                comp_tok = _estimate_tokens(text)

                cb_start = {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                }
                yield f"event: content_block_start\ndata: {json.dumps(cb_start)}\n\n"

                for piece in _iter_chunks(text):
                    cb_delta = {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": piece},
                    }
                    yield f"event: content_block_delta\ndata: {json.dumps(cb_delta)}\n\n"

                yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': 0})}\n\n"
                msg_delta = {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": comp_tok},
                }
                yield f"event: message_delta\ndata: {json.dumps(msg_delta)}\n\n"
                yield f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"

            return StreamingResponse(_sse_anthropic(), media_type="text/event-stream")

        text = await _call_text_backend(
            app.state.backend,
            msgs,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
        )
        comp_tok = _estimate_tokens(text)
        return {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model_id,
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": prompt_tok, "output_tokens": comp_tok},
        }

    @app.post("/v1/images/generations")
    async def image_generations(req: ImageGenerationRequest) -> Any:
        counters["image_requests"] += 1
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
        if hasattr(diff_be, "generate_images"):
            res = diff_be.generate_images(
                prompt=req.prompt,
                n=req.n,
                size=req.size,
                steps=req.steps,
                guidance_scale=req.guidance_scale,
                response_format=req.response_format,
            )
        elif callable(diff_be):
            res = diff_be(req.model_dump())
        else:
            return JSONResponse(
                status_code=501,
                content={"error": {"type": "invalid_backend", "message": "Diffusion backend is not callable."}},
            )
        if asyncio.iscoroutine(res):
            res = await res
        return res if isinstance(res, dict) else {"created": int(time.time()), "data": res}

    @app.post("/v1/audio/transcriptions")
    async def audio_transcriptions(
        request: Request,
        file: UploadFile | None = File(default=None),
        model: str | None = Form(default=None),
        language: str | None = Form(default=None),
    ) -> Any:
        counters["audio_requests"] += 1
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
        raw_audio = await file.read() if file is not None else await request.body()
        filename = file.filename if file is not None else "audio.wav"
        if hasattr(aud_be, "transcribe"):
            res = aud_be.transcribe(raw_audio, filename=filename, model=model, language=language)
        elif callable(aud_be):
            res = aud_be(raw_audio, filename=filename, model=model, language=language)
        else:
            return JSONResponse(
                status_code=501,
                content={"error": {"type": "invalid_backend", "message": "Audio backend is not callable."}},
            )
        if asyncio.iscoroutine(res):
            res = await res
        return res if isinstance(res, dict) else {"text": str(res)}

    return app


__all__ = ["create_app"]
