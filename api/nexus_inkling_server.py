"""KOLITI-NEXUS v14 HYPERION — OpenAI-Compatible Local HTTP API Server for Inkling-2-Mini (26B MoE).

100% OUR OWN KOLITI-NEXUS ENGINE (Zero-PyTorch C++20 + OpenCL 2.0 + 100% Lossless Self-Speculation).
Zero quantization, zero quality degradation, zero external draft models (NO strata-inkling.exe, NO llama.cpp, NO Ollama).
Hardware-Adaptive: DXGI+PDH dynamic VRAM budget (0% GTT spill on ANY GPU/desktop) OR pure CPU-only (`--gpu-budget-mb 0`)!

Endpoints:
  GET  /                     Built-in interactive live test console (dark UI + VRAM/RAM telemetry)
  GET  /health               Live engine status, GPU/CPU/Disk cache stats, tok/s, head latency
  GET  /v1/models            OpenAI model list
  POST /v1/chat/completions  OpenAI Chat Completions (stream=true SSE and stream=false JSON)
  POST /v1/completions       OpenAI Text Completions (stream=true SSE and stream=false JSON)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

_NEXUS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _NEXUS_ROOT not in sys.path:
    sys.path.insert(0, _NEXUS_ROOT)

from core.nexus_inkling2 import (  # noqa: E402
    DEFAULT_DLL_PATH,
    DEFAULT_MODEL_DIR,
    TOK_END_MESSAGE,
    TOK_EOS,
    TOK_PAD,
    NexusInkling2Engine,
    parse_inkling_response,
)

MODEL_ID = "inkling-2-mini-nexus"

_INDEX_HTML = """<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>KOLITI-NEXUS v17 SINGULARITY — Inkling-2-Mini Local API</title>
<style>
  :root { --bg:#0b0f17; --card:#131a26; --border:#243045; --acc:#38bdf8; --ok:#34d399; --txt:#e5e7eb; --mut:#94a3b8; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--txt); padding:20px; }
  .wrap { max-width:960px; margin:0 auto; }
  h1 { margin:0 0 6px; font-size:22px; color:#fff; }
  .sub { color:var(--mut); font-size:13px; margin-bottom:16px; }
  .stats { display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:10px; margin-bottom:16px; }
  .stat { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:10px 12px; }
  .stat .k { font-size:11px; color:var(--mut); text-transform:uppercase; }
  .stat .v { font-size:16px; font-weight:700; margin-top:4px; color:var(--acc); }
  .panel { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; }
  #log { min-height:240px; max-height:420px; overflow:auto; padding:10px; background:#090d14; border-radius:8px; border:1px solid var(--border); white-space:pre-wrap; font-family:Consolas,monospace; font-size:13px; line-height:1.5; margin-bottom:12px; }
  .row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
  textarea { width:100%; min-height:70px; background:#090d14; color:var(--txt); border:1px solid var(--border); border-radius:8px; padding:10px; font-family:inherit; font-size:14px; resize:vertical; margin-bottom:10px; }
  select, input[type=number] { background:#090d14; color:var(--txt); border:1px solid var(--border); border-radius:6px; padding:6px 8px; }
  button { background:var(--acc); color:#04111c; border:0; border-radius:8px; padding:8px 18px; font-weight:700; cursor:pointer; }
  button:disabled { opacity:.5; cursor:not-allowed; }
  label { font-size:12px; color:var(--mut); display:flex; gap:6px; align-items:center; }
  .ok { color:var(--ok) !important; }
</style>
</head>
<body>
<div class="wrap">
  <h1>KOLITI-NEXUS v17 SINGULARITY &middot; Inkling-2-Mini (26B MoE)</h1>
  <div class="sub">100% Lossless Zero-Draft-Model C++20 + 170 GB/s T-ColMajor Pair-LUT OpenCL 2.0 + Zero-Fence GPU Self-Speculation (Zero Quantization / Zero Strata / Zero llama.cpp)</div>
  <div class="stats" id="stats">
    <div class="stat"><div class="k">Status</div><div class="v" id="s_status">loading...</div></div>
    <div class="stat"><div class="k">GPU VRAM</div><div class="v" id="s_vram">-</div></div>
    <div class="stat"><div class="k">DDR4 Cache</div><div class="v" id="s_ram">-</div></div>
    <div class="stat"><div class="k">Lossless Spec</div><div class="v" id="s_spec">-</div></div>
    <div class="stat"><div class="k">LM Head</div><div class="v" id="s_head">-</div></div>
    <div class="stat"><div class="k">Last Decode</div><div class="v" id="s_tps">-</div></div>
  </div>
  <div class="panel">
    <div id="log">Ready. Send a prompt to test Inkling-2-Mini via /v1/chat/completions (SSE streaming).</div>
    <textarea id="prompt" placeholder="Напиши промпт... например: Напиши короткую функцию на Python для бинарного поиска."></textarea>
    <div class="row">
      <label>max_tokens <input id="max_tok" type="number" value="64" min="1" max="512" style="width:72px" /></label>
      <label>temp <input id="temp" type="number" value="0.0" step="0.1" min="0" max="2" style="width:64px" /></label>
      <label>thinking
        <select id="effort">
          <option value="none" selected>none (fast)</option>
          <option value="low">low</option>
          <option value="medium">medium</option>
        </select>
      </label>
      <button id="send">Send</button>
    </div>
  </div>
</div>
<script>
async function refreshHealth() {
  try {
    const r = await fetch('/health');
    const j = await r.json();
    const st = document.getElementById('s_status');
    st.textContent = j.ready ? 'ONLINE' : (j.status || 'loading');
    st.className = 'v' + (j.ready ? ' ok' : '');
    if (j.ready) {
      document.getElementById('s_vram').textContent = `${j.gpu_used_mb} MB (${j.gpu_cached_experts} exp)`;
      document.getElementById('s_ram').textContent = `${j.cpu_used_mb} MB (${j.cpu_cached_experts} exp)`;
      document.getElementById('s_spec').textContent = `${(j.spec_accept_rate*100).toFixed(1)}% (${j.spec_avg_tok_per_round} tok/rd)`;
      document.getElementById('s_head').textContent = `${j.last_head_ms} ms`;
      document.getElementById('s_tps').textContent = `${j.last_tok_s} tok/s`;
    }
  } catch(e) {}
}
setInterval(refreshHealth, 2500);
refreshHealth();

document.getElementById('send').onclick = async () => {
  const btn = document.getElementById('send');
  const log = document.getElementById('log');
  const prompt = document.getElementById('prompt').value.trim();
  if (!prompt) return;
  btn.disabled = true;
  log.textContent = `>>> USER: ${prompt}\\n>>> INKLING-2-MINI (NEXUS): `;
  try {
    const resp = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        model: 'inkling-2-mini-nexus',
        messages: [{role: 'user', content: prompt}],
        max_tokens: parseInt(document.getElementById('max_tok').value || '64', 10),
        temperature: parseFloat(document.getElementById('temp').value || '0.0'),
        reasoning_effort: document.getElementById('effort').value,
        stream: true
      })
    });
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      const lines = buf.split('\\n');
      buf = lines.pop();
      for (const ln of lines) {
        if (!ln.startsWith('data: ')) continue;
        const payload = ln.slice(6).trim();
        if (payload === '[DONE]') continue;
        const obj = JSON.parse(payload);
        const delta = obj.choices?.[0]?.delta?.content || '';
        if (delta) { log.textContent += delta; log.scrollTop = log.scrollHeight; }
      }
    }
    refreshHealth();
  } catch (e) {
    log.textContent += `\\n[ERROR] ${e}`;
  } finally {
    btn.disabled = false;
  }
};
</script>
</body>
</html>
"""


class ServerState:
    def __init__(self) -> None:
        self.engine: Optional[NexusInkling2Engine] = None
        self.ready: bool = False
        self.error: Optional[str] = None
        self.started_at: float = time.time()
        self.lock = threading.Lock()
        self.requests_served: int = 0

    def load_engine(
        self,
        model_dir: str,
        dll_path: str,
        gpu_budget_mb: int,
        cpu_budget_mb: int,
        use_spec: bool = True,
        draft_k: int = 16,
        draft_mode: int = 3,
    ) -> None:
        try:
            print(
                f"[NEXUS-API v14 HYPERION] Loading Inkling-2-Mini (gpu_budget={gpu_budget_mb}MB, "
                f"cpu_budget={cpu_budget_mb}MB, lossless_spec={use_spec}, K={draft_k}, mode={draft_mode})...",
                flush=True,
            )
            eng = NexusInkling2Engine(
                model_dir=model_dir,
                dll_path=dll_path,
                gpu_budget_mb=gpu_budget_mb,
                cpu_budget_mb=cpu_budget_mb,
                use_spec=use_spec,
                draft_k=draft_k,
                draft_top_k=4,
                draft_passes=1,
                draft_cache_mode=draft_mode,
            )
            self.engine = eng
            self.ready = True
            print(f"[NEXUS-API] READY in {eng.init_seconds}s | {json.dumps(eng.status_dict())}", flush=True)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()


STATE = ServerState()


class NexusRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        ts = time.strftime("%H:%M:%S")
        print(f"[{ts}] {self.address_string()} {fmt % args}", flush=True)

    def _cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self._cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, code: int, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(code)
        self._cors_headers()
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/":
            self._send_html(200, _INDEX_HTML)
            return
        if path in ("/health", "/v1/nexus/stats"):
            if STATE.error:
                self._send_json(500, {"status": "error", "ready": False, "error": STATE.error})
                return
            if not STATE.ready or STATE.engine is None:
                self._send_json(200, {
                    "status": "loading",
                    "ready": False,
                    "uptime_s": round(time.time() - STATE.started_at, 1),
                    "engine": "KOLITI-NEXUS v15.1 OMNI-HYPERION (100% Lossless Zero-Draft-Model Inkling-2-Mini 26B MoE)",
                    "zero_quantization": True,
                    "zero_strata": True,
                    "zero_draft_model": True,
                })
                return
            st = STATE.engine.status_dict()
            st["status"] = "ok"
            st["ready"] = True
            st["uptime_s"] = round(time.time() - STATE.started_at, 1)
            st["requests_served"] = STATE.requests_served
            self._send_json(200, st)
            return
        if path == "/v1/models":
            self._send_json(200, {
                "object": "list",
                "data": [
                    {
                        "id": MODEL_ID,
                        "object": "model",
                        "created": int(STATE.started_at),
                        "owned_by": "koliti-nexus",
                    }
                ],
            })
            return
        self._send_json(404, {"error": {"message": f"Unknown endpoint: {path}", "type": "not_found"}})

    def _read_json_body(self) -> Optional[dict[str, Any]]:
        clen = int(self.headers.get("Content-Length", "0"))
        if clen <= 0:
            return {}
        raw = self.rfile.read(clen)
        return json.loads(raw.decode("utf-8"))

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if not STATE.ready or STATE.engine is None:
            self._send_json(503, {
                "error": {
                    "message": STATE.error or "KOLITI-NEXUS engine is still loading weights into RX 590 VRAM...",
                    "type": "service_unavailable",
                }
            })
            return
        try:
            req = self._read_json_body() or {}
        except Exception as exc:
            self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}", "type": "invalid_request_error"}})
            return

        if path == "/v1/chat/completions":
            self._handle_chat(req)
        elif path == "/v1/completions":
            self._handle_completion(req)
        else:
            self._send_json(404, {"error": {"message": f"Unknown endpoint: {path}", "type": "not_found"}})

    def _handle_chat(self, req: dict[str, Any]) -> None:
        eng = STATE.engine
        assert eng is not None
        messages = req.get("messages") or []
        if not messages:
            self._send_json(400, {"error": {"message": "messages array is required", "type": "invalid_request_error"}})
            return

        max_tokens = max(1, min(1024, int(req.get("max_tokens", 128))))
        temperature = float(req.get("temperature", 0.0))
        top_p = float(req.get("top_p", 0.95))
        top_k = int(req.get("top_k", 40))
        rep_pen = float(req.get("repetition_penalty", 1.0))
        stream = bool(req.get("stream", False))
        reasoning_effort = req.get("reasoning_effort", "none")

        prompt_text, preseeded_text = eng.tokenizer.format_chat(
            messages, reasoning_effort=reasoning_effort, add_generation_prompt=True
        )
        prompt_ids = eng.tokenizer.encode(prompt_text)
        stop_ids = {TOK_EOS, TOK_PAD}
        if preseeded_text:
            stop_ids.add(TOK_END_MESSAGE)

        cid = f"chatcmpl-nexus-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if stream:
            self.send_response(200)
            self._cors_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def _send_sse(obj: dict[str, Any]) -> None:
                data = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(data)
                self.wfile.flush()

            with STATE.lock:
                STATE.requests_served += 1
                prev_decoded = ""
                finish_reason = "length"
                _send_sse({
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                })
                for ev in eng.stream_generate(
                    prompt_ids, max_new_tokens=max_tokens, temperature=temperature,
                    top_p=top_p, top_k=top_k, repetition_penalty=rep_pen, stop_token_ids=stop_ids,
                ):
                    if ev["is_stop"]:
                        finish_reason = "stop"
                        break
                    cur_decoded = eng.tokenizer.decode(ev["generated_ids"], skip_special_tokens=True)
                    delta = cur_decoded[len(prev_decoded):]
                    prev_decoded = cur_decoded
                    if delta:
                        _send_sse({
                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                        })
                _send_sse({
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    "nexus_stats": eng.status_dict(),
                })
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            return

        # Non-streaming JSON response
        with STATE.lock:
            STATE.requests_served += 1
            t0 = time.perf_counter()
            gen_ids: list[int] = []
            finish_reason = "length"
            last_ev: dict[str, Any] = {}
            for ev in eng.stream_generate(
                prompt_ids, max_new_tokens=max_tokens, temperature=temperature,
                top_p=top_p, top_k=top_k, repetition_penalty=rep_pen, stop_token_ids=stop_ids,
            ):
                last_ev = ev
                gen_ids = ev["generated_ids"]
                if ev["is_stop"]:
                    finish_reason = "stop"
                    break
            total_s = time.perf_counter() - t0
            raw_with_special = eng.tokenizer.decode(gen_ids, skip_special_tokens=False)
            content, reasoning = parse_inkling_response(raw_with_special, preseeded_text=preseeded_text)
            if not content and not reasoning:
                content = eng.tokenizer.decode(gen_ids, skip_special_tokens=True)
            stats = eng.status_dict()

        msg: dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning is not None:
            msg["reasoning_content"] = reasoning

        resp = {
            "id": cid,
            "object": "chat.completion",
            "created": created,
            "model": MODEL_ID,
            "choices": [{
                "index": 0,
                "message": msg,
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(gen_ids),
                "total_tokens": len(prompt_ids) + len(gen_ids),
            },
            "nexus_stats": {
                "total_s": round(total_s, 3),
                "ttft_s": last_ev.get("ttft_s", 0.0),
                "decode_tok_s": last_ev.get("decode_tok_s", 0.0),
                **stats,
            },
        }
        self._send_json(200, resp)

    def _handle_completion(self, req: dict[str, Any]) -> None:
        eng = STATE.engine
        assert eng is not None
        prompt = str(req.get("prompt", ""))
        max_tokens = max(1, min(1024, int(req.get("max_tokens", 64))))
        temperature = float(req.get("temperature", 0.0))
        top_p = float(req.get("top_p", 0.95))
        top_k = int(req.get("top_k", 40))
        rep_pen = float(req.get("repetition_penalty", 1.0))

        prompt_ids = eng.tokenizer.encode(prompt)
        cid = f"cmpl-nexus-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        with STATE.lock:
            STATE.requests_served += 1
            t0 = time.perf_counter()
            gen_ids: list[int] = []
            finish_reason = "length"
            last_ev: dict[str, Any] = {}
            for ev in eng.stream_generate(
                prompt_ids, max_new_tokens=max_tokens, temperature=temperature,
                top_p=top_p, top_k=top_k, repetition_penalty=rep_pen,
            ):
                last_ev = ev
                gen_ids = ev["generated_ids"]
                if ev["is_stop"]:
                    finish_reason = "stop"
                    break
            total_s = time.perf_counter() - t0
            text = eng.tokenizer.decode(gen_ids, skip_special_tokens=True)
            stats = eng.status_dict()

        self._send_json(200, {
            "id": cid,
            "object": "text_completion",
            "created": created,
            "model": MODEL_ID,
            "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(gen_ids),
                "total_tokens": len(prompt_ids) + len(gen_ids),
            },
            "nexus_stats": {
                "total_s": round(total_s, 3),
                "ttft_s": last_ev.get("ttft_s", 0.0),
                "decode_tok_s": last_ev.get("decode_tok_s", 0.0),
                **stats,
            },
        })


def main() -> None:
    ap = argparse.ArgumentParser(description="KOLITI-NEXUS v17 SINGULARITY Inkling-2-Mini Local HTTP API")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8890)
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--dll-path", default=DEFAULT_DLL_PATH)
    ap.add_argument("--gpu-budget-mb", type=int, default=4200, help="Max GPU VRAM arena MB (auto-clamped by DXGI+PDH; 0 = CPU-only!)")
    ap.add_argument("--cpu-budget-mb", type=int, default=7500, help="Max DDR4 cache MB (auto-clamped zero-swap)")
    ap.add_argument("--draft-k", type=int, default=16, help="Lossless NEXUS-SPARSE-DRAFT max horizon K")
    ap.add_argument("--draft-mode", type=int, default=3, help="Stage-1 mode: 1=HYBRID-M1, 2=GPU-ZF, 3=HYPERION-AUTO")
    ap.add_argument("--no-spec", action="store_true", help="Disable lossless self-speculation (force pure M=1)")
    args = ap.parse_args()

    loader = threading.Thread(
        target=STATE.load_engine,
        args=(args.model_dir, args.dll_path, args.gpu_budget_mb, args.cpu_budget_mb, not args.no_spec, args.draft_k, args.draft_mode),
        daemon=True,
    )
    loader.start()

    srv = ThreadingHTTPServer((args.host, args.port), NexusRequestHandler)
    print(f"[NEXUS-API v15.1 OMNI-HYPERION] Listening on http://{args.host}:{args.port} (100% Lossless Zero-Draft-Model KOLITI-NEXUS)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("[NEXUS-API] Shutting down...", flush=True)
    finally:
        srv.server_close()
        if STATE.engine is not None:
            STATE.engine.native.close()


if __name__ == "__main__":
    main()
