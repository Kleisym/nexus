"""Live HTTP Smoke Test for KOLITI-NEXUS v10 Inkling-2-Mini Local API."""
from __future__ import annotations

import json
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8890"


def wait_ready(timeout_s: float = 90.0) -> dict:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=5) as r:
                h = json.loads(r.read().decode("utf-8"))
            if h.get("ready"):
                return h
            if h.get("status") == "error":
                raise RuntimeError(f"Server error: {h.get('error')}")
        except Exception:
            pass
        time.sleep(1.5)
    raise TimeoutError("Timed out waiting for /health ready=true")


def chat(prompt: str, max_tokens: int = 16, stream: bool = False) -> tuple[float, dict]:
    payload = json.dumps({
        "model": "inkling-2-mini-nexus",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "stream": stream,
    }).encode("utf-8")
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        if not stream:
            res = json.loads(r.read().decode("utf-8"))
            return time.perf_counter() - t0, res
        chunks: list[str] = []
        last_stats = None
        for raw_ln in r:
            ln = raw_ln.decode("utf-8", errors="replace").strip()
            if not ln.startswith("data: "):
                continue
            p = ln[6:].strip()
            if p == "[DONE]":
                break
            obj = json.loads(p)
            d = obj["choices"][0]["delta"].get("content", "")
            if d:
                chunks.append(d)
            if "nexus_stats" in obj:
                last_stats = obj["nexus_stats"]
        return time.perf_counter() - t0, {"text": "".join(chunks), "nexus_stats": last_stats}


def main() -> None:
    h = wait_ready()
    print("[HEALTH READY]", json.dumps(h, ensure_ascii=False), flush=True)

    with urllib.request.urlopen(BASE + "/v1/models", timeout=10) as r:
        print("[MODELS]", r.read().decode("utf-8"), flush=True)

    # Turn 1: Cold (populates RX 590 VRAM + DDR4 + C: SSD Tier-2 from F: safetensors)
    dt1, r1 = chat("2+2=?", max_tokens=10, stream=False)
    c1 = r1["choices"][0]["message"]["content"]
    print(f"[TURN 1 COLD] wall={dt1:.2f}s | content={c1!r} | usage={r1['usage']}", flush=True)
    print("  stats:", json.dumps(r1["nexus_stats"], ensure_ascii=False), flush=True)

    # Turn 2: Warm SSE Streaming (100% RX 590 VRAM + DDR4 hits — ZERO disk I/O!)
    dt2, r2 = chat("2+2=?", max_tokens=10, stream=True)
    print(f"[TURN 2 WARM SSE] wall={dt2:.2f}s | content={r2['text']!r}", flush=True)
    print("  stats:", json.dumps(r2["nexus_stats"], ensure_ascii=False), flush=True)

    # Turn 3: Fresh Russian prompt
    dt3, r3 = chat("Столица Франции одним словом?", max_tokens=10, stream=False)
    c3 = r3["choices"][0]["message"]["content"]
    print(f"[TURN 3 RU] wall={dt3:.2f}s | content={c3!r} | usage={r3['usage']}", flush=True)
    print("  stats:", json.dumps(r3["nexus_stats"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
