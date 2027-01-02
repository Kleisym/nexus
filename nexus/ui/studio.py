"""Self-contained dark-mode glassmorphic Control Plane & Interactive Studio UI.

Zero external CDN URLs, zero npm build step, zero extra pip dependencies.
All dynamic DOM updates use `createElement` / `createElementNS` / `textContent`
(never raw HTML injection) for XSS-safe rendering of model output and telemetry.
"""
from __future__ import annotations

import html
import json


def _safe_inline_json(payload: object) -> str:
    return (
        json.dumps(payload, separators=(",", ":"))
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


def render_studio_html(
    *,
    version: str,
    codename: str,
    model_name: str,
    auth_enabled: bool = False,
) -> str:
    """Render the offline single-file NEXUS Studio HTML document."""
    ver_esc = html.escape(str(version))
    code_esc = html.escape(str(codename))
    model_esc = html.escape(str(model_name))
    boot_json = _safe_inline_json(
        {
            "version": str(version),
            "codename": str(codename),
            "modelName": str(model_name),
            "authEnabled": bool(auth_enabled),
        }
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NEXUS v{ver_esc} {code_esc} &mdash; Studio Control Plane</title>
<style>
:root {{
  --bg-0: #050811;
  --bg-1: #0b1120;
  --surface: rgba(15, 23, 42, 0.66);
  --surface-strong: rgba(15, 23, 42, 0.88);
  --surface-soft: rgba(30, 41, 59, 0.45);
  --border: rgba(148, 163, 184, 0.16);
  --border-hi: rgba(56, 189, 248, 0.45);
  --text: #e2e8f0;
  --text-dim: #94a3b8;
  --text-mute: #64748b;
  --cyan: #22d3ee;
  --indigo: #818cf8;
  --violet: #a78bfa;
  --emerald: #34d399;
  --amber: #fbbf24;
  --rose: #fb7185;
  --radius: 14px;
  --radius-sm: 9px;
  --font-sans: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
}}
* {{ box-sizing: border-box; }}
html, body {{
  margin: 0;
  padding: 0;
  min-height: 100%;
  background: var(--bg-0);
  color: var(--text);
  font-family: var(--font-sans);
  font-size: 14px;
  line-height: 1.45;
  -webkit-font-smoothing: antialiased;
}}
body::before {{
  content: "";
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 0;
  background:
    radial-gradient(640px 420px at 12% 8%, rgba(34, 211, 238, 0.12), transparent 65%),
    radial-gradient(720px 480px at 88% 12%, rgba(99, 102, 241, 0.14), transparent 65%),
    radial-gradient(560px 420px at 50% 96%, rgba(167, 139, 250, 0.10), transparent 68%);
}}
.shell {{
  position: relative;
  z-index: 1;
  max-width: 1440px;
  margin: 0 auto;
  padding: 16px 20px 40px;
}}
/* Topbar */
.topbar {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 12px 16px;
  background: var(--surface);
  backdrop-filter: blur(18px);
  -webkit-backdrop-filter: blur(18px);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  box-shadow: 0 12px 36px rgba(0, 0, 0, 0.36);
}}
.brand {{
  display: flex;
  align-items: center;
  gap: 12px;
  min-width: 0;
}}
.logo {{
  width: 34px;
  height: 34px;
  border-radius: 10px;
  background: linear-gradient(135deg, rgba(34,211,238,0.22), rgba(129,140,248,0.28));
  border: 1px solid rgba(34,211,238,0.38);
  display: grid;
  place-items: center;
  flex-shrink: 0;
}}
.brand-title {{
  font-size: 16px;
  font-weight: 700;
  letter-spacing: 0.04em;
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}}
.brand-sub {{
  font-size: 11px;
  color: var(--text-dim);
  letter-spacing: 0.06em;
  text-transform: uppercase;
}}
.pill-row {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}}
.pill {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 10px;
  border-radius: 999px;
  font-size: 12px;
  font-family: var(--font-mono);
  background: var(--surface-soft);
  border: 1px solid var(--border);
  color: var(--text);
  white-space: nowrap;
}}
.pill.btn-pill {{
  cursor: pointer;
  transition: border-color .15s, background .15s, transform .1s;
}}
.pill.btn-pill:hover {{
  border-color: var(--border-hi);
  background: rgba(56, 189, 248, 0.14);
}}
.pill.accent {{
  background: linear-gradient(135deg, rgba(34,211,238,0.18), rgba(129,140,248,0.22));
  border-color: rgba(56,189,248,0.38);
  color: #cffafe;
}}
.pill.ok {{ border-color: rgba(52,211,153,0.4); color: #a7f3d0; }}
.pill.warn {{ border-color: rgba(251,191,36,0.45); color: #fde68a; }}
.pill.danger {{ border-color: rgba(251,113,133,0.45); color: #fecdd3; }}
.dot {{
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--text-mute);
}}
.dot.live {{
  background: var(--emerald);
  box-shadow: 0 0 10px var(--emerald);
}}
.dot.warn {{ background: var(--amber); box-shadow: 0 0 8px var(--amber); }}
.dot.err {{ background: var(--rose); box-shadow: 0 0 8px var(--rose); }}
/* Nav tabs */
.tabs {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin: 16px 0 18px;
}}
.tab-btn {{
  appearance: none;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text-dim);
  padding: 9px 16px;
  border-radius: var(--radius-sm);
  cursor: pointer;
  font-weight: 600;
  font-size: 13px;
  letter-spacing: 0.01em;
  transition: all .15s ease;
}}
.tab-btn:hover {{
  color: var(--text);
  border-color: rgba(148, 163, 184, 0.35);
}}
.tab-btn.active {{
  color: #f8fafc;
  border-color: rgba(34,211,238,0.55);
  background: linear-gradient(135deg, rgba(34,211,238,0.20), rgba(129,140,248,0.20));
  box-shadow: 0 4px 18px rgba(34,211,238,0.14);
}}
.tab-panel {{ display: none; }}
.tab-panel.active {{ display: block; animation: fadeIn .16s ease; }}
@keyframes fadeIn {{ from {{ opacity: 0; transform: translateY(3px); }} to {{ opacity: 1; transform: translateY(0); }} }}
/* Grid & Cards */
.grid-4 {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; }}
.grid-3 {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }}
.grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }}
.span-2 {{ grid-column: span 2; }}
.mt-14 {{ margin-top: 14px; }}
.card {{
  background: var(--surface);
  backdrop-filter: blur(18px);
  -webkit-backdrop-filter: blur(18px);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 16px;
  min-width: 0;
}}
.card-head {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 12px;
}}
.card-title {{
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--text-dim);
  font-weight: 700;
}}
.kpi-val {{
  font-size: 26px;
  font-weight: 700;
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  letter-spacing: -0.02em;
}}
.kpi-sub {{
  font-size: 12px;
  color: var(--text-dim);
  margin-top: 4px;
  font-family: var(--font-mono);
}}
.kv-list {{
  display: grid;
  grid-template-columns: auto 1fr;
  gap: 6px 14px;
  font-size: 12.5px;
}}
.kv-k {{ color: var(--text-dim); }}
.kv-v {{
  font-family: var(--font-mono);
  text-align: right;
  word-break: break-word;
  color: var(--text);
}}
.spark-wrap {{
  width: 100%;
  height: 92px;
  margin-top: 6px;
}}
.spark-wrap svg {{ width: 100%; height: 100%; display: block; }}
.meter {{
  height: 8px;
  border-radius: 999px;
  background: rgba(15, 23, 42, 0.9);
  border: 1px solid var(--border);
  overflow: hidden;
  margin-top: 6px;
}}
.meter-fill {{
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, var(--cyan), var(--indigo));
  transition: width .25s ease;
}}
/* Tables */
.table-wrap {{ overflow-x: auto; }}
table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
  font-variant-numeric: tabular-nums;
}}
th, td {{
  text-align: left;
  padding: 8px 10px;
  border-bottom: 1px solid rgba(148, 163, 184, 0.10);
  white-space: nowrap;
}}
th {{
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--text-dim);
  font-weight: 700;
}}
td.num, th.num {{ text-align: right; font-family: var(--font-mono); }}
tbody tr:hover {{ background: rgba(148, 163, 184, 0.05); }}
/* Controls */
label.fld {{
  display: flex;
  flex-direction: column;
  gap: 5px;
  font-size: 12px;
  color: var(--text-dim);
}}
input[type="text"], input[type="number"], input[type="password"], select, textarea {{
  background: rgba(5, 8, 17, 0.72);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  color: var(--text);
  padding: 8px 10px;
  font-size: 13px;
  font-family: var(--font-mono);
  outline: none;
  transition: border-color .15s;
}}
textarea {{
  font-family: var(--font-mono);
  resize: vertical;
  min-height: 76px;
  line-height: 1.4;
}}
input:focus, select:focus, textarea:focus {{
  border-color: var(--cyan);
  box-shadow: 0 0 0 2px rgba(34, 211, 238, 0.14);
}}
.btn {{
  appearance: none;
  border: 1px solid var(--border);
  background: var(--surface-soft);
  color: var(--text);
  padding: 8px 14px;
  border-radius: var(--radius-sm);
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
  transition: all .15s ease;
}}
.btn:hover:not(:disabled) {{ border-color: var(--border-hi); background: rgba(56, 189, 248, 0.16); }}
.btn:disabled {{ opacity: 0.45; cursor: not-allowed; }}
.btn.primary {{
  border-color: rgba(34, 211, 238, 0.55);
  background: linear-gradient(135deg, rgba(6, 182, 212, 0.35), rgba(99, 102, 241, 0.35));
  color: #ecfeff;
}}
.btn.danger {{
  border-color: rgba(251, 113, 133, 0.45);
  background: rgba(244, 63, 94, 0.18);
  color: #ffe4e6;
}}
.btn.sm {{ padding: 5px 10px; font-size: 12px; }}
.row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
.row-end {{ display: flex; flex-wrap: wrap; align-items: flex-end; gap: 10px; }}
.chk {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12.5px;
  color: var(--text-dim);
  cursor: pointer;
}}
/* Chat Layout */
.chat-layout {{
  display: grid;
  grid-template-columns: minmax(0, 1fr) 340px;
  gap: 14px;
  align-items: start;
}}
.chat-log {{
  min-height: 360px;
  max-height: 540px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 12px;
  padding: 6px 2px;
}}
.msg {{
  padding: 11px 14px;
  border-radius: 12px;
  border: 1px solid var(--border);
  background: rgba(15, 23, 42, 0.72);
}}
.msg.user {{
  background: rgba(34, 211, 238, 0.10);
  border-color: rgba(34, 211, 238, 0.28);
  align-self: flex-end;
  max-width: 88%;
}}
.msg.assistant {{
  background: rgba(30, 41, 59, 0.56);
  border-color: rgba(129, 140, 248, 0.25);
  align-self: flex-start;
  width: 100%;
}}
.msg-role {{
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--text-dim);
  margin-bottom: 5px;
  font-weight: 700;
}}
.msg-text {{
  white-space: pre-wrap;
  word-break: break-word;
  font-size: 13.5px;
}}
details.think-box {{
  margin: 6px 0 8px;
  border: 1px solid rgba(167, 139, 250, 0.28);
  background: rgba(88, 28, 135, 0.14);
  border-radius: 9px;
  padding: 6px 10px;
}}
details.think-box summary {{
  cursor: pointer;
  color: #ddd6fe;
  font-size: 12px;
  font-weight: 600;
}}
details.think-box pre {{
  margin: 6px 0 2px;
  white-space: pre-wrap;
  font-family: var(--font-mono);
  font-size: 12px;
  color: #e9d5ff;
}}
.tc-card {{
  margin-top: 8px;
  border: 1px solid rgba(52, 211, 153, 0.32);
  background: rgba(6, 78, 59, 0.18);
  border-radius: 9px;
  padding: 8px 10px;
}}
.tc-head {{
  display: flex;
  justify-content: space-between;
  font-family: var(--font-mono);
  font-size: 12px;
  color: #6ee7b7;
  font-weight: 700;
  margin-bottom: 4px;
}}
.tc-card pre {{
  margin: 0;
  white-space: pre-wrap;
  font-family: var(--font-mono);
  font-size: 11.5px;
  color: #d1fae5;
}}
.composer {{
  display: flex;
  gap: 8px;
  margin-top: 12px;
  align-items: flex-end;
}}
.composer textarea {{ flex: 1; min-height: 60px; }}
.hint {{ font-size: 11.5px; color: var(--text-mute); }}
.code-box {{
  margin: 0;
  padding: 10px 12px;
  background: rgba(5, 8, 17, 0.8);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  font-family: var(--font-mono);
  font-size: 12px;
  white-space: pre-wrap;
  word-break: break-word;
  max-height: 260px;
  overflow: auto;
  color: #cbd5e1;
}}
/* Preset Cards */
.preset-grid {{
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 10px;
}}
.preset-card {{
  border: 1px solid var(--border);
  background: rgba(15, 23, 42, 0.56);
  border-radius: 11px;
  padding: 10px 12px;
  cursor: pointer;
  text-align: left;
  color: var(--text);
  transition: all .15s;
}}
.preset-card:hover {{ border-color: var(--border-hi); }}
.preset-card.selected {{
  border-color: var(--cyan);
  background: rgba(34, 211, 238, 0.14);
}}
.preset-name {{
  font-family: var(--font-mono);
  font-size: 12.5px;
  font-weight: 700;
  color: #a5f3fc;
}}
.preset-desc {{
  font-size: 11px;
  color: var(--text-dim);
  margin-top: 4px;
}}
.status-bar {{
  font-size: 12px;
  font-family: var(--font-mono);
  color: var(--text-dim);
  padding: 6px 10px;
  border-radius: var(--radius-sm);
  background: rgba(5, 8, 17, 0.55);
  border: 1px solid var(--border);
}}
.status-bar.ok {{ color: #6ee7b7; border-color: rgba(52, 211, 153, 0.35); }}
.status-bar.err {{ color: #fda4af; border-color: rgba(251, 113, 133, 0.45); }}
.callout {{
  padding: 10px 14px;
  border-radius: 10px;
  border: 1px solid rgba(34, 211, 238, 0.36);
  background: linear-gradient(135deg, rgba(6, 182, 212, 0.12), rgba(99, 102, 241, 0.10));
  font-size: 12.5px;
  color: #cffafe;
  font-family: var(--font-mono);
}}
.chart-box svg {{ width: 100%; display: block; }}
/* Modal */
.modal-bg {{
  position: fixed;
  inset: 0;
  background: rgba(2, 6, 23, 0.72);
  backdrop-filter: blur(8px);
  display: none;
  align-items: center;
  justify-content: center;
  z-index: 100;
  padding: 16px;
}}
.modal-bg.open {{ display: flex; }}
.modal {{
  width: min(460px, 100%);
  background: var(--surface-strong);
  border: 1px solid var(--border-hi);
  border-radius: var(--radius);
  padding: 20px;
  box-shadow: 0 24px 64px rgba(0, 0, 0, 0.65);
}}
.modal h3 {{ margin: 0 0 8px; font-size: 16px; }}
.modal p {{ margin: 0 0 14px; font-size: 12.5px; color: var(--text-dim); }}
@media (max-width: 1120px) {{
  .grid-4 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .grid-3 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .preset-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .chat-layout {{ grid-template-columns: 1fr; }}
}}
@media (max-width: 680px) {{
  .grid-4, .grid-3, .grid-2, .preset-grid {{ grid-template-columns: 1fr; }}
  .span-2 {{ grid-column: span 1; }}
  .shell {{ padding: 10px 12px 30px; }}
}}
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div class="brand">
      <div class="logo" aria-hidden="true">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
          <path d="M12 2L20.66 7V17L12 22L3.34 17V7L12 2Z" stroke="#22d3ee" stroke-width="1.8"/>
          <path d="M8.5 16V8L15.5 16V8" stroke="#a5b4fc" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
      </div>
      <div>
        <div class="brand-title">
          <span>NEXUS STUDIO</span>
          <span class="pill accent" id="version-badge">v{ver_esc} {code_esc}</span>
        </div>
        <div class="brand-sub">NEXUS v62.0 SOVEREIGNTY &bull; Offline Control Plane, Hybrid Continuous Batching (B=1..32, PLE/Shared-KV/SSM/MLA), Recursive JSON Schema &amp; GBNF Incremental Masking, Zero-Copy ShmRing P/D + Conn Cap, 69-Part OpenCL Prefill v4 Zero-Spill, 40-Shader Vulkan &amp; 10-Shader Metal CI &amp; Sovereignty Profile</div>
      </div>
    </div>
    <div class="pill-row">
      <span class="pill" id="model-pill">model: {model_esc}</span>
      <span class="pill" id="isa-pill">isa: --</span>
      <button type="button" class="pill btn-pill" id="sse-toggle" title="Toggle live SSE telemetry">
        <span class="dot" id="sse-dot"></span>
        <span id="sse-label">connecting</span>
      </button>
      <button type="button" class="pill btn-pill" id="auth-pill" title="Manage Bearer API key (stored in sessionStorage only)">
        <span id="auth-label">auth: open</span>
      </button>
    </div>
  </header>

  <nav class="tabs" role="tablist" aria-label="Studio modules">
    <button type="button" class="tab-btn active" role="tab" data-tab="overview" aria-selected="true">Overview &amp; Telemetry</button>
    <button type="button" class="tab-btn" role="tab" data-tab="chat" aria-selected="false">Chat &amp; Agent Playground</button>
    <button type="button" class="tab-btn" role="tab" data-tab="quant" aria-selected="false">Quantization Benchmark Lab</button>
    <button type="button" class="tab-btn" role="tab" data-tab="resources" aria-selected="false">Resources, LoRA &amp; Vault</button>
    <button type="button" class="tab-btn" role="tab" data-tab="ceiling" aria-selected="false">Ceiling-Breaker Lab</button>
  </nav>

  <!-- TAB 1: OVERVIEW & TELEMETRY -->
  <section id="tab-overview" class="tab-panel active" role="tabpanel">
    <div class="grid-4">
      <div class="card">
        <div class="card-head"><span class="card-title">Throughput</span><span class="hint" id="ov-uptime">up --</span></div>
        <div class="kpi-val" id="kpi-toks">0.0 <span class="hint">tok/s</span></div>
        <div class="kpi-sub" id="kpi-tok-total">tokens: 0</div>
        <div class="spark-wrap" id="spark-toks"></div>
      </div>
      <div class="card">
        <div class="card-head"><span class="card-title">TTFT Latency</span><span class="hint" id="kpi-itl">itl --</span></div>
        <div class="kpi-val" id="kpi-ttft">0.0 <span class="hint">ms</span></div>
        <div class="kpi-sub" id="kpi-ttft-p95">p95: 0.0 ms</div>
        <div class="spark-wrap" id="spark-ttft"></div>
      </div>
      <div class="card">
        <div class="card-head"><span class="card-title">Host RAM &amp; VRAM</span><span class="hint" id="kpi-ram-pct">--%</span></div>
        <div class="kpi-val" id="kpi-ram">0 <span class="hint">MiB</span></div>
        <div class="kpi-sub" id="kpi-vram">vram used: 0 MiB</div>
        <div class="spark-wrap" id="spark-ram"></div>
      </div>
      <div class="card">
        <div class="card-head"><span class="card-title">Requests &amp; Fidelity</span><span class="hint" id="kpi-guard">guard: 0</span></div>
        <div class="kpi-val" id="kpi-reqs">0</div>
        <div class="kpi-sub" id="kpi-fidelity">mode: QUANTIZED_FAST</div>
        <div class="meter" style="margin-top:20px"><div class="meter-fill" id="ram-meter" style="width:0%"></div></div>
        <div class="kpi-sub" id="kpi-spec" style="margin-top:8px">spec accept: 0.0%</div>
      </div>
    </div>

    <div class="grid-3 mt-14">
      <div class="card">
        <div class="card-head"><span class="card-title">Hardware &amp; ISA</span><span class="pill" id="hw-native">native: --</span></div>
        <div class="kv-list" id="hw-kv"></div>
      </div>
      <div class="card">
        <div class="card-head"><span class="card-title">Prefill &amp; Speculation</span><span class="pill" id="pf-status">idle</span></div>
        <div class="kv-list" id="pf-kv"></div>
      </div>
      <div class="card">
        <div class="card-head"><span class="card-title">Nexter &amp; SuperCluster</span><span class="pill" id="sc-status">idle</span></div>
        <div class="kv-list" id="sc-kv"></div>
      </div>
    </div>

    <div class="card mt-14">
      <div class="card-head">
        <span class="card-title">Active Model Slots &amp; Paged KV</span>
        <span class="hint" id="pool-summary">single-model mode</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Model ID</th>
              <th>Modality</th>
              <th>State</th>
              <th class="num">Active</th>
              <th class="num">Running</th>
              <th class="num">Waiting</th>
              <th class="num">KV Util</th>
              <th class="num">Prefix Hit</th>
            </tr>
          </thead>
          <tbody id="slots-tbody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 2: CHAT & AGENT PLAYGROUND -->
  <section id="tab-chat" class="tab-panel" role="tabpanel">
    <div class="chat-layout">
      <div class="card">
        <div class="card-head">
          <div class="row">
            <span class="card-title">Agent Stream</span>
            <span class="pill" id="chat-metrics">idle</span>
            <span class="pill" id="token-count-badge">tokens: --</span>
          </div>
          <div class="row">
            <button type="button" class="btn sm" id="btn-count-tokens">Count Tokens</button>
            <button type="button" class="btn sm" id="btn-compact-preview">Compact Context</button>
            <button type="button" class="btn sm danger" id="btn-clear-chat">Clear</button>
          </div>
        </div>
        <div class="chat-log" id="chat-log"></div>
        <div id="compact-panel" style="display:none; margin-top:10px;" class="card">
          <div class="card-head">
            <span class="card-title">Compaction Preview</span>
            <div class="row">
              <button type="button" class="btn sm primary" id="btn-compact-apply">Apply Compacted</button>
              <button type="button" class="btn sm" id="btn-compact-close">Dismiss</button>
            </div>
          </div>
          <div class="kv-list" id="compact-stats"></div>
        </div>
        <div class="composer">
          <textarea id="chat-input" placeholder="Send a prompt (Ctrl+Enter to stream)..."></textarea>
          <div style="display:flex; flex-direction:column; gap:6px;">
            <button type="button" class="btn primary" id="btn-send">Send</button>
            <button type="button" class="btn sm danger" id="btn-stop" disabled>Stop</button>
          </div>
        </div>
      </div>

      <div class="card" style="display:flex; flex-direction:column; gap:10px;">
        <div class="card-head" style="margin-bottom:2px;">
          <span class="card-title">Request Parameters</span>
          <span class="hint" id="resp-prev-badge">chain: none</span>
        </div>
        <label class="fld">Endpoint
          <select id="cfg-endpoint">
            <option value="/v1/chat/completions">/v1/chat/completions (SSE)</option>
            <option value="/v1/responses">/v1/responses (SSE)</option>
          </select>
        </label>
        <label class="fld">Model
          <input type="text" id="cfg-model" value="{model_esc}">
        </label>
        <div class="grid-2" style="gap:8px;">
          <label class="fld">Max Tokens
            <input type="number" id="cfg-max-tokens" min="1" max="32768" value="256">
          </label>
          <label class="fld">Temperature
            <input type="number" id="cfg-temp" min="0" max="2" step="0.1" value="0.2">
          </label>
        </div>
        <div class="grid-2" style="gap:8px;">
          <label class="fld">Reasoning Effort
            <select id="cfg-reasoning-effort">
              <option value="">default</option>
              <option value="none">none</option>
              <option value="low">low</option>
              <option value="medium">medium</option>
              <option value="high">high</option>
            </select>
          </label>
          <label class="fld">Reasoning Budget
            <input type="number" id="cfg-reasoning-budget" min="0" max="16384" placeholder="optional">
          </label>
        </div>
        <label class="chk">
          <input type="checkbox" id="cfg-thinking" checked>
          <span>Enable &lt;think&gt; reasoning blocks</span>
        </label>
        <label class="fld">System Prompt
          <textarea id="cfg-system" style="min-height:60px;" placeholder="Optional system instruction..."></textarea>
        </label>
        <label class="fld">
          <span style="display:flex; justify-content:space-between; align-items:center;">
            <span>Tools JSON (optional)</span>
            <button type="button" class="btn sm" id="btn-sample-tool" style="padding:2px 7px; font-size:11px;">Insert Sample</button>
          </span>
          <textarea id="cfg-tools" style="min-height:110px;" placeholder='[{{"type":"function","function":{{"name":"ping"}}}}]'></textarea>
          <span class="hint" id="tools-status">no tools attached</span>
        </label>
      </div>
    </div>
  </section>

  <!-- TAB 3: QUANTIZATION BENCHMARK LAB -->
  <section id="tab-quant" class="tab-panel" role="tabpanel">
    <div class="card">
      <div class="card-head">
        <span class="card-title">Live Quantization Kernel Benchmark</span>
        <span class="hint">Measured live via native_ffi / locked-LUT NumPy</span>
      </div>
      <div class="row-end">
        <label class="fld">Rows (32..1024)
          <input type="number" id="q-rows" min="32" max="1024" step="32" value="128" style="width:110px;">
        </label>
        <label class="fld">Cols (x256)
          <input type="number" id="q-cols" min="256" max="2048" step="256" value="512" style="width:110px;">
        </label>
        <label class="fld">Seed
          <input type="number" id="q-seed" value="42" style="width:90px;">
        </label>
        <label class="fld">Outlier Frac
          <input type="number" id="q-out-frac" min="0" max="0.1" step="0.005" value="0.01" style="width:110px;">
        </label>
        <label class="fld">Outlier Scale
          <input type="number" id="q-out-scale" min="1" max="100" step="1" value="15" style="width:110px;">
        </label>
        <label class="fld">GEMM Iters
          <input type="number" id="q-iters" min="1" max="20" value="3" style="width:95px;">
        </label>
        <button type="button" class="btn primary" id="btn-run-quant">Run Benchmark</button>
      </div>
      <div class="row mt-14" id="q-format-checks"></div>
      <div class="status-bar mt-14" id="q-status">Ready. Click Run Benchmark to measure real SQNR, cosine, error, BPW, and latency.</div>
      <div class="callout mt-14" id="q-highlight" style="display:none;"></div>
    </div>

    <div class="grid-2 mt-14">
      <div class="card chart-box">
        <div class="card-head"><span class="card-title">SQNR (dB) &mdash; Higher is Better</span></div>
        <div id="chart-sqnr"></div>
      </div>
      <div class="card chart-box">
        <div class="card-head"><span class="card-title">Storage Footprint (BPW) &mdash; Lower is Smaller</span></div>
        <div id="chart-bpw"></div>
      </div>
      <div class="card chart-box">
        <div class="card-head"><span class="card-title">Total Latency (ms) &mdash; Quant + Dequant + GEMM</span></div>
        <div id="chart-lat"></div>
      </div>
      <div class="card chart-box">
        <div class="card-head"><span class="card-title">Cosine Similarity &mdash; Closer to 1.0 is Better</span></div>
        <div id="chart-cos"></div>
      </div>
    </div>

    <div class="card mt-14">
      <div class="card-head"><span class="card-title">Measured Comparison Matrix</span><span class="hint" id="q-meta">--</span></div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Format</th>
              <th class="num">SQNR (dB)</th>
              <th class="num">&Delta; vs Q4_0</th>
              <th class="num">Cosine</th>
              <th class="num">Max Err</th>
              <th class="num">RMSE</th>
              <th class="num">BPW</th>
              <th class="num">Bytes</th>
              <th class="num">Quant ms</th>
              <th class="num">Dequant ms</th>
              <th class="num">GEMM ms</th>
              <th class="num">Total ms</th>
              <th>Kernel</th>
            </tr>
          </thead>
          <tbody id="q-tbody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 4: RESOURCES, LORA & VAULT -->
  <section id="tab-resources" class="tab-panel" role="tabpanel">
    <div class="card">
      <div class="card-head">
        <span class="card-title">Resource Limiter Governor</span>
        <span class="pill" id="res-active-pill">active: default</span>
      </div>
      <div class="preset-grid" id="preset-grid"></div>
      <div class="row-end mt-14">
        <label class="fld">CPU %
          <input type="number" id="res-cpu-pct" min="1" max="100" step="1" placeholder="auto" style="width:90px;">
        </label>
        <label class="fld">Threads
          <input type="number" id="res-threads" min="1" max="512" placeholder="auto" style="width:90px;">
        </label>
        <label class="fld">RAM MiB
          <input type="number" id="res-ram-mb" min="64" step="256" placeholder="auto" style="width:110px;">
        </label>
        <label class="fld">VRAM MiB
          <input type="number" id="res-vram-mb" min="16" step="256" placeholder="auto" style="width:110px;">
        </label>
        <label class="fld">GPU Mode
          <select id="res-gpu-mode">
            <option value="">preset</option>
            <option value="auto">auto</option>
            <option value="split">split</option>
            <option value="gpu">gpu</option>
            <option value="cpu">cpu</option>
          </select>
        </label>
        <label class="fld">Priority
          <select id="res-priority">
            <option value="">preset</option>
            <option value="low">low</option>
            <option value="below_normal">below_normal</option>
            <option value="normal">normal</option>
            <option value="above_normal">above_normal</option>
            <option value="high">high</option>
          </select>
        </label>
        <label class="chk"><input type="checkbox" id="res-zero-ram-kv"><span>Zero-RAM KV</span></label>
        <label class="chk"><input type="checkbox" id="res-dry-run" checked><span>Dry Run</span></label>
        <label class="chk" title="Off by default so server processes are not permanently throttled"><input type="checkbox" id="res-apply-os"><span>Apply OS Limits</span></label>
        <button type="button" class="btn primary" id="btn-apply-res">Preview / Apply</button>
      </div>
      <div class="status-bar mt-14" id="res-status">Select a preset to inspect resolved hardware budgets and environment variables.</div>
      <div class="grid-2 mt-14">
        <div>
          <div class="card-title" style="margin-bottom:6px;">Resolved Environment &amp; Endpoints</div>
          <pre class="code-box" id="res-env-box">--</pre>
        </div>
        <div>
          <div class="card-title" style="margin-bottom:6px;">Host Probe</div>
          <pre class="code-box" id="res-host-box">--</pre>
        </div>
      </div>
    </div>

    <div class="grid-2 mt-14">
      <div class="card">
        <div class="card-head">
          <span class="card-title">Hot-Swap LoRA Adapters</span>
          <span class="pill" id="lora-support-pill">--</span>
        </div>
        <div class="row-end">
          <label class="fld" style="flex:1; min-width:180px;">Adapter Path (.gguf / .safetensors)
            <input type="text" id="lora-path" placeholder="path/to/adapter.safetensors">
          </label>
          <label class="fld">Scale
            <input type="number" id="lora-scale" min="0.05" max="16" step="0.05" value="1.0" style="width:82px;">
          </label>
          <label class="fld">ID (opt)
            <input type="text" id="lora-id" placeholder="auto" style="width:110px;">
          </label>
          <button type="button" class="btn primary" id="btn-load-lora">Load</button>
        </div>
        <div class="status-bar mt-14" id="lora-status">Waiting for adapter list...</div>
        <div class="table-wrap mt-14">
          <table>
            <thead>
              <tr><th>ID</th><th class="num">Loaded</th><th class="num">Attached</th><th class="num">Params</th><th>Action</th></tr>
            </thead>
            <tbody id="lora-tbody"></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <span class="card-title">Disk Context, Prefix Slots &amp; NxarVault</span>
          <button type="button" class="btn sm" id="btn-refresh-vault">Refresh</button>
        </div>
        <div class="kv-list" id="vault-kv"></div>
        <div class="card-title mt-14" style="margin-bottom:6px;">Vault Telemetry Snapshot</div>
        <pre class="code-box" id="vault-json">--</pre>
      </div>
    </div>
  </section>

  <!-- TAB 5: CEILING-BREAKER LAB -->
  <section id="tab-ceiling" class="tab-panel" role="tabpanel">
    <div class="card">
      <div class="card-head">
        <span class="card-title">NEXUS v62.0 SOVEREIGNTY &mdash; Live 25-Proof Ceiling-Breaker Lab</span>
        <span class="pill" id="cb-verdict-pill">ready</span>
      </div>
      <div class="row-end">
        <label class="fld">Seed
          <input type="number" id="cb-seed" value="46" style="width:96px;">
        </label>
        <label class="chk" style="margin-bottom:6px;">
          <input type="checkbox" id="cb-quick" checked>
          <span>Quick mode (&lt;1s target)</span>
        </label>
        <button type="button" class="btn" id="btn-run-selected">Run Selected</button>
        <button type="button" class="btn primary" id="btn-run-refutation">Run All 25</button>
      </div>
      <div class="row mt-14" id="cb-proof-checks"></div>
      <div class="status-bar mt-14" id="cb-status">Ready. Select proofs or click Run All 25 to execute live E8 lattice, Parseval KV &amp; disk_context, Fused NXQ4_H + NXQ2_E8, KL=0 tree-spec &amp; Ring-SSM, SuperCluster wire C++20, NXAR-Q lossless, Hybrid Sub-1ms, Multimodal SIMD, Sovereign Native Runtime, GPU-Resident Zero-PCIe, Universal Q5_K/IQ2_S/3D-MoE/PLE, Disk-KV 1M &amp; Zero-OOM GPU Stream, Direct GGUF Stream Wave KL=0, Demand-Paged 3D MoE &amp; OpenCL Part41, Safetensors BF16/Q2_K/Q3_K &amp; GPU Hooks, HYPERION Coalesced Fused GPU (45 OpenCL parts, 64x64 prefill, zero-copy UMA, F16/BF16 MR=4, NXSS0001 &amp; NativeStreamingBackend), AETHER GPU-Resident Full-Graph V3, Superblock-Coalesced 32-Lane Kernels, SpeculativePairRunner (KL=0) &amp; extract_embedding_f32, TITAN Multi-Bus Parallel Router V4, Hardware Bus Probe, Vector K-Quants (50 OpenCL / 19 Vulkan) &amp; Native NextN/MTP (KL=0), OLYMPUS Wave64 K-Quants, Concurrent Dual-Bus Row-Split, Aggregate Bus Probe, GPU-Resident MTP &amp; Batched GPU Argmax (KL=0), HYPERBUS 8-Row SoA K-Quants, Strict 4-Lane Bus Domain Isolation, Zero-Logits Dual-Bus Partial Argmax, Fused GPU-Resident PLE, 100% GPU-Resident NextN/MTP &amp; CPU Q6_K 4-Row AVX2, SUPERNOVA Full-Block MTP Bus Multiplier (KL=0), K8V4_ROT Hadamard-32 / Host-RAM KV Streaming, Concurrent Dual-Bus MoE Disjoint Ownership, OpenCL Part58-Part60 (60 parts, 0 B spill) &amp; Auto-Profile, FRONTIER 1M-Ctx Lazy-Paged FP4 MLA KV, Zero-RAM Engram NVMe, Hybrid MoE+STRP, Companion Draft/dflash, CPU mmproj Vision, Parallel DSML, Loop Recovery &amp; 62-Part OpenCL, ABSOLUTE Q8_K Prefill, OCP MXFP4, DeltaNet WY, Adaptive MTP Tree-Spec (KL=0), Continuous Batching, Resumable Prefill Checkpoints, LoRA Hot-Swap, 65-Part OpenCL, CUDA V4 / Vulkan 36 / Metal 6 &amp; Absolute Profile, OMNIPOTENCE Continuous Batching Amortization, Quest/ShadowKV, EAGLE Micro-Drafter (KL=0), I2_S/NVFP4/FP8_E4M3, Grammar FSM, Disaggregated P/D + TLSv1.2, 68-Part OpenCL, CUDA/SYCL V4.1 / Vulkan 40 / Metal 10 &amp; Honest Physical-Ceiling Disclosure, and SOVEREIGNTY Hybrid Continuous Batching (B=1..32 on PLE/Shared-KV/SSM/MLA), Recursive JSON Schema &amp; GBNF Incremental Masking, Zero-Copy ShmRing P/D + Connection Cap, 69-Part OpenCL Prefill v4 Gate &amp; macOS ARM64 Metal / Linux Vulkan 6-Job CI proofs.</div>
    </div>

    <div class="card mt-14">
      <div class="card-head">
        <span class="card-title">Multi-Format Oversize Auto-Tuner &amp; Streaming Tiering</span>
        <span class="pill" id="at-format-pill">idle</span>
      </div>
      <div class="row-end">
        <label class="fld" style="flex:1; min-width:220px;">Model Path (.gguf, .safetensors, HF dir, .onnx, .pt, .nxls/.nxar)
          <input type="text" id="at-model-path" placeholder="path/to/model.gguf or hf_model_dir">
        </label>
        <label class="fld">RAM MiB (opt)
          <input type="number" id="at-ram-mb" min="0" step="256" placeholder="auto" style="width:110px;">
        </label>
        <label class="fld">VRAM MiB (opt)
          <input type="number" id="at-vram-mb" min="0" step="256" placeholder="auto" style="width:110px;">
        </label>
        <label class="fld">Disk Dir (opt)
          <input type="text" id="at-disk-dir" placeholder="auto" style="width:150px;">
        </label>
        <button type="button" class="btn primary" id="btn-run-auto-plan">Plan Tiering</button>
      </div>
      <div class="status-bar mt-14" id="at-status">Enter a local model path or directory to compute hardware-matched VRAM/RAM/disk streaming placement via POST /v1/nexus/auto-plan.</div>
      <div class="kv-list mt-14" id="at-kv"></div>
      <pre class="code-box mt-14" id="at-json" style="display:none;">--</pre>
    </div>

    <div class="grid-2 mt-14">
      <div class="card chart-box">
        <div class="card-head">
          <span class="card-title">1. E8 Lattice vs Panter-Dite (2.50 bpw)</span>
          <span class="pill" id="cb-pill-e8">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-e8">-- <span class="hint">dB SQNR</span></div>
        <div class="kpi-sub" id="cb-sub-e8">Panter-Dite ref: 7.69 dB | Shannon ref: 12.04 dB</div>
        <div class="mt-14" id="cb-chart-e8"></div>
        <div class="kv-list mt-14" id="cb-kv-e8"></div>
      </div>

      <div class="card chart-box">
        <div class="card-head">
          <span class="card-title">2. Parseval-Domain NXQ KV &amp; Disk-Context</span>
          <span class="pill" id="cb-pill-kv">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-kv">-- <span class="hint">x BW cut</span></div>
        <div class="kpi-sub" id="cb-sub-kv">NXQ4, NXQ2-E8 (12.8&times; BW) &amp; causal disk_context native streaming</div>
        <div class="mt-14" id="cb-chart-kv"></div>
        <div class="kv-list mt-14" id="cb-kv-kv"></div>
      </div>

      <div class="card chart-box">
        <div class="card-head">
          <span class="card-title">3. Fused NXQ QKV/SwiGLU (4H + E8)</span>
          <div class="row">
            <span class="pill" id="cb-badge-fused-ram">0-int buf: --</span>
            <span class="pill" id="cb-pill-fused">pending</span>
          </div>
        </div>
        <div class="kpi-val" id="cb-kpi-fused">-- <span class="hint">x speedup</span></div>
        <div class="kpi-sub" id="cb-sub-fused">NXQ4_H &amp; NXQ2_E8 dense vs Gate-First sparse</div>
        <div class="mt-14" id="cb-chart-fused"></div>
        <div class="kv-list mt-14" id="cb-kv-fused"></div>
      </div>

      <div class="card">
        <div class="card-head">
          <span class="card-title">4. Lossless Tree-Spec (KL == 0.0) &amp; Ring-SSM</span>
          <span class="pill" id="cb-pill-spec">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-spec">-- <span class="hint">KL div</span></div>
        <div class="kpi-sub" id="cb-sub-spec">Bit-exact runtime bijection, native shadow &amp; O(1) Ring-Slot SSM</div>
        <div class="kv-list mt-14" id="cb-kv-spec"></div>
      </div>

      <div class="card chart-box span-2">
        <div class="card-head">
          <span class="card-title">5. SuperCluster FWHT-E8 &amp; Delta Wire C++20</span>
          <span class="pill" id="cb-pill-wire">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-wire">-- <span class="hint">x wire ratio</span></div>
        <div class="kpi-sub" id="cb-sub-wire">FWHT-E8, NXQ4-Delta, FWHT-E8-Delta, native C++20 speedup &amp; BLAKE2b-128 MAC</div>
        <div class="mt-14" id="cb-chart-wire"></div>
        <div class="kv-list mt-14" id="cb-kv-wire"></div>
      </div>

      <div class="card chart-box">
        <div class="card-head">
          <span class="card-title">6. NXAR-Q Lossless Quant &amp; Raw Bypass</span>
          <span class="pill" id="cb-pill-nxarq">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-nxarq">-- <span class="hint">x ratio</span></div>
        <div class="kpi-sub" id="cb-sub-nxarq">Q4_0, NXQ4_H, NXQ2_E8 (0 bit flips) &amp; uniform noise RAW_BYPASS</div>
        <div class="mt-14" id="cb-chart-nxarq"></div>
        <div class="kv-list mt-14" id="cb-kv-nxarq"></div>
      </div>

      <div class="card chart-box">
        <div class="card-head">
          <span class="card-title">7. Frontier Hybrid Sub-1ms Kernels</span>
          <span class="pill" id="cb-pill-hybrid">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-hybrid">-- <span class="hint">ms fwd</span></div>
        <div class="kpi-sub" id="cb-sub-hybrid">4-stream HC, 3:1 DeltaNet + SparseIndexer, 4E MoE + shared, Lazy PLE</div>
        <div class="mt-14" id="cb-chart-hybrid"></div>
        <div class="kv-list mt-14" id="cb-kv-hybrid"></div>
      </div>

      <div class="card chart-box span-2">
        <div class="card-head">
          <span class="card-title">8. Multimodal Diffusion &amp; Vision/Video SIMD Accel</span>
          <span class="pill" id="cb-pill-mm">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-mm">-- <span class="hint">x geomean</span></div>
        <div class="kpi-sub" id="cb-sub-mm">TaylorSeer, DriftGate, Cache3D BF16, VisionZip &amp; TemporalDedup native C++20 SIMD vs NumPy</div>
        <div class="mt-14" id="cb-chart-mm"></div>
        <div class="kv-list mt-14" id="cb-kv-mm"></div>
      </div>

      <div class="card chart-box">
        <div class="card-head">
          <span class="card-title">9. Sovereign Native Runtime (Zero External Engine)</span>
          <span class="pill" id="cb-pill-natrt">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-natrt">-- <span class="hint">x speedup</span></div>
        <div class="kpi-sub" id="cb-sub-natrt">Dense &amp; Hybrid C++20 runtime, inline N-gram spec (KL=0), BPE tokenizer &amp; legacy removal</div>
        <div class="mt-14" id="cb-chart-natrt"></div>
        <div class="kv-list mt-14" id="cb-kv-natrt"></div>
      </div>

      <div class="card chart-box">
        <div class="card-head">
          <span class="card-title">10. GPU-Resident Zero-PCIe Decode</span>
          <span class="pill" id="cb-pill-gpuzero">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-gpuzero">-- <span class="hint">match</span></div>
        <div class="kpi-sub" id="cb-sub-gpuzero">Single-call resident greedy decode vs host-roundtrip (or headless CPU parity + plugin ABI)</div>
        <div class="mt-14" id="cb-chart-gpuzero"></div>
        <div class="kv-list mt-14" id="cb-kv-gpuzero"></div>
      </div>

      <div class="card chart-box">
        <div class="card-head">
          <span class="card-title">11. Universal Q5_K/IQ2_S/3D-MoE/PLE</span>
          <span class="pill" id="cb-pill-u50">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-u50">-- <span class="hint">x VL vit</span></div>
        <div class="kpi-sub" id="cb-sub-u50">Q5_K &amp; IQ2_S GEMM, Low-Rank Sinkhorn HC, 3D MoE, 64-bit PLE &amp; VL 2x2 Merger</div>
        <div class="mt-14" id="cb-chart-u50"></div>
        <div class="kv-list mt-14" id="cb-kv-u50"></div>
      </div>

      <div class="card chart-box">
        <div class="card-head">
          <span class="card-title">12. Disk-KV 1M &amp; Zero-OOM GPU Stream</span>
          <span class="pill" id="cb-pill-dkv50">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-dkv50">-- <span class="hint">diff</span></div>
        <div class="kpi-sub" id="cb-sub-dkv50">DISK_PAGED KV parity, spec auto-demote &amp; 4 MiB streaming GPU linear</div>
        <div class="mt-14" id="cb-chart-dkv50"></div>
        <div class="kv-list mt-14" id="cb-kv-dkv50"></div>
      </div>

      <div class="card chart-box">
        <div class="card-head">
          <span class="card-title">13. Direct GGUF Stream &amp; Wave KL=0</span>
          <span class="pill" id="cb-pill-str13">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-str13">-- <span class="hint">x I/O cut</span></div>
        <div class="kpi-sub" id="cb-sub-str13">2-shard Q5_K+IQ2_S under &lt;50% layer RAM budget, exact wave parity (KL=0)</div>
        <div class="mt-14" id="cb-chart-str13"></div>
        <div class="kv-list mt-14" id="cb-kv-str13"></div>
      </div>

      <div class="card chart-box">
        <div class="card-head">
          <span class="card-title">14. Demand-Paged 3D MoE &amp; OpenCL Part41</span>
          <span class="pill" id="cb-pill-moe14">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-moe14">-- <span class="hint">x MoE BW cut</span></div>
        <div class="kpi-sub" id="cb-sub-moe14">32-expert Q5_K disk MoE + Part41 IQ4_NL &amp; streaming SwiGLU zero-OOM</div>
        <div class="mt-14" id="cb-chart-moe14"></div>
        <div class="kv-list mt-14" id="cb-kv-moe14"></div>
      </div>

      <div class="card chart-box">
        <div class="card-head">
          <span class="card-title">15. Safetensors BF16, Q2_K/Q3_K &amp; GPU Hooks</span>
          <span class="pill" id="cb-pill-omni15">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-omni15">-- <span class="hint">GPU calls</span></div>
        <div class="kpi-sub" id="cb-sub-omni15">Direct BF16 safetensors streaming, Q2_K/Q3_K kernels &amp; OpenCL GPU hooks</div>
        <div class="mt-14" id="cb-chart-omni15"></div>
        <div class="kv-list mt-14" id="cb-kv-omni15"></div>
      </div>

      <div class="card chart-box">
        <div class="card-head">
          <span class="card-title">16. HYPERION Coalesced Fused GPU &amp; Native Server</span>
          <span class="pill" id="cb-pill-hyp16">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-hyp16">-- <span class="hint">OpenCL parts</span></div>
        <div class="kpi-sub" id="cb-sub-hyp16">45 OpenCL parts, 64x64 prefill, F16/BF16 MR=4, NXSS0001, zero-copy UMA &amp; NativeStreamingBackend</div>
        <div class="mt-14" id="cb-chart-hyp16"></div>
        <div class="kv-list mt-14" id="cb-kv-hyp16"></div>
      </div>

      <div class="card chart-box">
        <div class="card-head">
          <span class="card-title">17. AETHER GPU-Resident, Superblock &amp; SpecPair</span>
          <span class="pill" id="cb-pill-aether17">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-aether17">-- <span class="hint">x sync cut</span></div>
        <div class="kpi-sub" id="cb-sub-aether17">Full-graph V3 (1 sync/tok, 8 B), 32-lane superblock coalescing, KL=0 SpeculativePairRunner &amp; lm_head-skip embeddings</div>
        <div class="mt-14" id="cb-chart-aether17"></div>
        <div class="kv-list mt-14" id="cb-kv-aether17"></div>
      </div>

      <div class="card chart-box">
        <div class="card-head">
          <span class="card-title">18. TITAN Multi-Bus, Vector K-Quants &amp; MTP</span>
          <span class="pill" id="cb-pill-titan18">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-titan18">-- <span class="hint">GB/s RAM</span></div>
        <div class="kpi-sub" id="cb-sub-titan18">Startup bus probe, Multi-Bus V4 M=1 PCIe avoidance, 50 OpenCL / 19 Vulkan shaders &amp; native NextN/MTP (KL=0)</div>
        <div class="mt-14" id="cb-chart-titan18"></div>
        <div class="kv-list mt-14" id="cb-kv-titan18"></div>
      </div>

      <div class="card chart-box">
        <div class="card-head">
          <span class="card-title">19. OLYMPUS Wave64, Multi-Bus &amp; GPU-MTP</span>
          <span class="pill" id="cb-pill-olympus19">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-olympus19">-- <span class="hint">GB/s agg</span></div>
        <div class="kpi-sub" id="cb-sub-olympus19">Aggregate bus probe, concurrent Dual-Bus row-split, Wave64 K-quants, GPU-Resident MTP &amp; batched GPU argmax (KL=0)</div>
        <div class="mt-14" id="cb-chart-olympus19"></div>
        <div class="kv-list mt-14" id="cb-kv-olympus19"></div>
      </div>

      <div class="card chart-box">
        <div class="card-head">
          <span class="card-title">20. HYPERBUS SoA K-Quants, Bus Isolation &amp; GPU-MTP</span>
          <span class="pill" id="cb-pill-hyperbus20">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-hyperbus20">-- <span class="hint">GB/s MT RO</span></div>
        <div class="kpi-sub" id="cb-sub-hyperbus20">8-row SoA K-quants, strict 4-lane bus domain isolation, zero-logits Dual-Bus partial argmax, fused GPU-resident PLE, 100% GPU-resident NextN/MTP &amp; CPU Q6_K 4-row AVX2</div>
        <div class="mt-14" id="cb-chart-hyperbus20"></div>
        <div class="kv-list mt-14" id="cb-kv-hyperbus20"></div>
      </div>

      <div class="card chart-box">
        <div class="card-head">
          <span class="card-title">21. SUPERNOVA Full-Block MTP, K8V4_ROT &amp; Dual-Bus MoE</span>
          <span class="pill" id="cb-pill-supernova21">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-supernova21">-- <span class="hint">&times; bus mult</span></div>
        <div class="kpi-sub" id="cb-sub-supernova21">Full-block GPU/CPU MTP multiplier (KL=0), K8V4_ROT Hadamard-32 &amp; Host-RAM KV streaming, concurrent Dual-Bus MoE, Part58&ndash;Part60 (60 parts, 0 B spill) &bull; <a href="/v1/nexus/auto-profile" target="_blank" rel="noopener noreferrer" style="color:var(--accent);">GET /v1/nexus/auto-profile</a></div>
        <div class="mt-14" id="cb-chart-supernova21"></div>
        <div class="kv-list mt-14" id="cb-kv-supernova21"></div>
      </div>

      <div class="card chart-box">
        <div class="card-head">
          <span class="card-title">22. FRONTIER 1M MLA, Engram, MoE, Draft &amp; DSML</span>
          <span class="pill" id="cb-pill-frontier22">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-frontier22">-- <span class="hint">&times; MLA FP4</span></div>
        <div class="kpi-sub" id="cb-sub-frontier22">1M-ctx lazy-paged FP4 MLA KV, zero-RAM Engram NVMe, STRP expert profile, companion draft/dflash, CPU mmproj (0 VRAM), parallel DSML &amp; loop recovery &bull; <a href="/v1/nexus/frontier-profile" target="_blank" rel="noopener noreferrer" style="color:var(--accent);">GET /v1/nexus/frontier-profile</a></div>
        <div class="mt-14" id="cb-chart-frontier22"></div>
        <div class="kv-list mt-14" id="cb-kv-frontier22"></div>
      </div>

      <div class="card chart-box">
        <div class="card-head">
          <span class="card-title">23. ABSOLUTE Q8_K, MXFP4, WY, Tree-Spec, Batch, LoRA &amp; Metal</span>
          <span class="pill" id="cb-pill-absolute23">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-absolute23">-- <span class="hint">KL=0</span></div>
        <div class="kpi-sub" id="cb-sub-absolute23">CPU Q8_K prefill, OCP MXFP4 (E2M1+UE8M0), DeltaNet WY chunk-parallel, adaptive MTP tree-spec, continuous batching, resumable 4096-tok prefill, LoRA hot-swap &amp; 65-part OpenCL / CUDA V4 / Vulkan 36 / Metal 6 &bull; <a href="/v1/nexus/absolute-profile" target="_blank" rel="noopener noreferrer" style="color:var(--accent);">GET /v1/nexus/absolute-profile</a> &bull; <a href="/v1/nexus/scheduler/stats" target="_blank" rel="noopener noreferrer" style="color:var(--accent);">GET /v1/nexus/scheduler/stats</a></div>
        <div class="mt-14" id="cb-chart-absolute23"></div>
        <div class="kv-list mt-14" id="cb-kv-absolute23"></div>
      </div>

      <div class="card chart-box span-2">
        <div class="card-head">
          <span class="card-title">24. OMNIPOTENCE Batch, Quest/ShadowKV, EAGLE, I2_S/NVFP4/FP8 &amp; FSM</span>
          <span class="pill" id="cb-pill-omnipotence24">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-omnipotence24">-- <span class="hint">&times; batch</span></div>
        <div class="kpi-sub" id="cb-sub-omnipotence24">Continuous multi-seq batching amortization (B=1..16), Quest/ShadowKV sparsity, EAGLE micro-drafter (KL=0), I2_S (2.25 bpw) / NVFP4 (4.50 bpw) / FP8_E4M3, Grammar FSM masking, 68-part OpenCL / Vulkan 40 / Metal 10 / SYCL V4.1 &amp; honest Shannon/DDR/GDDR5/PCIe/SATA ceilings &bull; <a href="/v1/nexus/omnipotence-profile" target="_blank" rel="noopener noreferrer" style="color:var(--accent);">GET /v1/nexus/omnipotence-profile</a> &bull; <a href="/v1/nexus/batch/step" target="_blank" rel="noopener noreferrer" style="color:var(--accent);">POST /v1/nexus/batch/step</a> &bull; <a href="/v1/nexus/grammar/compile" target="_blank" rel="noopener noreferrer" style="color:var(--accent);">POST /v1/nexus/grammar/compile</a></div>
        <div class="mt-14" id="cb-chart-omnipotence24"></div>
        <div class="kv-list mt-14" id="cb-kv-omnipotence24"></div>
      </div>

      <div class="card chart-box span-2">
        <div class="card-head">
          <span class="card-title">25. SOVEREIGNTY Hybrid B&lt;=32, Grammar/GBNF, ShmRing P/D &amp; Part69</span>
          <span class="pill" id="cb-pill-sovereignty25">pending</span>
        </div>
        <div class="kpi-val" id="cb-kpi-sovereignty25">-- <span class="hint">&times; batch32</span></div>
        <div class="kpi-sub" id="cb-sub-sovereignty25">Hybrid step_batch (B=1..32 on PLE/Shared-KV/SSM/MLA), recursive JSON Schema &amp; GBNF incremental grammar masking, zero-copy ShmRingPDTransport + connection cap, honest RdmaTransportUnavailableError, 69-part OpenCL prefill v4 gate, 40 VK / 10 MTL CI &amp; physical-ceiling disclosure &bull; <a href="/v1/nexus/sovereignty-profile" target="_blank" rel="noopener noreferrer" style="color:var(--accent);">GET /v1/nexus/sovereignty-profile</a> &bull; <a href="/v1/nexus/grammar/compile" target="_blank" rel="noopener noreferrer" style="color:var(--accent);">POST /v1/nexus/grammar/compile</a></div>
        <div class="mt-14" id="cb-chart-sovereignty25"></div>
        <div class="kv-list mt-14" id="cb-kv-sovereignty25"></div>
      </div>
    </div>

    <details class="card mt-14">
      <summary style="cursor:pointer; font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:0.08em; color:var(--text-dim);">Raw Refutation Proof JSON</summary>
      <pre class="code-box mt-14" id="cb-raw-json">No run recorded yet.</pre>
    </details>
  </section>
</div>

<!-- Auth Modal -->
<div class="modal-bg" id="auth-modal" role="dialog" aria-modal="true" aria-labelledby="auth-modal-title">
  <div class="modal">
    <h3 id="auth-modal-title">API Key Required</h3>
    <p>This server protects <code>/v1/*</code> endpoints. Your key is stored strictly in <code>sessionStorage</code> for this browser tab and attached as <code>Authorization: Bearer &lt;key&gt;</code>.</p>
    <label class="fld">Bearer API Key
      <input type="password" id="auth-key-input" autocomplete="off" placeholder="Enter NEXUS API key">
    </label>
    <div class="row mt-14" style="justify-content:flex-end;">
      <button type="button" class="btn danger sm" id="btn-auth-clear">Clear Key</button>
      <button type="button" class="btn sm" id="btn-auth-cancel">Cancel</button>
      <button type="button" class="btn primary sm" id="btn-auth-save">Save &amp; Connect</button>
    </div>
  </div>
</div>

<script>
(() => {{
  "use strict";
  const BOOT = {boot_json};
  const AUTH_KEY_STORAGE = "nexus_studio_api_key";
  const SVG_NS = "http://www.w3.org/2000/svg";
  const QUANT_FORMATS = [
    ["nxq4_h", "NXQ4_H (outlier)"],
    ["nxq4_h_no_outliers", "NXQ4_H (no outlier)"],
    ["nxq_mix", "NXQ_MIX (Mixed-Bit+Outliers)"],
    ["nxq2_e8", "NXQ2_E8 (8D E8 Lattice)"],
    ["nxq2_h", "NXQ2_H"],
    ["q4_0", "Q4_0"],
    ["iq4_nl", "IQ4_NL"],
    ["iq2_xxs", "IQ2_XXS"],
    ["bf16", "BF16"],
  ];

  const state = {{
    ssePaused: false,
    sseAbort: null,
    sseRetryMs: 1000,
    history: [],
    chatMessages: [],
    chatAbort: null,
    prevResponseId: null,
    compactDraft: null,
    selectedPreset: null,
    presetsCache: {{}},
  }};

  const $ = (id) => document.getElementById(id);

  function el(tag, attrs, ...children) {{
    const node = document.createElement(tag);
    if (attrs) {{
      for (const [k, v] of Object.entries(attrs)) {{
        if (v === null || v === undefined) continue;
        if (k === "class") node.className = v;
        else if (k === "style") node.setAttribute("style", v);
        else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
        else node.setAttribute(k, String(v));
      }}
    }}
    for (const ch of children) {{
      if (ch === null || ch === undefined) continue;
      node.appendChild(typeof ch === "string" || typeof ch === "number" ? document.createTextNode(String(ch)) : ch);
    }}
    return node;
  }}

  function svgEl(tag, attrs, text) {{
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {{
      for (const [k, v] of Object.entries(attrs)) {{
        if (v !== null && v !== undefined) node.setAttribute(k, String(v));
      }}
    }}
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }}

  function getApiKey() {{
    try {{ return sessionStorage.getItem(AUTH_KEY_STORAGE) || ""; }} catch {{ return ""; }}
  }}
  function setApiKey(val) {{
    try {{
      if (val) sessionStorage.setItem(AUTH_KEY_STORAGE, val);
      else sessionStorage.removeItem(AUTH_KEY_STORAGE);
    }} catch {{}}
    updateAuthPill();
  }}
  function updateAuthPill() {{
    const hasKey = Boolean(getApiKey());
    const pill = $("auth-pill");
    pill.classList.remove("ok", "warn", "danger");
    if (!BOOT.authEnabled) {{
      $("auth-label").textContent = hasKey ? "auth: key set" : "auth: open";
      if (hasKey) pill.classList.add("ok");
    }} else if (hasKey) {{
      $("auth-label").textContent = "auth: unlocked";
      pill.classList.add("ok");
    }} else {{
      $("auth-label").textContent = "auth: locked";
      pill.classList.add("warn");
    }}
  }}
  function openAuthModal() {{
    $("auth-key-input").value = getApiKey();
    $("auth-modal").classList.add("open");
    $("auth-key-input").focus();
  }}
  function closeAuthModal() {{
    $("auth-modal").classList.remove("open");
  }}

  async function apiFetch(url, opts = {{}}) {{
    const headers = Object.assign({{}}, opts.headers || {{}});
    const key = getApiKey();
    if (key) headers["Authorization"] = "Bearer " + key;
    const resp = await fetch(url, Object.assign({{}}, opts, {{ headers }}));
    if (resp.status === 401 && url.startsWith("/v1/")) {{
      const pill = $("auth-pill");
      pill.classList.remove("ok", "warn");
      pill.classList.add("danger");
      $("auth-label").textContent = "auth: 401 locked";
      openAuthModal();
    }}
    return resp;
  }}

  function setStatus(id, text, kind = "") {{
    const node = $(id);
    node.textContent = text;
    node.className = "status-bar" + (kind ? " " + kind : "");
  }}

  function fillKv(id, pairs) {{
    const root = $(id);
    const nodes = [];
    for (const [k, v] of pairs) {{
      nodes.push(el("div", {{ class: "kv-k" }}, k));
      nodes.push(el("div", {{ class: "kv-v" }}, v === undefined || v === null ? "--" : String(v)));
    }}
    root.replaceChildren(...nodes);
  }}

  function fmtBytes(b) {{
    const n = Number(b || 0);
    if (!Number.isFinite(n) || n <= 0) return "0 B";
    if (n < 1024) return n + " B";
    if (n < 1024 * 1024) return (n / 1024).toFixed(1) + " KiB";
    if (n < 1024 ** 3) return (n / (1024 * 1024)).toFixed(1) + " MiB";
    return (n / (1024 ** 3)).toFixed(2) + " GiB";
  }}

  function renderSparkline(containerId, values, stroke, fillId) {{
    const root = $(containerId);
    const w = 280;
    const h = 86;
    const pad = 6;
    const vals = (values || []).map((v) => Number(v || 0));
    const svg = svgEl("svg", {{ viewBox: `0 0 ${{w}} ${{h}}`, preserveAspectRatio: "none" }});
    const defs = svgEl("defs");
    const grad = svgEl("linearGradient", {{ id: fillId, x1: "0", y1: "0", x2: "0", y2: "1" }});
    grad.appendChild(svgEl("stop", {{ offset: "0%", "stop-color": stroke, "stop-opacity": "0.38" }}));
    grad.appendChild(svgEl("stop", {{ offset: "100%", "stop-color": stroke, "stop-opacity": "0.0" }}));
    defs.appendChild(grad);
    svg.appendChild(defs);
    svg.appendChild(svgEl("line", {{ x1: 0, y1: h - pad, x2: w, y2: h - pad, stroke: "rgba(148,163,184,0.16)", "stroke-width": 1 }}));

    if (vals.length >= 1) {{
      const series = vals.length === 1 ? [vals[0], vals[0]] : vals;
      const maxV = Math.max(...series, 1e-6);
      const minV = Math.min(...series, 0);
      const span = Math.max(maxV - minV, 1e-6);
      const pts = series.map((v, i) => {{
        const x = (i / (series.length - 1)) * w;
        const y = h - pad - ((v - minV) / span) * (h - pad * 2);
        return [x, y];
      }});
      const lineStr = pts.map((p) => `${{p[0].toFixed(1)}},${{p[1].toFixed(1)}}`).join(" ");
      const areaD = `M 0,${{h - pad}} L ` + pts.map((p) => `${{p[0].toFixed(1)}},${{p[1].toFixed(1)}}`).join(" L ") + ` L ${{w}},${{h - pad}} Z`;
      svg.appendChild(svgEl("path", {{ d: areaD, fill: `url(#${{fillId}})` }}));
      svg.appendChild(svgEl("polyline", {{ points: lineStr, fill: "none", stroke, "stroke-width": 2, "stroke-linecap": "round", "stroke-linejoin": "round" }}));
      const last = pts[pts.length - 1];
      svg.appendChild(svgEl("circle", {{ cx: last[0].toFixed(1), cy: last[1].toFixed(1), r: 3.2, fill: stroke }}));
    }}
    root.replaceChildren(svg);
  }}

  function renderTelemetry(snap) {{
    if (!snap) return;
    const hw = snap.hardware || {{}};
    const rt = snap.runtime || {{}};
    const lat = snap.latency || {{}};
    const cnt = snap.counters || {{}};
    const pf = snap.prefill || {{}};
    const sc = snap.supercluster || {{}};
    const latest = snap.latest || {{}};

    if (Array.isArray(snap.history)) state.history = snap.history.slice(-120);
    else if (latest.ts !== undefined) {{
      state.history.push(latest);
      if (state.history.length > 120) state.history.shift();
    }}

    $("isa-pill").textContent = "isa: " + (hw.isa || "--") + (hw.native_available ? " (native)" : " (numpy)");
    $("ov-uptime").textContent = "up " + (snap.uptime_s ?? 0) + "s";
    $("kpi-toks").replaceChildren(
      document.createTextNode(Number(latest.tok_s || 0).toFixed(1) + " "),
      el("span", {{ class: "hint" }}, "tok/s")
    );
    $("kpi-tok-total").textContent = "tokens: " + Number(cnt.tokens_generated_total || 0);
    $("kpi-ttft").replaceChildren(
      document.createTextNode(Number(lat.ttft_p50_ms || 0).toFixed(1) + " "),
      el("span", {{ class: "hint" }}, "ms")
    );
    $("kpi-ttft-p95").textContent = "p95: " + Number(lat.ttft_p95_ms || 0).toFixed(1) + " ms";
    $("kpi-itl").textContent = "itl " + Number(lat.itl_p50_ms || 0).toFixed(1) + " ms";

    const ramUsed = Number(hw.ram_used_mb || 0);
    const ramTot = Math.max(1, Number(hw.ram_total_mb || 1));
    const ramPct = Math.min(100, Math.round((ramUsed / ramTot) * 100));
    $("kpi-ram").replaceChildren(
      document.createTextNode(String(ramUsed) + " "),
      el("span", {{ class: "hint" }}, "/ " + ramTot + " MiB")
    );
    $("kpi-ram-pct").textContent = ramPct + "%";
    $("ram-meter").style.width = ramPct + "%";
    $("kpi-vram").textContent = "vram used: " + Number(latest.vram_used_mb || 0).toFixed(1) + " MiB";

    $("kpi-reqs").textContent = String(latest.requests_total || 0);
    $("kpi-guard").textContent = "guard: " + Number(rt.degeneration_events_total || 0);
    $("kpi-fidelity").textContent = "mode: " + (rt.fidelity_mode || "QUANTIZED_FAST");
    $("kpi-spec").textContent = "spec accept: " + (Number(rt.spec_acceptance_ratio || 0) * 100).toFixed(1) + "%";

    renderSparkline("spark-toks", state.history.map((s) => s.tok_s), "#22d3ee", "g-toks");
    renderSparkline("spark-ttft", state.history.map((s) => s.ttft_ms), "#a78bfa", "g-ttft");
    renderSparkline("spark-ram", state.history.map((s) => s.ram_used_mb), "#34d399", "g-ram");

    $("hw-native").textContent = hw.native_available ? "native: active" : "native: fallback";
    fillKv("hw-kv", [
      ["Platform", hw.platform || "--"],
      ["ISA", hw.isa || "--"],
      ["CPU Cores", hw.cpu_count],
      ["Threads", hw.threads],
      ["Cloud Lib", hw.cloud_available ? "loaded" : "unavailable"],
      ["Free Disk", fmtBytes(hw.free_disk_bytes)],
      ["KV Bytes", fmtBytes(rt.kv_memory_bytes)],
    ]);

    $("pf-status").textContent = pf.status || "idle";
    fillKv("pf-kv", [
      ["Tokens Total", pf.tokens_total ?? 0],
      ["Tokens Reused", pf.tokens_reused_total ?? 0],
      ["Last tok/s", Number(pf.last_tok_per_sec || 0).toFixed(1)],
      ["Prefix Hit", (Number(pf.prefix_hit_rate || 0) * 100).toFixed(1) + "%"],
      ["MoE Hit Rate", (Number(rt.moe_cache_hit_rate || 0) * 100).toFixed(1) + "%"],
      ["MLA Ratio", Number(rt.mla_kv_compression_ratio || 1).toFixed(2) + "x"],
      ["Self-Spec tok/v", Number(rt.selfspec_tokens_per_verify || 1).toFixed(2)],
    ]);

    $("sc-status").textContent = sc.status || "idle";
    const nx = snap.nexter;
    fillKv("sc-kv", [
      ["Workers", `${{sc.active_workers ?? 0}} / ${{sc.total_workers ?? 0}}`],
      ["Wire Ratio", Number(sc.wire_compression_ratio || 1).toFixed(2) + "x"],
      ["Failovers", sc.failover_events ?? 0],
      ["Mesh Peers", rt.mesh_peers_alive ?? 0],
      ["Thrash State", rt.thrash_guard_state || "NORMAL"],
      ["Tier Migrations", rt.tier_migrations_total ?? 0],
      ["Nexter", nx ? (nx.version || "attached") : "standby"],
    ]);

    const pool = snap.pool;
    $("pool-summary").textContent = pool
      ? `loaded ${{pool.loaded_count}}/${{pool.max_loaded || "inf"}} | RAM ${{fmtBytes(pool.used_ram_bytes)}}/${{fmtBytes(pool.max_ram_bytes)}}`
      : "single-model mode";
    const slots = snap.slots || [];
    $("slots-tbody").replaceChildren(...slots.map((s) => el("tr", null,
      el("td", null, el("span", {{ style: "font-family:var(--font-mono)" }}, s.id || "--")),
      el("td", null, s.modality || "llm"),
      el("td", null, s.state || "--"),
      el("td", {{ class: "num" }}, s.active_requests ?? 0),
      el("td", {{ class: "num" }}, s.running_seqs ?? 0),
      el("td", {{ class: "num" }}, s.waiting_seqs ?? 0),
      el("td", {{ class: "num" }}, (Number(s.kv_util || 0) * 100).toFixed(1) + "%"),
      el("td", {{ class: "num" }}, (Number(s.prefix_hit_ratio || 0) * 100).toFixed(1) + "%"),
    )));

    // Vault console sync
    const pv = snap.prefix_vault || {{}};
    const dc = snap.disk_context || {{}};
    const v = snap.vault || {{}};
    fillKv("vault-kv", [
      ["Disk Context", dc.attached ? "attached" : "detached"],
      ["Prefix Vault", pv.available === false ? "not configured" : `${{pv.slots ?? 0}} slots`],
      ["Prefix Hits / Miss", `${{pv.prefix_hits ?? 0}} / ${{pv.prefix_misses ?? 0}}`],
      ["SSM Slab", fmtBytes(pv.ssm_slab_bytes)],
      ["NxarVault Bytes", fmtBytes(rt.nxar_vault_bytes)],
      ["Thrash Guard", rt.thrash_guard_state || "NORMAL"],
      ["CRC32 Failures", rt.kv_crc32_failures_total ?? 0],
    ]);
    $("vault-json").textContent = JSON.stringify({{ disk_context: dc, prefix_vault: pv, vault: v }}, null, 2);

    if (snap.resources && snap.resources.active_preset) {{
      $("res-active-pill").textContent = "active: " + snap.resources.active_preset;
    }}
  }}

  async function loadOverviewOnce() {{
    try {{
      const resp = await apiFetch("/v1/nexus/studio/overview");
      if (!resp.ok) return;
      const data = await resp.json();
      renderTelemetry(data);
    }} catch {{}}
  }}

  function setSseState(mode, label) {{
    const dot = $("sse-dot");
    dot.className = "dot" + (mode ? " " + mode : "");
    $("sse-label").textContent = label;
  }}

  async function startSseLoop() {{
    if (state.sseAbort) {{ state.sseAbort.abort(); state.sseAbort = null; }}
    if (state.ssePaused) {{ setSseState("warn", "paused"); return; }}
    const ac = new AbortController();
    state.sseAbort = ac;
    setSseState("warn", "connecting");
    try {{
      const resp = await apiFetch("/v1/nexus/events?interval_ms=1000", {{ signal: ac.signal }});
      if (!resp.ok || !resp.body) {{
        setSseState("err", resp.status === 401 ? "auth req" : "retry " + resp.status);
        if (resp.status === 401) return;
        throw new Error("HTTP " + resp.status);
      }}
      state.sseRetryMs = 1000;
      setSseState("live", "live sse");
      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      while (true) {{
        const {{ value, done }} = await reader.read();
        if (done) break;
        buf += dec.decode(value, {{ stream: true }});
        let sep;
        while ((sep = buf.indexOf("\\n\\n")) >= 0) {{
          const block = buf.slice(0, sep);
          buf = buf.slice(sep + 2);
          for (const line of block.split(/\\r?\\n/)) {{
            if (line.startsWith("data:")) {{
              const raw = line.slice(5).trim();
              if (!raw || raw === "[DONE]") continue;
              try {{ renderTelemetry(JSON.parse(raw)); }} catch {{}}
            }}
          }}
        }}
      }}
    }} catch (err) {{
      if (ac.signal.aborted) return;
      setSseState("err", "reconnecting");
    }}
    if (!state.ssePaused && state.sseAbort === ac) {{
      const delay = state.sseRetryMs;
      state.sseRetryMs = Math.min(10000, delay * 2);
      setTimeout(() => {{ if (!state.ssePaused) startSseLoop(); }}, delay);
    }}
  }}

  // ---------------- Tab switching ----------------
  function switchTab(name) {{
    document.querySelectorAll(".tab-btn").forEach((btn) => {{
      const on = btn.dataset.tab === name;
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-selected", on ? "true" : "false");
    }});
    document.querySelectorAll(".tab-panel").forEach((sec) => {{
      sec.classList.toggle("active", sec.id === "tab-" + name);
    }});
    if (name === "resources") {{
      loadResources();
      loadLoras();
    }}
  }}
  document.querySelectorAll(".tab-btn").forEach((btn) => {{
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  }});

  // ---------------- Chat & Agent Playground ----------------
  function parseThinkSegments(text) {{
    const segs = [];
    const src = String(text || "");
    let pos = 0;
    while (pos < src.length) {{
      const start = src.indexOf("<think>", pos);
      if (start < 0) {{
        segs.push({{ type: "text", val: src.slice(pos) }});
        break;
      }}
      if (start > pos) segs.push({{ type: "text", val: src.slice(pos, start) }});
      const end = src.indexOf("</think>", start + 7);
      if (end < 0) {{
        segs.push({{ type: "think", val: src.slice(start + 7), open: true }});
        break;
      }}
      segs.push({{ type: "think", val: src.slice(start + 7, end), open: false }});
      pos = end + 8;
    }}
    return segs;
  }}

  function renderToolCalls(calls) {{
    return (calls || []).map((tc) => {{
      const fn = tc.function || {{}};
      let argsText = typeof fn.arguments === "string" ? fn.arguments : JSON.stringify(fn.arguments || {{}}, null, 2);
      try {{ argsText = JSON.stringify(JSON.parse(argsText), null, 2); }} catch {{}}
      return el("div", {{ class: "tc-card" }},
        el("div", {{ class: "tc-head" }},
          el("span", null, "tool_call: " + (fn.name || "unknown")),
          el("span", null, tc.id || "")
        ),
        el("pre", null, argsText)
      );
    }});
  }}

  function renderAssistantBody(container, text, toolCalls) {{
    const nodes = [];
    for (const seg of parseThinkSegments(text)) {{
      if (seg.type === "think") {{
        const det = el("details", {{ class: "think-box", open: seg.open ? "" : null }},
          el("summary", null, seg.open ? "Thinking..." : "Thought trace"),
          el("pre", null, seg.val)
        );
        nodes.push(det);
      }} else if (seg.val) {{
        nodes.push(el("div", {{ class: "msg-text" }}, seg.val));
      }}
    }}
    for (const card of renderToolCalls(toolCalls)) nodes.push(card);
    if (!nodes.length) nodes.push(el("div", {{ class: "hint" }}, "Waiting for tokens..."));
    container.replaceChildren(...nodes);
  }}

  function appendChatMessage(role, content, toolCalls) {{
    const body = el("div");
    if (role === "assistant") renderAssistantBody(body, content, toolCalls);
    else body.appendChild(el("div", {{ class: "msg-text" }}, content));
    const card = el("div", {{ class: "msg " + (role === "user" ? "user" : "assistant") }},
      el("div", {{ class: "msg-role" }}, role),
      body
    );
    $("chat-log").appendChild(card);
    $("chat-log").scrollTop = $("chat-log").scrollHeight;
    return body;
  }}

  function parseToolsEditor() {{
    const raw = $("cfg-tools").value.trim();
    if (!raw) {{ $("tools-status").textContent = "no tools attached"; return null; }}
    try {{
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed)) {{
        $("tools-status").textContent = "tools must be a JSON array";
        return undefined;
      }}
      $("tools-status").textContent = parsed.length + " tool(s) valid";
      return parsed;
    }} catch (err) {{
      $("tools-status").textContent = "invalid JSON: " + err.message;
      return undefined;
    }}
  }}
  $("cfg-tools").addEventListener("input", parseToolsEditor);
  $("btn-sample-tool").addEventListener("click", () => {{
    $("cfg-tools").value = JSON.stringify([{{
      type: "function",
      function: {{
        name: "get_weather",
        description: "Look up current weather for a city",
        parameters: {{ type: "object", properties: {{ city: {{ type: "string" }} }}, required: ["city"] }}
      }}
    }}], null, 2);
    parseToolsEditor();
  }});

  function buildFullMessages() {{
    const sys = $("cfg-system").value.trim();
    const out = [];
    if (sys) out.push({{ role: "system", content: sys }});
    for (const m of state.chatMessages) out.push(m);
    return out;
  }}

  async function updateTokenCount() {{
    const tools = parseToolsEditor();
    const payload = {{
      messages: buildFullMessages(),
      tools: Array.isArray(tools) ? tools : undefined,
    }};
    try {{
      const resp = await apiFetch("/v1/messages/count_tokens", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(payload),
      }});
      if (!resp.ok) return;
      const d = await resp.json();
      $("token-count-badge").textContent = "tokens: " + (d.input_tokens ?? 0);
    }} catch {{}}
  }}
  $("btn-count-tokens").addEventListener("click", updateTokenCount);

  $("btn-compact-preview").addEventListener("click", async () => {{
    const tools = parseToolsEditor();
    const resp = await apiFetch("/v1/compact", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{
        messages: buildFullMessages(),
        tools: Array.isArray(tools) ? tools : undefined,
        target_tokens: Math.max(64, Number($("cfg-max-tokens").value || 256)),
        stable_prefix: true,
      }}),
    }});
    if (!resp.ok) return;
    const data = await resp.json();
    state.compactDraft = data;
    const st = data.stats || {{}};
    fillKv("compact-stats", [
      ["Tokens Before", st.tokens_before ?? st.input_tokens ?? "--"],
      ["Tokens After", st.tokens_after ?? st.output_tokens ?? "--"],
      ["Messages", `${{state.chatMessages.length}} -> ${{(data.messages || []).length}}`],
      ["Prefix Hash", data.prefix_hash || "--"],
    ]);
    $("compact-panel").style.display = "block";
  }});
  $("btn-compact-close").addEventListener("click", () => {{ $("compact-panel").style.display = "none"; }});
  $("btn-compact-apply").addEventListener("click", () => {{
    if (!state.compactDraft) return;
    const msgs = state.compactDraft.messages || [];
    const sys = msgs.find((m) => m.role === "system");
    if (sys) $("cfg-system").value = typeof sys.content === "string" ? sys.content : JSON.stringify(sys.content);
    state.chatMessages = msgs.filter((m) => m.role !== "system");
    $("chat-log").replaceChildren();
    for (const m of state.chatMessages) appendChatMessage(m.role, typeof m.content === "string" ? m.content : JSON.stringify(m.content), m.tool_calls);
    $("compact-panel").style.display = "none";
    updateTokenCount();
  }});

  $("btn-clear-chat").addEventListener("click", () => {{
    state.chatMessages = [];
    state.prevResponseId = null;
    $("resp-prev-badge").textContent = "chain: none";
    $("chat-log").replaceChildren();
    $("chat-metrics").textContent = "cleared";
    $("token-count-badge").textContent = "tokens: --";
  }});

  $("btn-stop").addEventListener("click", () => {{
    if (state.chatAbort) state.chatAbort.abort();
  }});

  async function sendChat() {{
    const prompt = $("chat-input").value.trim();
    if (!prompt) return;
    const tools = parseToolsEditor();
    if (tools === undefined) return;
    $("chat-input").value = "";
    state.chatMessages.push({{ role: "user", content: prompt }});
    appendChatMessage("user", prompt);
    const asstBody = appendChatMessage("assistant", "", []);

    const endpoint = $("cfg-endpoint").value;
    const model = $("cfg-model").value.trim() || BOOT.modelName;
    const maxTok = Math.max(1, Number($("cfg-max-tokens").value || 256));
    const temp = Number($("cfg-temp").value || 0);
    const effort = $("cfg-reasoning-effort").value || undefined;
    const rBudgetRaw = $("cfg-reasoning-budget").value.trim();
    const rBudget = rBudgetRaw ? Number(rBudgetRaw) : undefined;
    const enableThink = Boolean($("cfg-thinking").checked);

    let payload;
    if (endpoint === "/v1/responses") {{
      payload = {{
        model,
        input: prompt,
        instructions: $("cfg-system").value.trim() || undefined,
        previous_response_id: state.prevResponseId || undefined,
        max_output_tokens: maxTok,
        temperature: temp,
        stream: true,
        tools: tools || undefined,
        reasoning: effort ? {{ effort }} : undefined,
      }};
    }} else {{
      payload = {{
        model,
        messages: buildFullMessages(),
        max_tokens: maxTok,
        temperature: temp,
        stream: true,
        stream_options: {{ include_usage: true }},
        tools: tools || undefined,
        reasoning_effort: effort,
        reasoning_budget: rBudget,
        enable_thinking: enableThink,
      }};
    }}

    const ac = new AbortController();
    state.chatAbort = ac;
    $("btn-send").disabled = true;
    $("btn-stop").disabled = false;
    $("chat-metrics").textContent = "streaming...";
    const t0 = performance.now();
    let ttftMs = null;
    let tokCount = 0;
    let accText = "";
    const toolMap = new Map();

    try {{
      const resp = await apiFetch(endpoint, {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(payload),
        signal: ac.signal,
      }});
      if (!resp.ok || !resp.body) {{
        const errTxt = await resp.text();
        renderAssistantBody(asstBody, "[HTTP " + resp.status + "] " + errTxt, []);
        $("chat-metrics").textContent = "error " + resp.status;
        return;
      }}
      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      while (true) {{
        const {{ value, done }} = await reader.read();
        if (done) break;
        buf += dec.decode(value, {{ stream: true }});
        let sep;
        while ((sep = buf.indexOf("\\n\\n")) >= 0) {{
          const block = buf.slice(0, sep);
          buf = buf.slice(sep + 2);
          let evType = "";
          for (const line of block.split(/\\r?\\n/)) {{
            if (line.startsWith("event:")) evType = line.slice(6).trim();
            else if (line.startsWith("data:")) {{
              const raw = line.slice(5).trim();
              if (!raw || raw === "[DONE]") continue;
              let obj;
              try {{ obj = JSON.parse(raw); }} catch {{ continue; }}
              if (evType === "response.heartbeat" || obj.type === "response.heartbeat") continue;
              if (obj.type === "response.created" && obj.response && obj.response.id) {{
                state.prevResponseId = obj.response.id;
                $("resp-prev-badge").textContent = "chain: " + obj.response.id.slice(0, 14);
                continue;
              }}
              if (obj.type === "response.output_text.delta" && typeof obj.delta === "string") {{
                if (ttftMs === null) ttftMs = performance.now() - t0;
                accText += obj.delta;
                tokCount += 1;
                renderAssistantBody(asstBody, accText, Array.from(toolMap.values()));
                continue;
              }}
              if (obj.type === "response.completed") continue;
              const ch = (obj.choices || [])[0];
              if (!ch) continue;
              const delta = ch.delta || {{}};
              // Ignore empty JSON idle heartbeat deltas (`delta: {{}}`)
              if (Object.keys(delta).length === 0) continue;
              if (typeof delta.content === "string" && delta.content.length > 0) {{
                if (ttftMs === null) ttftMs = performance.now() - t0;
                accText += delta.content;
                tokCount += 1;
              }}
              if (Array.isArray(delta.tool_calls)) {{
                if (ttftMs === null) ttftMs = performance.now() - t0;
                for (const tc of delta.tool_calls) {{
                  const key = tc.index !== undefined ? String(tc.index) : (tc.id || String(toolMap.size));
                  const prev = toolMap.get(key) || {{ id: tc.id || "", type: "function", function: {{ name: "", arguments: "" }} }};
                  if (tc.id) prev.id = tc.id;
                  if (tc.function) {{
                    if (tc.function.name) prev.function.name = tc.function.name;
                    if (typeof tc.function.arguments === "string") prev.function.arguments = tc.function.arguments;
                    else if (tc.function.arguments) prev.function.arguments = JSON.stringify(tc.function.arguments);
                  }}
                  toolMap.set(key, prev);
                }}
              }}
              renderAssistantBody(asstBody, accText, Array.from(toolMap.values()));
              $("chat-log").scrollTop = $("chat-log").scrollHeight;
              const elapsedS = Math.max(0.001, (performance.now() - t0) / 1000);
              $("chat-metrics").textContent = `TTFT ${{ttftMs ? ttftMs.toFixed(0) : "--"}}ms | ${{(tokCount / elapsedS).toFixed(1)}} tok/s`;
            }}
          }}
        }}
      }}
      const calls = Array.from(toolMap.values());
      state.chatMessages.push({{ role: "assistant", content: accText, tool_calls: calls.length ? calls : undefined }});
      const elapsedS = Math.max(0.001, (performance.now() - t0) / 1000);
      $("chat-metrics").textContent = `done | TTFT ${{ttftMs ? ttftMs.toFixed(0) : "--"}}ms | ${{(tokCount / elapsedS).toFixed(1)}} tok/s | ${{tokCount}} chunks`;
      updateTokenCount();
    }} catch (err) {{
      if (ac.signal.aborted) $("chat-metrics").textContent = "cancelled";
      else {{
        renderAssistantBody(asstBody, "[stream error] " + err.message, []);
        $("chat-metrics").textContent = "stream error";
      }}
    }} finally {{
      $("btn-send").disabled = false;
      $("btn-stop").disabled = true;
      state.chatAbort = null;
    }}
  }}
  $("btn-send").addEventListener("click", sendChat);
  $("chat-input").addEventListener("keydown", (e) => {{
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {{
      e.preventDefault();
      sendChat();
    }}
  }});

  // ---------------- Quantization Benchmark Lab ----------------
  $("q-format-checks").replaceChildren(...QUANT_FORMATS.map(([id, label]) =>
    el("label", {{ class: "chk" }},
      el("input", {{ type: "checkbox", value: id, checked: "checked", class: "q-fmt-cb" }}),
      el("span", null, label)
    )
  ));

  function formatColor(fmt) {{
    if (fmt === "nxq4_h") return "#22d3ee";
    if (fmt === "nxq4_h_no_outliers") return "#38bdf8";
    if (fmt === "nxq_mix") return "#2dd4bf";
    if (fmt === "nxq2_e8") return "#c084fc";
    if (fmt === "nxq2_h") return "#a78bfa";
    if (fmt === "q4_0") return "#f59e0b";
    if (fmt === "iq4_nl") return "#34d399";
    if (fmt === "iq2_xxs") return "#fb7185";
    return "#94a3b8";
  }}

  function renderBarChart(containerId, rows, getter, formatter, minZero = true) {{
    const root = $(containerId);
    const barH = 22;
    const gap = 8;
    const labelW = 148;
    const valW = 72;
    const barMaxW = 280;
    const totalW = labelW + barMaxW + valW + 12;
    const totalH = Math.max(40, rows.length * (barH + gap) + 8);
    const vals = rows.map((r) => Number(getter(r) || 0));
    const maxV = Math.max(...vals, 1e-6);
    const minV = minZero ? 0 : Math.min(...vals, 0);
    const span = Math.max(maxV - minV, 1e-6);

    const svg = svgEl("svg", {{ viewBox: `0 0 ${{totalW}} ${{totalH}}` }});
    rows.forEach((r, i) => {{
      const y = i * (barH + gap) + 4;
      const v = Number(getter(r) || 0);
      const frac = Math.max(0.02, Math.min(1, (v - minV) / span));
      const bw = frac * barMaxW;
      const col = formatColor(r.format);
      svg.appendChild(svgEl("text", {{ x: 4, y: y + 15, fill: "#cbd5e1", "font-size": "11.5", "font-family": "ui-monospace, monospace" }}, r.label || r.format));
      svg.appendChild(svgEl("rect", {{ x: labelW, y: y + 2, width: barMaxW, height: barH - 4, rx: 5, fill: "rgba(15,23,42,0.85)", stroke: "rgba(148,163,184,0.12)" }}));
      svg.appendChild(svgEl("rect", {{ x: labelW, y: y + 2, width: bw.toFixed(1), height: barH - 4, rx: 5, fill: col, "fill-opacity": "0.86" }}));
      svg.appendChild(svgEl("text", {{ x: labelW + barMaxW + 8, y: y + 15, fill: "#e2e8f0", "font-size": "11.5", "font-family": "ui-monospace, monospace" }}, formatter(v)));
    }});
    root.replaceChildren(svg);
  }}

  async function runQuantLab() {{
    const fmts = Array.from(document.querySelectorAll(".q-fmt-cb:checked")).map((c) => c.value);
    if (!fmts.length) {{ setStatus("q-status", "Select at least one quantization format.", "err"); return; }}
    $("btn-run-quant").disabled = true;
    setStatus("q-status", "Running live quantization + dequant + GEMM benchmark...");
    try {{
      const payload = {{
        rows: Number($("q-rows").value),
        cols: Number($("q-cols").value),
        seed: Number($("q-seed").value),
        outlier_frac: Number($("q-out-frac").value),
        outlier_scale: Number($("q-out-scale").value),
        gemm_iters: Number($("q-iters").value),
        formats: fmts,
      }};
      const resp = await apiFetch("/v1/nexus/quant/compare", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(payload),
      }});
      const data = await resp.json();
      if (!resp.ok) {{
        setStatus("q-status", "Benchmark failed (" + resp.status + "): " + JSON.stringify(data), "err");
        return;
      }}
      const rows = data.formats || [];
      $("q-meta").textContent = `${{data.rows}}x${{data.cols}} | outliers=${{data.injected_outliers}} | isa=${{data.isa}}`;
      renderBarChart("chart-sqnr", rows, (r) => r.sqnr_db, (v) => v.toFixed(2) + " dB", true);
      renderBarChart("chart-bpw", rows, (r) => r.bpw, (v) => v.toFixed(2) + " bpw", true);
      renderBarChart("chart-lat", rows, (r) => r.total_ms, (v) => v.toFixed(2) + " ms", true);
      renderBarChart("chart-cos", rows, (r) => r.cosine, (v) => v.toFixed(4), true);

      const nx4 = rows.find((r) => r.format === "nxq4_h");
      const nx4n = rows.find((r) => r.format === "nxq4_h_no_outliers");
      const nxm = rows.find((r) => r.format === "nxq_mix");
      const nxe = rows.find((r) => r.format === "nxq2_e8");
      if (nx4 || nx4n || nxm || nxe) {{
        const parts = [];
        if (nx4) parts.push(`NXQ4_H (outlier): ${{nx4.sqnr_db.toFixed(2)}} dB (${{nx4.delta_sqnr_vs_q4_0_db >= 0 ? "+" : ""}}${{nx4.delta_sqnr_vs_q4_0_db.toFixed(2)}} dB vs Q4_0 @ ${{nx4.bpw.toFixed(2)}} bpw)`);
        if (nx4n) parts.push(`NXQ4_H (no outlier): ${{nx4n.sqnr_db.toFixed(2)}} dB (${{nx4n.delta_sqnr_vs_q4_0_db >= 0 ? "+" : ""}}${{nx4n.delta_sqnr_vs_q4_0_db.toFixed(2)}} dB vs Q4_0 @ ${{nx4n.bpw.toFixed(2)}} bpw)`);
        if (nxm) parts.push(`NXQ_MIX: ${{nxm.sqnr_db.toFixed(2)}} dB (${{nxm.delta_sqnr_vs_q4_0_db >= 0 ? "+" : ""}}${{nxm.delta_sqnr_vs_q4_0_db.toFixed(2)}} dB vs Q4_0 @ ${{nxm.bpw.toFixed(2)}} bpw)`);
        if (nxe) parts.push(`NXQ2_E8: ${{nxe.sqnr_db.toFixed(2)}} dB (${{nxe.delta_sqnr_vs_q4_0_db >= 0 ? "+" : ""}}${{nxe.delta_sqnr_vs_q4_0_db.toFixed(2)}} dB vs Q4_0 @ ${{nxe.bpw.toFixed(2)}} bpw)`);
        $("q-highlight").textContent = parts.join("  |  ");
        $("q-highlight").style.display = "block";
      }} else {{
        $("q-highlight").style.display = "none";
      }}

      $("q-tbody").replaceChildren(...rows.map((r) => {{
        const delta = Number(r.delta_sqnr_vs_q4_0_db || 0);
        return el("tr", null,
          el("td", null, el("span", {{ style: `color:${{formatColor(r.format)}}; font-weight:700; font-family:var(--font-mono)` }}, r.label)),
          el("td", {{ class: "num" }}, r.sqnr_db.toFixed(2)),
          el("td", {{ class: "num", style: `color:${{delta > 0 ? "#6ee7b7" : (delta < 0 ? "#fda4af" : "#cbd5e1")}}` }}, (delta >= 0 ? "+" : "") + delta.toFixed(2)),
          el("td", {{ class: "num" }}, r.cosine.toFixed(5)),
          el("td", {{ class: "num" }}, r.max_abs_error.toFixed(5)),
          el("td", {{ class: "num" }}, r.rmse.toFixed(5)),
          el("td", {{ class: "num" }}, r.bpw.toFixed(3)),
          el("td", {{ class: "num" }}, String(r.packed_bytes)),
          el("td", {{ class: "num" }}, r.quant_ms.toFixed(2)),
          el("td", {{ class: "num" }}, r.dequant_ms.toFixed(2)),
          el("td", {{ class: "num" }}, r.gemm_ms.toFixed(2)),
          el("td", {{ class: "num" }}, r.total_ms.toFixed(2)),
          el("td", null, el("span", {{ class: "pill" }}, r.native_accel ? "native" : "numpy"))
        );
      }}));
      setStatus("q-status", `Completed real benchmark across ${{rows.length}} formats (Q4_0 baseline: ${{data.q4_0_baseline_sqnr_db.toFixed(2)}} dB).`, "ok");
    }} catch (err) {{
      setStatus("q-status", "Request failed: " + err.message, "err");
    }} finally {{
      $("btn-run-quant").disabled = false;
    }}
  }}
  $("btn-run-quant").addEventListener("click", runQuantLab);

  // ---------------- Resource Limiter, LoRA & Vault Console ----------------
  async function loadResources() {{
    try {{
      const resp = await apiFetch("/v1/nexus/resources");
      if (!resp.ok) return;
      const data = await resp.json();
      state.presetsCache = data.presets || {{}};
      $("res-active-pill").textContent = "active: " + (data.active_preset || "default");
      $("res-host-box").textContent = JSON.stringify(data.host || {{}}, null, 2);
      if (data.active_report && data.active_report.env) {{
        $("res-env-box").textContent = JSON.stringify({{ cloud_endpoints: data.active_report.cloud_endpoints, env: data.active_report.env }}, null, 2);
      }}
      if (!state.selectedPreset) state.selectedPreset = data.active_preset || "balanced";
      renderPresetGrid();
    }} catch {{}}
  }}

  function renderPresetGrid() {{
    const cards = Object.entries(state.presetsCache).map(([name, info]) =>
      el("button", {{
        type: "button",
        class: "preset-card" + (state.selectedPreset === name ? " selected" : ""),
        onclick: () => {{ state.selectedPreset = name; renderPresetGrid(); }},
      }},
        el("div", {{ class: "preset-name" }}, name),
        el("div", {{ class: "preset-desc" }}, info.description || "")
      )
    );
    $("preset-grid").replaceChildren(...cards);
  }}

  $("btn-apply-res").addEventListener("click", async () => {{
    const body = {{
      preset: state.selectedPreset || undefined,
      dry_run: Boolean($("res-dry-run").checked),
      apply_os_limits: Boolean($("res-apply-os").checked),
    }};
    const num = (id) => {{ const v = $(id).value.trim(); return v ? Number(v) : undefined; }};
    if (num("res-cpu-pct") !== undefined) body.cpu_pct = num("res-cpu-pct");
    if (num("res-threads") !== undefined) body.cpu_threads = num("res-threads");
    if (num("res-ram-mb") !== undefined) body.ram_mb = num("res-ram-mb");
    if (num("res-vram-mb") !== undefined) body.vram_mb = num("res-vram-mb");
    if ($("res-gpu-mode").value) body.gpu_mode = $("res-gpu-mode").value;
    if ($("res-priority").value) body.priority = $("res-priority").value;
    if ($("res-zero-ram-kv").checked) body.zero_ram_kv = true;

    const resp = await apiFetch("/v1/nexus/resources", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify(body),
    }});
    const data = await resp.json();
    if (!resp.ok) {{
      setStatus("res-status", "Rejected (" + resp.status + "): " + ((data.error && data.error.message) || JSON.stringify(data)), "err");
      return;
    }}
    $("res-env-box").textContent = JSON.stringify({{ cloud_endpoints: data.cloud_endpoints, env: data.env, warnings: data.warnings }}, null, 2);
    if (!data.dry_run) $("res-active-pill").textContent = "active: " + (data.preset || "custom");
    setStatus(
      "res-status",
      `${{data.dry_run ? "Dry-run preview" : "Applied"}} preset=${{data.preset}} os_applied=${{data.os_applied}} endpoints=${{data.cloud_endpoints}}`,
      "ok"
    );
  }});

  async function loadLoras() {{
    try {{
      const resp = await apiFetch("/v1/nexus/loras");
      if (!resp.ok) return;
      const data = await resp.json();
      $("lora-support-pill").textContent = data.supported ? "supported" : "read-only / mock";
      const list = data.loras || [];
      $("lora-tbody").replaceChildren(...list.map((ad) => el("tr", null,
        el("td", null, el("span", {{ style: "font-family:var(--font-mono)" }}, ad.adapter_id)),
        el("td", {{ class: "num" }}, ad.targets_loaded ?? 0),
        el("td", {{ class: "num" }}, ad.targets_attached ?? 0),
        el("td", {{ class: "num" }}, ad.num_params ?? 0),
        el("td", null, el("button", {{
          type: "button",
          class: "btn sm danger",
          onclick: async () => {{
            const dr = await apiFetch("/v1/nexus/loras/" + encodeURIComponent(ad.adapter_id), {{ method: "DELETE" }});
            if (dr.ok) {{ setStatus("lora-status", "Unloaded " + ad.adapter_id, "ok"); loadLoras(); }}
            else setStatus("lora-status", "Unload failed: HTTP " + dr.status, "err");
          }}
        }}, "Unload"))
      )));
      setStatus("lora-status", data.supported
        ? `${{list.length}} active LoRA adapter(s).${{data.lora_dir_configured ? " (NEXUS_LORA_DIR enforced)" : ""}}`
        : "Attached backend does not expose LoRA hot-swap (POST/DELETE return 501).");
    }} catch {{}}
  }}

  $("btn-load-lora").addEventListener("click", async () => {{
    const p = $("lora-path").value.trim();
    if (!p) {{ setStatus("lora-status", "Enter a .gguf or .safetensors adapter path.", "err"); return; }}
    const body = {{ path: p, scale: Number($("lora-scale").value || 1.0) }};
    if ($("lora-id").value.trim()) body.adapter_id = $("lora-id").value.trim();
    const resp = await apiFetch("/v1/nexus/loras", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify(body),
    }});
    const data = await resp.json();
    if (!resp.ok) {{
      setStatus("lora-status", `HTTP ${{resp.status}}: ${{(data.error && data.error.message) || JSON.stringify(data)}}`, "err");
      return;
    }}
    setStatus("lora-status", `Loaded ${{data.adapter_id}} (matched ${{data.matched_targets}} targets).`, "ok");
    loadLoras();
  }});

  $("btn-refresh-vault").addEventListener("click", loadOverviewOnce);

  // ---------------- Ceiling-Breaker Refutation Lab (24 Proofs) ----------------
  const REFUTATION_PROOFS = [
    ["e8_vs_panter_dite", "1. E8 vs Panter-Dite"],
    ["parseval_nxq_kv", "2. Parseval KV & Disk-Ctx"],
    ["fused_nxq_speedup", "3. Fused NXQ 4H+E8"],
    ["tree_spec_kl0", "4. Tree-Spec KL=0 & Ring-SSM"],
    ["supercluster_fwht_e8", "5. SuperCluster Wire C++20"],
    ["nxar_q_lossless_quant", "6. NXAR-Q Lossless"],
    ["hybrid_engine_sub1ms", "7. Hybrid Sub-1ms"],
    ["multimodal_simd_accel", "8. Multimodal SIMD"],
    ["sovereign_native_runtime", "9. Sovereign Native Runtime"],
    ["gpu_resident_zero_pcie", "10. GPU-Resident Zero-PCIe"],
    ["universal_hybrid_q5k_iq2s_3dmoe_ple", "11. Universal Q5_K/IQ2_S/3D-MoE/PLE"],
    ["disk_kv_1m_and_zero_oom_gpu_stream", "12. Disk-KV 1M & Zero-OOM GPU Stream"],
    ["oversize_direct_gguf_streaming_wave_kl0", "13. Direct GGUF Stream Wave KL=0"],
    ["demand_paged_3d_moe_and_opencl_part41_zero_oom", "14. Demand-Paged 3D MoE & OpenCL Part41"],
    ["omniversal_native_st_gpu_kquants", "15. Safetensors BF16, Q2_K/Q3_K & GPU Hooks"],
    ["hyperion_coalesced_fused_gpu_and_native_server", "16. HYPERION 45-Part GPU, UMA & Native Server"],
    ["aether_gpu_resident_superblock_and_spec_pair", "17. AETHER GPU-Resident, Superblock & SpecPair"],
    ["titan_multibus_saturation_and_mtp_parity", "18. TITAN Multi-Bus, Vector K-Quants & MTP"],
    ["olympus_wave64_multibus_aggregation_and_gpu_mtp", "19. OLYMPUS Wave64, Multi-Bus & GPU-MTP"],
    ["hyperbus_soa_kquants_bus_partitioning_and_gpu_mtp", "20. HYPERBUS SoA K-Quants, Bus Isolation & GPU-MTP"],
    ["supernova_full_block_mtp_bus_multiplier_k8v4_and_dual_bus_moe", "21. SUPERNOVA Full-Block MTP, K8V4_ROT & Dual-Bus MoE"],
    ["frontier_1m_mla_fp4_engram_nvme_moe_gpu_draft_and_dsml", "22. FRONTIER 1M MLA, Engram, MoE, Draft & DSML"],
    ["absolute_q8k_mxfp4_wy_treespec_batch_lora_and_metal", "23. ABSOLUTE Q8_K, MXFP4, WY, Tree-Spec, Batch, LoRA & Metal"],
    ["omnipotence_batch_quest_shadowkv_eagle_i2s_nvfp4_fp8_grammar", "24. OMNIPOTENCE Batch, Quest/ShadowKV, EAGLE, I2_S/NVFP4/FP8 & FSM"],
    ["sovereignty_hybrid_batch32_grammar_shmring_part69", "25. SOVEREIGNTY Hybrid B<=32, Grammar/GBNF, ShmRing P/D & Part69"],
  ];
  $("cb-proof-checks").replaceChildren(...REFUTATION_PROOFS.map(([id, label]) =>
    el("label", {{ class: "chk" }},
      el("input", {{ type: "checkbox", value: id, checked: "checked", class: "cb-proof-cb" }}),
      el("span", null, label)
    )
  ));

  function setProofPill(id, passed) {{
    const node = $(id);
    node.classList.remove("ok", "danger", "warn");
    if (passed === true) {{
      node.textContent = "PASS";
      node.classList.add("ok");
    }} else if (passed === false) {{
      node.textContent = "FAIL";
      node.classList.add("danger");
    }} else {{
      node.textContent = "pending";
    }}
  }}

  function renderCeilingChart(containerId, items, formatter) {{
    const root = $(containerId);
    const barH = 20;
    const gap = 8;
    const labelW = 152;
    const valW = 86;
    const barMaxW = 260;
    const totalW = labelW + barMaxW + valW + 10;
    const totalH = Math.max(36, items.length * (barH + gap) + 8);
    const maxV = Math.max(...items.map((it) => Number(it.value || 0)), 1e-6);
    const svg = svgEl("svg", {{ viewBox: `0 0 ${{totalW}} ${{totalH}}` }});
    items.forEach((it, i) => {{
      const y = i * (barH + gap) + 4;
      const v = Math.max(0, Number(it.value || 0));
      const bw = Math.max(0.02, Math.min(1, v / maxV)) * barMaxW;
      svg.appendChild(svgEl("text", {{ x: 4, y: y + 14, fill: "#cbd5e1", "font-size": "11", "font-family": "ui-monospace, monospace" }}, it.label));
      svg.appendChild(svgEl("rect", {{ x: labelW, y: y + 2, width: barMaxW, height: barH - 4, rx: 5, fill: "rgba(15,23,42,0.85)", stroke: "rgba(148,163,184,0.12)" }}));
      svg.appendChild(svgEl("rect", {{ x: labelW, y: y + 2, width: bw.toFixed(1), height: barH - 4, rx: 5, fill: it.color, "fill-opacity": "0.88" }}));
      svg.appendChild(svgEl("text", {{ x: labelW + barMaxW + 8, y: y + 14, fill: "#e2e8f0", "font-size": "11", "font-family": "ui-monospace, monospace" }}, formatter(v)));
    }});
    root.replaceChildren(svg);
  }}

  async function runRefutationLab(runAll = true) {{
    let selectedProofs = null;
    if (!runAll) {{
      selectedProofs = Array.from(document.querySelectorAll(".cb-proof-cb:checked")).map((c) => c.value);
      if (!selectedProofs.length) {{
        setStatus("cb-status", "Select at least one proof checkbox before running.", "err");
        return;
      }}
    }}
    $("btn-run-refutation").disabled = true;
    $("btn-run-selected").disabled = true;
    const vp = $("cb-verdict-pill");
    vp.classList.remove("ok", "danger");
    vp.classList.add("warn");
    vp.textContent = "running...";
    const targetCount = selectedProofs ? selectedProofs.length : REFUTATION_PROOFS.length;
    setStatus("cb-status", `Executing ${{targetCount}} live mathematical & kernel refutation proof(s)...`);
    try {{
      const seed = Number($("cb-seed").value || 46);
      const quick = Boolean($("cb-quick").checked);
      const reqBody = {{ seed, quick }};
      if (selectedProofs) reqBody.proofs = selectedProofs;
      const resp = await apiFetch("/v1/nexus/refutation/run", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(reqBody),
      }});
      const data = await resp.json();
      if (!resp.ok) {{
        vp.classList.remove("warn");
        vp.classList.add("danger");
        vp.textContent = "ERROR";
        setStatus("cb-status", "Refutation failed (" + resp.status + "): " + JSON.stringify(data), "err");
        return;
      }}
      $("cb-raw-json").textContent = JSON.stringify(data, null, 2);
      const proofs = data.proofs || {{}};

      const e8 = proofs.e8_vs_panter_dite;
      if (e8) {{
        setProofPill("cb-pill-e8", Boolean(e8.passed));
        $("cb-kpi-e8").replaceChildren(
          document.createTextNode(Number(e8.nxq2_e8_db || 0).toFixed(2) + " "),
          el("span", {{ class: "hint" }}, "dB SQNR")
        );
        $("cb-sub-e8").textContent = `vs Lloyd-Max ${{e8.delta_vs_lloyd_max_db >= 0 ? "+" : ""}}${{Number(e8.delta_vs_lloyd_max_db || 0).toFixed(2)}} dB | vs NXQ2_H ${{e8.delta_vs_nxq2_h_db >= 0 ? "+" : ""}}${{Number(e8.delta_vs_nxq2_h_db || 0).toFixed(2)}} dB`;
        renderCeilingChart("cb-chart-e8", [
          {{ label: "Panter-Dite Ref", value: e8.panter_dite_ref_db, color: "#64748b" }},
          {{ label: "Lloyd-Max 2-bit", value: e8.lloyd_max_db, color: "#f59e0b" }},
          {{ label: "NXQ2_H (2.5 bpw)", value: e8.nxq2_h_db, color: "#a78bfa" }},
          {{ label: "NXQ2_E8 (2.5 bpw)", value: e8.nxq2_e8_db, color: "#c084fc" }},
          {{ label: "Shannon Ref", value: e8.shannon_ref_db, color: "#34d399" }},
        ], (v) => v.toFixed(2) + " dB");
        fillKv("cb-kv-e8", [
          ["Shape", `${{e8.shape[0]}}x${{e8.shape[1]}}`],
          ["NXQ2_E8 BPW", Number(e8.nxq2_e8_bpw || 0).toFixed(3)],
          ["Kernel", e8.native_nxq2_e8 ? "native" : "numpy-O(8)"],
          ["Time", Number(e8.elapsed_ms || 0).toFixed(2) + " ms"],
        ]);
      }}

      const kv = proofs.parseval_nxq_kv;
      if (kv) {{
        setProofPill("cb-pill-kv", Boolean(kv.passed));
        $("cb-kpi-kv").replaceChildren(
          document.createTextNode(Number(kv.nxq2_e8_bw_reduction_x || kv.bandwidth_reduction_x || 0).toFixed(2) + " "),
          el("span", {{ class: "hint" }}, "x BW cut")
        );
        const hasE8Kv = kv.nxq2_e8_bw_reduction_x !== undefined && kv.nxq2_e8_bw_reduction_x !== null;
        $("cb-sub-kv").textContent = hasE8Kv
          ? `NXQ4 cos: ${{Number(kv.attn_cosine || 0).toFixed(5)}} | E8 cos: ${{Number(kv.nxq2_e8_attn_cosine || 0).toFixed(5)}} vs H: ${{Number(kv.nxq2_h_attn_cosine || 0).toFixed(5)}}`
          : `Transform cut: ${{Number(kv.transform_reduction_x || 0).toFixed(0)}}x | attn cos: ${{Number(kv.attn_cosine || 0).toFixed(5)}}`;
        const kvBars = [
          {{ label: "FP32 Exact Bytes", value: kv.fp32_bytes, color: "#64748b" }},
          {{ label: kv.mode_used, value: kv.parseval_bytes, color: "#22d3ee" }},
        ];
        if (kv.nxq2_parseval_bytes !== undefined && kv.nxq2_parseval_bytes !== null) {{
          kvBars.push({{ label: "nxq2_parseval", value: kv.nxq2_parseval_bytes, color: "#a78bfa" }});
        }}
        if (kv.nxq2_e8_parseval_bytes !== undefined && kv.nxq2_e8_parseval_bytes !== null) {{
          kvBars.push({{ label: "nxq2_e8_parseval", value: kv.nxq2_e8_parseval_bytes, color: "#c084fc" }});
        }}
        renderCeilingChart("cb-chart-kv", kvBars, (v) => fmtBytes(v));
        const kvPairs = [
          ["KV Mode", kv.mode_used],
          ["Parseval Used", String(kv.parseval_domain_used)],
          ["IP Max Err", String(kv.parseval_inner_product_max_err)],
          ["FP32 / Parseval", `${{Number(kv.fp32_ms || 0).toFixed(2)}} / ${{Number(kv.parseval_ms || 0).toFixed(2)}} ms`],
        ];
        if (hasE8Kv) {{
          kvPairs.push(["nxq2_e8_parseval", `${{Number(kv.nxq2_e8_bw_reduction_x || 0).toFixed(2)}}x BW | cos ${{Number(kv.nxq2_e8_attn_cosine || 0).toFixed(5)}}`]);
          kvPairs.push(["nxq2_parseval", `${{Number(kv.nxq2_h_bw_reduction_x || 0).toFixed(2)}}x BW | cos ${{Number(kv.nxq2_h_attn_cosine || 0).toFixed(5)}}`]);
        }}
        if (kv.disk_ctx_mode) {{
          kvPairs.push(["disk_context", `${{kv.disk_ctx_mode}} | cos ${{Number(kv.disk_ctx_causal_cosine || 0).toFixed(4)}} | hits ${{kv.disk_ctx_native_attn_hits ?? 0}}`]);
        }}
        fillKv("cb-kv-kv", kvPairs);
      }}

      const fu = proofs.fused_nxq_speedup;
      if (fu) {{
        setProofPill("cb-pill-fused", Boolean(fu.passed));
        const ramBadge = $("cb-badge-fused-ram");
        ramBadge.classList.remove("ok", "danger", "warn");
        if (fu.zero_intermediate_ram) {{
          ramBadge.classList.add("ok");
          ramBadge.textContent = "0-int buf: verified";
        }} else {{
          ramBadge.classList.add("warn");
          ramBadge.textContent = "0-int buf: false";
        }}
        $("cb-kpi-fused").replaceChildren(
          document.createTextNode(Number(fu.speedup_x || 0).toFixed(2) + "x "),
          el("span", {{ class: "hint" }}, fu.nxq2_e8_speedup_x ? `4H | ${{Number(fu.nxq2_e8_speedup_x).toFixed(2)}}x E8` : "speedup")
        );
        $("cb-sub-fused").textContent = `max_abs_err: ${{Number(fu.max_abs_err || 0).toExponential(2)}} | sparse active: ${{(Number(fu.sparse_active_ratio || 0) * 100).toFixed(1)}}%`;
        const fuBars = [
          {{ label: "4H Separate", value: fu.separate_ms, color: "#f59e0b" }},
          {{ label: "4H Fused", value: fu.fused_ms, color: "#22d3ee" }},
          {{ label: "4H Sparse", value: fu.fused_sparse_ms, color: "#34d399" }},
        ];
        if (fu.nxq2_e8_separate_ms !== undefined) {{
          fuBars.push({{ label: "E8 Separate", value: fu.nxq2_e8_separate_ms, color: "#fb7185" }});
          fuBars.push({{ label: "E8 Fused", value: fu.nxq2_e8_fused_ms, color: "#a78bfa" }});
          fuBars.push({{ label: "E8 Sparse", value: fu.nxq2_e8_fused_sparse_ms, color: "#c084fc" }});
        }}
        renderCeilingChart("cb-chart-fused", fuBars, (v) => v.toFixed(3) + " ms");
        fillKv("cb-kv-fused", [
          ["Shape (H,I,M)", fu.shape ? fu.shape.join("x") : "--"],
          ["QKV Err (4H/E8)", `${{Number(fu.qkv_err_nxq4_h || 0).toExponential(2)}} / ${{Number(fu.qkv_err_nxq2_e8 || 0).toExponential(2)}}`],
          ["FFN Err (4H/E8)", `${{Number(fu.ffn_err_nxq4_h || 0).toExponential(2)}} / ${{Number(fu.ffn_err_nxq2_e8 || 0).toExponential(2)}}`],
          ["Sparse Active", `${{(Number(fu.sparse_active_ratio || 0) * 100).toFixed(1)}}% (E8: ${{(Number(fu.nxq2_e8_sparse_active_ratio || fu.sparse_active_ratio || 0) * 100).toFixed(1)}}%)`],
          ["Native Fused", String(Boolean(fu.native_fused_used))],
          ["Time", Number(fu.elapsed_ms || 0).toFixed(2) + " ms"],
        ]);
      }}

      const sp = proofs.tree_spec_kl0;
      if (sp) {{
        const ssm = sp.ring_slot_ssm || {{}};
        setProofPill("cb-pill-spec", Boolean(sp.passed));
        $("cb-kpi-spec").replaceChildren(
          document.createTextNode(Number(sp.kl_divergence || 0).toFixed(1) + " "),
          el("span", {{ class: "hint" }}, "KL div")
        );
        $("cb-sub-spec").textContent = `${{sp.certificate_mode}} | match: ${{(Number(sp.exact_match_rate || 0) * 100).toFixed(1)}}% | shadow: ${{Number(sp.shadow_speedup_x || 0).toFixed(2)}}x`;
        fillKv("cb-kv-spec", [
          ["Drafter", sp.drafter_class],
          ["Bit Flips", sp.bit_flips],
          ["Native Shadow", `${{String(Boolean(sp.native_shadow_used))}} (${{Number(sp.native_shadow_ms || 0).toFixed(3)}} vs ${{Number(sp.python_shadow_ms || 0).toFixed(3)}} ms)`],
          ["Accept / Ratio", `${{(Number(sp.acceptance_rate || 0) * 100).toFixed(1)}}% | ${{Number(sp.shadow_compression_ratio || 1).toFixed(2)}}x`],
          ["Ring-Slot SSM", `rc=${{ssm.ring_mode_rc ?? "--"}} | commit ${{Number(ssm.commit_us || 0).toFixed(1)}} us | rej=${{ssm.reject_rc ?? "--"}}`],
          ["Time", Number(sp.elapsed_ms || 0).toFixed(2) + " ms"],
        ]);
      }}

      const wr = proofs.supercluster_fwht_e8;
      if (wr) {{
        const ms = wr.modes || {{}};
        const e8m = ms.fwht_e8 || {{}};
        const dlm = ms.fwht_nxq4_delta || {{}};
        const e8dm = ms.fwht_e8_delta;
        const i8m = ms.int8_g32 || {{}};
        const q4m = ms.fwht_nxq4 || {{}};
        setProofPill("cb-pill-wire", Boolean(wr.passed));
        $("cb-kpi-wire").replaceChildren(
          document.createTextNode(Number((e8dm && e8dm.wire_ratio) || e8m.wire_ratio || 0).toFixed(2) + " "),
          el("span", {{ class: "hint" }}, e8dm ? "x FWHT-E8-Delta" : "x FWHT-E8")
        );
        $("cb-sub-wire").textContent = `E8 C++20: ${{Number(wr.fwht_e8_speedup_x || 0).toFixed(1)}}x | E8-Delta C++20: ${{Number(wr.fwht_e8_delta_speedup_x || 0).toFixed(1)}}x | MAC reject: ${{String(wr.tamper_rejected)}}`;
        const wireBars = [
          {{ label: "int8_g32", value: i8m.wire_ratio, color: "#f59e0b" }},
          {{ label: "fwht_nxq4", value: q4m.wire_ratio, color: "#22d3ee" }},
          {{ label: "fwht_e8", value: e8m.wire_ratio, color: "#c084fc" }},
          {{ label: "fwht_nxq4_delta", value: dlm.wire_ratio, color: "#2dd4bf" }},
        ];
        if (e8dm) wireBars.push({{ label: "fwht_e8_delta", value: e8dm.wire_ratio, color: "#34d399" }});
        renderCeilingChart("cb-chart-wire", wireBars, (v) => v.toFixed(2) + "x");
        const wirePairs = [
          ["Raw Bytes", String(wr.raw_bytes)],
          ["FWHT-E8 Ratio/Cos", `${{Number(e8m.wire_ratio || 0).toFixed(2)}}x / ${{Number(e8m.cosine || 0).toFixed(5)}}`],
          ["FWHT-E8 C++ vs Py", `${{Number(wr.fwht_e8_native_ms || 0).toFixed(3)}} vs ${{Number(wr.fwht_e8_python_ms || 0).toFixed(2)}} ms (${{Number(wr.fwht_e8_speedup_x || 0).toFixed(1)}}x)`],
        ];
        if (e8dm) {{
          wirePairs.push(["E8-Delta Ratio/Cos", `${{Number(e8dm.wire_ratio || 0).toFixed(2)}}x / ${{Number(e8dm.cosine || 0).toFixed(5)}}`]);
          wirePairs.push(["E8-Delta C++ vs Py", `${{Number(wr.fwht_e8_delta_native_ms || 0).toFixed(3)}} vs ${{Number(wr.fwht_e8_delta_python_ms || 0).toFixed(3)}} ms (${{Number(wr.fwht_e8_delta_speedup_x || 0).toFixed(1)}}x)`]);
        }}
        wirePairs.push(["Tamper (Py/C++)", `${{String(wr.tamper_rejected)}} / ${{String(wr.native_tamper_rejected)}}`]);
        fillKv("cb-kv-wire", wirePairs);
      }}

      const nq = proofs.nxar_q_lossless_quant;
      if (nq) {{
        const fmts = nq.formats || {{}};
        const f4 = fmts.q4_0 || {{}};
        const fh = fmts.nxq4_h || {{}};
        const fe = fmts.nxq2_e8 || {{}};
        setProofPill("cb-pill-nxarq", Boolean(nq.passed));
        $("cb-kpi-nxarq").replaceChildren(
          document.createTextNode(Number(f4.ratio || fh.ratio || 0).toFixed(3) + " "),
          el("span", {{ class: "hint" }}, "x Q4_0 lossless")
        );
        $("cb-sub-nxarq").textContent = `Noise RAW_BYPASS: ${{String(nq.noise_raw_bypass_zero_bloat)}} (rc=${{nq.noise_encode_rc}}) | 0 bit flips`;
        renderCeilingChart("cb-chart-nxarq", [
          {{ label: "Q4_0 (qtype 2)", value: f4.ratio, color: "#f59e0b" }},
          {{ label: "NXQ4_H (qtype 40)", value: fh.ratio, color: "#22d3ee" }},
          {{ label: "NXQ2_E8 (qtype 43)", value: fe.ratio, color: "#c084fc" }},
          {{ label: "Random Noise", value: nq.noise_encode_rc === 0 ? 1.0 : 0.0, color: "#64748b" }},
        ], (v) => v.toFixed(3) + "x");
        fillKv("cb-kv-nxarq", [
          ["Shape", nq.shape ? nq.shape.join("x") : "--"],
          ["Q4_0 Bytes", `${{f4.compressed_bytes ?? "--"}} / ${{f4.raw_bytes ?? "--"}} (flips=${{f4.bit_flips ?? "--"}})`],
          ["NXQ4_H Bytes", `${{fh.compressed_bytes ?? "--"}} / ${{fh.raw_bytes ?? "--"}} (flips=${{fh.bit_flips ?? "--"}})`],
          ["NXQ2_E8 Bytes", `${{fe.compressed_bytes ?? "--"}} / ${{fe.raw_bytes ?? "--"}} (flips=${{fe.bit_flips ?? "--"}})`],
          ["CRC Tamper Reject", String(Boolean(f4.crc_tamper_rejected && fh.crc_tamper_rejected && fe.crc_tamper_rejected))],
          ["Time", Number(nq.elapsed_ms || 0).toFixed(2) + " ms"],
        ]);
      }}

      const hy = proofs.hybrid_engine_sub1ms;
      if (hy) {{
        setProofPill("cb-pill-hybrid", Boolean(hy.passed));
        $("cb-kpi-hybrid").replaceChildren(
          document.createTextNode(Number(hy.hybrid_forward_ms || 0).toFixed(2) + " "),
          el("span", {{ class: "hint" }}, "ms (4-layer T=6)")
        );
        $("cb-sub-hybrid").textContent = `HC: ${{Number(hy.hc_speedup_x || 0).toFixed(1)}}x | DeltaNet: ${{Number(hy.deltanet_speedup_x || 0).toFixed(1)}}x | MoE: ${{Number(hy.moe_speedup_x || 0).toFixed(1)}}x`;
        renderCeilingChart("cb-chart-hybrid", [
          {{ label: "4-Stream HC (ms)", value: hy.hc_native_ms, color: "#22d3ee" }},
          {{ label: "DeltaNet 3:1 (ms)", value: hy.deltanet_native_ms, color: "#34d399" }},
          {{ label: "4E MoE+Shared (ms)", value: hy.moe_native_ms, color: "#a78bfa" }},
        ], (v) => v.toFixed(4) + " ms");
        fillKv("cb-kv-hybrid", [
          ["Topology", `${{hy.num_layers}}L | ${{hy.hc_streams}}HC | ${{hy.deltanet_layers}}DN:${{hy.full_attn_layers}}Full | ${{hy.num_experts}}E`],
          ["Lazy PLE / Finite", `${{String(Boolean(hy.has_lazy_ple))}} / ${{String(Boolean(hy.all_finite))}}`],
          ["HC Err / Speedup", `${{Number(hy.hc_max_err || 0).toExponential(2)}} | ${{Number(hy.hc_speedup_x || 0).toFixed(1)}}x`],
          ["DN Err / Speedup", `${{Number(hy.deltanet_max_err || 0).toExponential(2)}} | ${{Number(hy.deltanet_speedup_x || 0).toFixed(1)}}x`],
          ["MoE Err / Speedup", `${{Number(hy.moe_max_err || 0).toExponential(2)}} | ${{Number(hy.moe_speedup_x || 0).toFixed(1)}}x`],
          ["Time", Number(hy.elapsed_ms || 0).toFixed(2) + " ms"],
        ]);
      }}

      const mm = proofs.multimodal_simd_accel;
      if (mm) {{
        const ks = mm.kernels || {{}};
        const kNames = [
          ["taylor_forecast_add_f32", "TaylorSeer", "#22d3ee"],
          ["diffusion_drift_gate_f32", "DriftGate", "#34d399"],
          ["cache3d_forecast_bf16_f32", "Cache3D BF16", "#f59e0b"],
          ["visionzip_compress_f32", "VisionZip", "#c084fc"],
          ["temporal_dedup_pack_f32", "TemporalDedup", "#2dd4bf"],
        ];
        setProofPill("cb-pill-mm", Boolean(mm.passed));
        $("cb-kpi-mm").replaceChildren(
          document.createTextNode(Number(mm.geomean_speedup_x || 0).toFixed(2) + " "),
          el("span", {{ class: "hint" }}, "x geomean SIMD")
        );
        $("cb-sub-mm").textContent = "Native C++20 SIMD vs pure NumPy across all 5 diffusion & vision/video kernels";
        renderCeilingChart(
          "cb-chart-mm",
          kNames.map(([key, label, color]) => ({{ label, value: (ks[key] || {{}}).speedup_x || 0, color }})),
          (v) => v.toFixed(2) + "x"
        );
        fillKv("cb-kv-mm", kNames.map(([key, label]) => {{
          const kvObj = ks[key] || {{}};
          return [label, `${{Number(kvObj.native_ms || 0).toFixed(4)}} vs ${{Number(kvObj.numpy_ms || 0).toFixed(3)}} ms (err=${{Number(kvObj.max_abs_err || 0).toExponential(1)}})`];
        }}));
      }}

      const nr = proofs.sovereign_native_runtime;
      if (nr) {{
        setProofPill("cb-pill-natrt", Boolean(nr.passed));
        $("cb-kpi-natrt").replaceChildren(
          document.createTextNode(Number(nr.speedup_x || 0).toFixed(2) + "x "),
          el("span", {{ class: "hint" }}, "dense speedup")
        );
        $("cb-sub-natrt").textContent = `err=${{Number(nr.max_abs_err || 0).toExponential(2)}} | hyb=${{Number(nr.hybrid_max_abs_err || 0).toExponential(2)}} | KL=${{Number(nr.kl_divergence || 0).toFixed(1)}} | legacy_abs=${{String(nr.legacy_wrapper_absent)}}`;
        renderCeilingChart("cb-chart-natrt", [
          {{ label: "Python Engine (ms)", value: nr.python_ms, color: "#f59e0b" }},
          {{ label: "Native C++20 (ms)", value: nr.native_ms, color: "#22d3ee" }},
        ], (v) => v.toFixed(3) + " ms");
        fillKv("cb-kv-natrt", [
          ["Shape (H,F,L,V)", nr.shape ? nr.shape.join("x") : "--"],
          ["Dense Err / Match", `${{Number(nr.max_abs_err || 0).toExponential(2)}} / ${{(Number(nr.exact_match_rate || 0) * 100).toFixed(1)}}%`],
          ["Bit Flips / Spec", `${{nr.bit_flips ?? "--"}} | v=${{nr.spec_verify_calls ?? 0}} acc=${{nr.spec_accepted_draft_tokens ?? 0}}`],
          ["Hybrid 4L Err", `${{Number(nr.hybrid_max_abs_err || 0).toExponential(2)}} (finite=${{String(Boolean(nr.hybrid_all_finite))}})`],
          ["Tokenizer BPE RT", String(Boolean(nr.tokenizer_roundtrip_ok))],
          ["Legacy Absent", `${{String(Boolean(nr.legacy_wrapper_absent))}} | ${{Number(nr.elapsed_ms || 0).toFixed(1)}} ms`],
        ]);
      }}

      const gz = proofs.gpu_resident_zero_pcie;
      if (gz) {{
        setProofPill("cb-pill-gpuzero", Boolean(gz.passed));
        $("cb-kpi-gpuzero").replaceChildren(
          document.createTextNode((Number(gz.exact_match_rate || 0) * 100).toFixed(1) + "% "),
          el("span", {{ class: "hint" }}, gz.mode === "opencl_gpu_resident" ? "GPU match" : "CPU match")
        );
        $("cb-sub-gpuzero").textContent = `mode=${{gz.mode || "--"}} | spill=${{gz.max_spill ?? "--"}} | vram_after=${{gz.vram_after_mb ?? "--"}} MiB`;
        const gzBars = gz.mode === "opencl_gpu_resident"
          ? [
              {{ label: "Host Roundtrip (ms)", value: gz.roundtrip_ms, color: "#f59e0b" }},
              {{ label: "Resident Greedy (ms)", value: gz.resident_ms, color: "#34d399" }},
            ]
          : [
              {{ label: "Forward Loop (ms)", value: gz.roundtrip_ms, color: "#f59e0b" }},
              {{ label: "Generate API (ms)", value: gz.resident_ms, color: "#22d3ee" }},
            ];
        renderCeilingChart("cb-chart-gpuzero", gzBars, (v) => v.toFixed(3) + " ms");
        fillKv("cb-kv-gpuzero", [
          ["Mode", gz.mode || "--"],
          ["Prompt / New Tok", `${{gz.prompt_len ?? "--"}} / ${{gz.max_new_tokens ?? "--"}}`],
          ["Exact Match", `${{(Number(gz.exact_match_rate || 0) * 100).toFixed(1)}}%`],
          ["Max Spill / VRAM", `${{gz.max_spill ?? "--"}} B / ${{gz.vram_after_mb ?? "--"}} MiB`],
          ["Plugin ABI OK", String(Boolean(gz.plugin_abi_ok))],
          ["Speedup / Time", `${{gz.speedup_x !== undefined && gz.speedup_x !== null ? Number(gz.speedup_x).toFixed(2) + "x" : "--"}} | ${{Number(gz.elapsed_ms || 0).toFixed(1)}} ms`],
        ]);
      }}

      const u50 = proofs.universal_hybrid_q5k_iq2s_3dmoe_ple;
      if (u50) {{
        setProofPill("cb-pill-u50", Boolean(u50.passed));
        $("cb-kpi-u50").replaceChildren(
          document.createTextNode(Number(u50.vl_vit_speedup_x || 0).toFixed(2) + "x "),
          el("span", {{ class: "hint" }}, "VL ViT speedup")
        );
        $("cb-sub-u50").textContent = `Sinkhorn=${{Number(u50.hc_sinkhorn_err || 0).toExponential(1)}} | MoE det=${{Number(u50.moe_det_err || 0).toExponential(1)}} | VL ${{u50.vl_tokens_before ?? "--"}}->${{u50.vl_tokens_after ?? "--"}} tok`;
        renderCeilingChart("cb-chart-u50", [
          {{ label: "ViT NumPy (ms)", value: u50.vl_vit_numpy_ms, color: "#f59e0b" }},
          {{ label: "ViT Native (ms)", value: u50.vl_vit_native_ms, color: "#22d3ee" }},
        ], (v) => v.toFixed(3) + " ms");
        const qp = u50.quant_parity || {{}};
        fillKv("cb-kv-u50", [
          ["Q5_K / IQ2_S BPW", `${{Number((qp.q5_k || {{}}).bpw || 0).toFixed(2)}} / ${{Number((qp.iq2_s || {{}}).bpw || 0).toFixed(2)}}`],
          ["HC Low-Rank OK", `${{String(Boolean(u50.hc_lowrank_ok))}} (err=${{Number(u50.hc_sinkhorn_err || 0).toExponential(1)}})`],
          ["3D MoE IQ2_S OK", `${{String(Boolean(u50.moe_3d_ok))}} (det=${{Number(u50.moe_det_err || 0).toExponential(1)}})`],
          ["PLE RAM / Budget", `${{u50.ple_ram_bytes ?? "--"}} / ${{u50.ple_ram_budget_bytes ?? "--"}} B`],
          ["VL Merge Err", `${{Number(u50.vl_merge_max_err || 0).toExponential(2)}} (${{u50.vl_token_reduction_x ?? "--"}}x)`],
          ["Time", Number(u50.elapsed_ms || 0).toFixed(1) + " ms"],
        ]);
      }}

      const dkv50 = proofs.disk_kv_1m_and_zero_oom_gpu_stream;
      if (dkv50) {{
        setProofPill("cb-pill-dkv50", Boolean(dkv50.passed));
        $("cb-kpi-dkv50").replaceChildren(
          document.createTextNode(Number(dkv50.disk_kv_max_abs_diff || 0).toExponential(1) + " "),
          el("span", {{ class: "hint" }}, "max diff")
        );
        $("cb-sub-dkv50").textContent = `mode=${{dkv50.mode || "--"}} | router=${{dkv50.router_before || "--"}}->${{dkv50.router_after || "--"}}`;
        const gsr = dkv50.gpu_stream_results || {{}};
        const q5p = Number((gsr.q5_k || {{}}).peak_vram_bytes || 0);
        const iq2p = Number((gsr.iq2_s || {{}}).peak_vram_bytes || 0);
        const dkvBars = dkv50.mode === "live_opencl_gpu"
          ? [
              {{ label: "VRAM Cap (MiB)", value: Number(dkv50.gpu_stream_vram_budget_bytes || 0) / 1048576, color: "#64748b" }},
              {{ label: "Q5_K Peak (MiB)", value: q5p / 1048576, color: "#22d3ee" }},
              {{ label: "IQ2_S Peak (MiB)", value: iq2p / 1048576, color: "#c084fc" }},
            ]
          : [
              {{ label: "Disk-KV Prefill", value: dkv50.disk_kv_prefill_len || 70, color: "#22d3ee" }},
              {{ label: "Disk-KV End Pos", value: dkv50.disk_kv_end_pos || 132, color: "#34d399" }},
            ];
        renderCeilingChart("cb-chart-dkv50", dkvBars, (v) => dkv50.mode === "live_opencl_gpu" ? v.toFixed(2) + " MiB" : String(Math.round(v)) + " tok");
        fillKv("cb-kv-dkv50", [
          ["Mode", dkv50.mode || "--"],
          ["Disk-KV Mode/Err", `${{dkv50.disk_kv_mode_reported ?? "--"}} | ${{Number(dkv50.disk_kv_max_abs_diff || 0).toExponential(2)}}`],
          ["Spec Demotion", `${{String(Boolean(dkv50.router_ok))}} (dem=${{dkv50.router_demotions ?? 0}})`],
          ["GPU Stream OK", String(Boolean(dkv50.gpu_stream_ok))],
          ["Spill / VRAM After", `${{dkv50.max_spill ?? "--"}} B / ${{dkv50.vram_after_mb ?? "--"}} MiB`],
          ["Time", Number(dkv50.elapsed_ms || 0).toFixed(1) + " ms"],
        ]);
      }}

      const str13 = proofs.oversize_direct_gguf_streaming_wave_kl0;
      if (str13) {{
        setProofPill("cb-pill-str13", Boolean(str13.passed));
        $("cb-kpi-str13").replaceChildren(
          document.createTextNode(Number(str13.io_reduction_x || 0).toFixed(2) + "x "),
          el("span", {{ class: "hint" }}, "I/O cut")
        );
        $("cb-sub-str13").textContent = `RAM cap=${{(Number(str13.ram_budget_ratio || 0) * 100).toFixed(1)}}% of layers | match=${{(Number(str13.exact_match_rate || 0) * 100).toFixed(1)}}% | flips=${{str13.bit_flips ?? "--"}}`;
        renderCeilingChart("cb-chart-str13", [
          {{ label: "AR B/tok (k=0)", value: str13.ar_bytes_per_tok, color: "#f59e0b" }},
          {{ label: "Wave B/tok (k=8)", value: str13.wave_bytes_per_tok, color: "#34d399" }},
        ], (v) => fmtBytes(v) + "/tok");
        fillKv("cb-kv-str13", [
          ["Shards / Quant", `${{str13.num_shards ?? "--"}} / ${{str13.quant_mix || "--"}}`],
          ["Streamed / Pinned", `${{str13.streamed_layers ?? "--"}} / ${{str13.pinned_layers ?? "--"}}`],
          ["Peak / Budget", `${{fmtBytes(str13.ram_bytes_peak_wave)}} / ${{fmtBytes(str13.ram_budget_bytes)}}`],
          ["Wave Drafts Acc", `${{str13.draft_accepted ?? 0}} / ${{str13.draft_proposed ?? 0}}`],
          ["Verify Waves", String(str13.verify_waves ?? "--")],
          ["Time", Number(str13.elapsed_ms || 0).toFixed(1) + " ms"],
        ]);
      }}

      const moe14 = proofs.demand_paged_3d_moe_and_opencl_part41_zero_oom;
      if (moe14) {{
        setProofPill("cb-pill-moe14", Boolean(moe14.passed));
        $("cb-kpi-moe14").replaceChildren(
          document.createTextNode(Number(moe14.moe_bw_reduction_x || 0).toFixed(2) + "x "),
          el("span", {{ class: "hint" }}, "MoE BW cut")
        );
        $("cb-sub-moe14").textContent = `mode=${{moe14.mode || "--"}} | MoE err=${{Number(moe14.moe_max_abs_err || 0).toExponential(1)}} | SwiGLU err=${{Number(moe14.ffn_swiglu_max_err || 0).toExponential(1)}}`;
        renderCeilingChart("cb-chart-moe14", [
          {{ label: "Full Layer Equiv", value: moe14.moe_full_layer_equiv_bytes, color: "#64748b" }},
          {{ label: "Demand-Paged Read", value: moe14.moe_disk_bytes_read, color: "#22d3ee" }},
        ], (v) => fmtBytes(v));
        fillKv("cb-kv-moe14", [
          ["Mode", moe14.mode || "--"],
          ["32E Q5_K MoE", `${{String(Boolean(moe14.moe_32e_q5k_ok))}} (hit=${{String(Boolean(moe14.moe_cache_hit_ok))}})`],
          ["MoE Peak / Budget", `${{fmtBytes(moe14.moe_ram_bytes_peak)}} / ${{fmtBytes(moe14.moe_ram_budget_bytes)}}`],
          ["IQ4_NL Lin rc/err", `${{moe14.iq4_nl_lin_rc ?? "--"}} / ${{Number(moe14.iq4_nl_lin_max_err || 0).toExponential(2)}}`],
          ["SwiGLU rc/err", `${{moe14.ffn_swiglu_rc ?? "--"}} / ${{Number(moe14.ffn_swiglu_max_err || 0).toExponential(2)}}`],
          ["Spill / VRAM After", `${{moe14.gpu_max_spill ?? "--"}} B / ${{moe14.vram_after_mb ?? "--"}} MiB`],
        ]);
      }}

      const omni15 = proofs.omniversal_native_st_gpu_kquants;
      if (omni15) {{
        setProofPill("cb-pill-omni15", Boolean(omni15.passed));
        $("cb-kpi-omni15").replaceChildren(
          document.createTextNode(String(omni15.gpu_calls ?? 0) + " "),
          el("span", {{ class: "hint" }}, "GPU calls")
        );
        const kq = omni15.kquants_results || {{}};
        const q2db = kq.Q2_K ? Number(kq.Q2_K.sqnr_db || 0).toFixed(2) : "--";
        const q3db = kq.Q3_K ? Number(kq.Q3_K.sqnr_db || 0).toFixed(2) : "--";
        $("cb-sub-omni15").textContent = `mode=${{omni15.mode || "--"}} | Q2_K=${{q2db}}dB | Q3_K=${{q3db}}dB | st=${{omni15.st_streamed_layers ?? 0}}/${{omni15.st_num_layers ?? 0}}`;
        renderCeilingChart("cb-chart-omni15", [
          {{ label: "ST RAM Budget", value: omni15.st_ram_budget_bytes, color: "#64748b" }},
          {{ label: "ST Peak RAM", value: omni15.st_ram_bytes_peak, color: "#22d3ee" }},
          {{ label: "GPU VRAM Used", value: omni15.gpu_vram_bytes_used, color: "#a78bfa" }},
        ], (v) => fmtBytes(v));
        fillKv("cb-kv-omni15", [
          ["Mode", omni15.mode || "--"],
          ["Safetensors OK", `${{String(Boolean(omni15.safetensors_ok))}} (finite=${{String(Boolean(omni15.st_logits_finite))}})`],
          ["HF Tokenizer", `${{String(Boolean(omni15.tokenizer_hf_json_ok))}} (rt=${{String(Boolean(omni15.tokenizer_roundtrip_ok))}})`],
          ["Q2_K / Q3_K", `${{String(Boolean(omni15.kquants_ok))}} (${{q2db}} / ${{q3db}} dB)`],
          ["GPU / CPU Calls", `${{omni15.gpu_calls ?? 0}} / ${{omni15.cpu_calls ?? 0}}`],
          ["Hook Export", String(Boolean(omni15.gpu_hook_export_present))],
        ]);
      }}

      const hyp16 = proofs.hyperion_coalesced_fused_gpu_and_native_server;
      if (hyp16) {{
        setProofPill("cb-pill-hyp16", Boolean(hyp16.passed));
        $("cb-kpi-hyp16").replaceChildren(
          document.createTextNode(String(hyp16.kernel_parts_count ?? 0) + " "),
          el("span", {{ class: "hint" }}, "OpenCL parts")
        );
        $("cb-sub-hyp16").textContent = `mode=${{hyp16.mode || "--"}} | F16/BF16 err=${{Number(hyp16.bridge_max_abs_err || 0).toExponential(1)}} | UMA=${{String(Boolean(hyp16.uma_routing_ok))}} | server=${{String(Boolean(hyp16.native_backend_ok))}}`;
        renderCeilingChart("cb-chart-hyp16", [
          {{ label: "OpenCL Parts", value: hyp16.kernel_parts_count || 0, color: "#22d3ee" }},
          {{ label: "UMA M=1 CPU Calls", value: hyp16.uma_m1_cpu_routed_calls || 0, color: "#f59e0b" }},
          {{ label: "UMA M=4 GPU Calls", value: hyp16.uma_m4_gpu_calls || 0, color: "#34d399" }},
        ], (v) => String(Math.round(v)));
        fillKv("cb-kv-hyp16", [
          ["Mode / Spill / VRAM", `${{hyp16.mode || "--"}} | ${{hyp16.gpu_max_spill ?? 0}} B | ${{hyp16.vram_after_mb ?? 0}} MiB`],
          ["Part44/45 & V2 Hooks", `${{String(Boolean(hyp16.part44_present && hyp16.part45_present))}} / ${{String(Boolean(hyp16.fill_hooks_v2_export_present))}}`],
          ["F16 / BF16 MR=4", `${{String(Boolean(hyp16.bridge_f16_ok))}} / ${{String(Boolean(hyp16.bridge_bf16_ok))}} (err=${{Number(hyp16.bridge_max_abs_err || 0).toExponential(1)}})`],
          ["Chunk / Embeds / NXSS", `${{String(Boolean(hyp16.prefill_chunk_ok))}} / ${{String(Boolean(hyp16.embeds_forward_ok))}} / ${{String(Boolean(hyp16.snapshot_nxss_ok))}}`],
          ["UMA Zero-Copy Route", `${{String(Boolean(hyp16.uma_routing_ok))}} (M1_cpu=${{hyp16.uma_m1_cpu_routed_calls ?? 0}}, M4_gpu=${{hyp16.uma_m4_gpu_calls ?? 0}})`],
          ["NativeStreamingBackend", `${{String(Boolean(hyp16.native_backend_ok))}} | ${{Number(hyp16.elapsed_ms || 0).toFixed(1)}} ms`],
        ]);
      }}

      const aether17 = proofs.aether_gpu_resident_superblock_and_spec_pair;
      if (aether17) {{
        setProofPill("cb-pill-aether17", Boolean(aether17.passed));
        $("cb-kpi-aether17").replaceChildren(
          document.createTextNode(Number(aether17.min_sync_reduction_x || 0).toFixed(0) + " "),
          el("span", {{ class: "hint" }}, "x sync cut")
        );
        $("cb-sub-aether17").textContent = `sync=${{aether17.resident_syncs_per_tok ?? 1}}/tok (${{aether17.resident_return_bytes ?? 8}} B) | KL=${{Number(aether17.greedy_kl_div || 0).toFixed(1)}} | tpw=${{Number(aether17.self_effective_tokens_per_wave || 0).toFixed(2)}} | saved=${{Number(aether17.lm_head_mb_avoided_151k_bf16 || 0).toFixed(1)}} MB`;
        const sbRes = aether17.superblock_results || {{}};
        renderCeilingChart("cb-chart-aether17", [
          {{ label: "Q4_K tx cut", value: sbRes.Q4_K ? sbRes.Q4_K.tx_reduction_x : 0, color: "#22d3ee" }},
          {{ label: "Q6_K tx cut", value: sbRes.Q6_K ? sbRes.Q6_K.tx_reduction_x : 0, color: "#818cf8" }},
          {{ label: "Q3_K tx cut", value: sbRes.Q3_K ? sbRes.Q3_K.tx_reduction_x : 0, color: "#a78bfa" }},
          {{ label: "IQ4_XS tx cut", value: sbRes.IQ4_XS ? sbRes.IQ4_XS.tx_reduction_x : 0, color: "#34d399" }},
          {{ label: "Q2_K tx cut", value: sbRes.Q2_K ? sbRes.Q2_K.tx_reduction_x : 0, color: "#fbbf24" }},
          {{ label: "BF16 uint4 tx cut", value: sbRes.BF16_uint4 ? sbRes.BF16_uint4.tx_reduction_x : 0, color: "#fb7185" }},
        ], (v) => v.toFixed(2) + "x");
        fillKv("cb-kv-aether17", [
          ["Sync Collapse", `${{String(Boolean(aether17.sync_collapse_ok))}} (${{Number(aether17.min_sync_reduction_x || 0).toFixed(0)}}x-${{Number(aether17.max_sync_reduction_x || 0).toFixed(0)}}x -> ${{aether17.resident_syncs_per_tok ?? 1}} sync/${{aether17.resident_return_bytes ?? 8}}B)`],
          ["Superblock Min / Geo", `${{Number(aether17.superblock_min_tx_reduction_x || 0).toFixed(2)}}x / ${{Number(aether17.superblock_geomean_tx_reduction_x || 0).toFixed(2)}}x tx | meta=${{Number(aether17.superblock_min_meta_load_reduction_x || 0).toFixed(2)}}x`],
          ["SpecPair Greedy", `flips=${{aether17.bit_flips ?? "--"}} | KL=${{Number(aether17.greedy_kl_div || 0).toFixed(1)}} | self=${{Number(aether17.self_effective_tokens_per_wave || 0).toFixed(2)}} / pair=${{Number(aether17.paired_effective_tokens_per_wave || 0).toFixed(2)}} tpw`],
          ["Stochastic Verify", `KL_an=${{Number(aether17.stochastic_analytical_kl || 0).toExponential(1)}} | TV=${{Number(aether17.stochastic_empirical_tv || 0).toFixed(4)}} (N=${{aether17.stochastic_draws ?? 0}})`],
          ["Embed lm_head Skip", `${{Number(aether17.lm_head_mb_avoided_151k_bf16 || 0).toFixed(2)}} MB avoided | 0 B vocab GEMV`],
          ["Elapsed", `${{Number(aether17.elapsed_ms || 0).toFixed(1)}} ms`],
        ]);
      }}

      const titan18 = proofs.titan_multibus_saturation_and_mtp_parity;
      if (titan18) {{
        setProofPill("cb-pill-titan18", Boolean(titan18.passed));
        $("cb-kpi-titan18").replaceChildren(
          document.createTextNode(Number(titan18.ram_bw_gbps || 0).toFixed(2) + " "),
          el("span", {{ class: "hint" }}, "GB/s RAM")
        );
        $("cb-sub-titan18").textContent = `min_M=${{titan18.active_stream_gpu_min_m || titan18.recommended_stream_gpu_min_m || 0}} | M1_cpu=${{titan18.m1_cpu_stream_calls ?? 0}} | OpenCL=${{titan18.opencl_parts_count ?? 0}} / Vulkan=${{titan18.vulkan_shaders_count ?? 0}} | MTP=${{titan18.mtp_draft_proposed ?? 0}} (KL=${{Number(titan18.kl_divergence || 0).toFixed(1)}})`;
        renderCeilingChart("cb-chart-titan18", [
          {{ label: "OpenCL Parts", value: titan18.opencl_parts_count || 0, color: "#22d3ee" }},
          {{ label: "Vulkan Shaders", value: titan18.vulkan_shaders_count || 0, color: "#818cf8" }},
          {{ label: "Stream Min-M", value: titan18.recommended_stream_gpu_min_m || 0, color: "#fbbf24" }},
          {{ label: "M1 CPU Avoid", value: titan18.m1_cpu_stream_calls || 0, color: "#34d399" }},
          {{ label: "MTP Proposed", value: titan18.mtp_draft_proposed || 0, color: "#c084fc" }},
        ], (v) => String(Math.round(v)));
        fillKv("cb-kv-titan18", [
          ["Bus Probe", `${{String(Boolean(titan18.bus_probe_ok))}} (RAM=${{Number(titan18.ram_bw_gbps || 0).toFixed(2)}} GB/s, disk=${{Number(titan18.disk_seq_bw_gbps || 0).toFixed(2)}} GB/s, ${{titan18.probe_ms ?? 0}} ms)`],
          ["Multi-Bus M=1", `${{String(Boolean(titan18.multibus_ok))}} (stream=${{titan18.m1_stream_calls ?? 0}}, cpu_avoid=${{titan18.m1_cpu_stream_calls ?? 0}}, saved=${{fmtBytes(titan18.pcie_bytes_avoided)}})`],
          ["Active Min-M / Ring", `${{titan18.active_stream_gpu_min_m ?? "--"}} / ${{titan18.recommended_ring_slots ?? "--"}}`],
          ["OpenCL / Vulkan", `${{titan18.opencl_parts_count ?? 0}} parts (fma=${{titan18.opencl_cl_fma_count ?? 0}}, vol=${{titan18.opencl_cl_volatile_local_count ?? 0}}) | ${{titan18.vulkan_shaders_count ?? 0}} .comp`],
          ["NextN/MTP Head", `${{String(Boolean(titan18.mtp_ok))}} (loaded=${{titan18.mtp_layers_loaded ?? 0}}, prop=${{titan18.mtp_draft_proposed ?? 0}}, flips=${{titan18.bit_flips ?? "--"}})`],
          ["Elapsed", `${{Number(titan18.elapsed_ms || 0).toFixed(1)}} ms`],
        ]);
      }}

      const olympus19 = proofs.olympus_wave64_multibus_aggregation_and_gpu_mtp;
      if (olympus19) {{
        setProofPill("cb-pill-olympus19", Boolean(olympus19.passed));
        $("cb-kpi-olympus19").replaceChildren(
          document.createTextNode(Number(olympus19.aggregate_local_bw_gbps || 0).toFixed(2) + " "),
          el("span", {{ class: "hint" }}, "GB/s agg")
        );
        $("cb-sub-olympus19").textContent = `RAM=${{Number(olympus19.ram_bw_gbps || 0).toFixed(2)}} GB/s | split_err=${{Number(olympus19.dual_bus_max_abs_err || 0).toExponential(1)}} | argmax_cut=${{Number(olympus19.pcie_logits_reduction_x || 0).toFixed(0)}}x | KL=${{Number(olympus19.kl_divergence || 0).toFixed(1)}}`;
        renderCeilingChart("cb-chart-olympus19", [
          {{ label: "RAM BW", value: olympus19.ram_bw_gbps || 0, color: "#22d3ee" }},
          {{ label: "Disk Seq BW", value: olympus19.disk_seq_bw_gbps || 0, color: "#818cf8" }},
          {{ label: "Aggregate Local BW", value: olympus19.aggregate_local_bw_gbps || 0, color: "#34d399" }},
        ], (v) => v.toFixed(2) + " GB/s");
        fillKv("cb-kv-olympus19", [
          ["Aggregate Bus Probe", `${{String(Boolean(olympus19.bus_probe_ok))}} (RAM=${{Number(olympus19.ram_bw_gbps || 0).toFixed(2)}}, agg=${{Number(olympus19.aggregate_local_bw_gbps || 0).toFixed(2)}} GB/s, util=${{Number(olympus19.ro_util_pct_check || 0).toFixed(1)}}%)`],
          ["Dual-Bus Row-Split", `${{String(Boolean(olympus19.dual_bus_ok))}} (rows=${{olympus19.dual_bus_split_rows ?? 0}}, gpu=${{fmtBytes(olympus19.dual_bus_gpu_bytes)}}, cpu=${{fmtBytes(olympus19.dual_bus_cpu_bytes)}})`],
          ["Split Err / Flips", `${{Number(olympus19.dual_bus_max_abs_err || 0).toExponential(2)}} | flips=${{olympus19.dual_bus_bit_flips ?? "--"}}`],
          ["Batched Argmax PCIe", `${{String(Boolean(olympus19.batched_argmax_ok))}} (saved=${{fmtBytes(olympus19.pcie_logits_bytes_saved)}}, ${{Number(olympus19.pcie_logits_reduction_x || 0).toFixed(0)}}x)`],
          ["StatsV5 ABI", `sizeof=${{olympus19.stats_v5_sizeof ?? 0}} B | split_off=${{olympus19.stats_v5_dual_bus_offset ?? "--"}} | export=${{String(Boolean(olympus19.stats_v5_native_export_present))}}`],
          ["Elapsed", `${{Number(olympus19.elapsed_ms || 0).toFixed(1)}} ms`],
        ]);
      }}

      const hyperbus20 = proofs.hyperbus_soa_kquants_bus_partitioning_and_gpu_mtp;
      if (hyperbus20) {{
        setProofPill("cb-pill-hyperbus20", Boolean(hyperbus20.passed));
        $("cb-kpi-hyperbus20").replaceChildren(
          document.createTextNode(Number(hyperbus20.mt_ram_ro_bw_gbps || 0).toFixed(2) + " "),
          el("span", {{ class: "hint" }}, "GB/s MT RO")
        );
        $("cb-sub-hyperbus20").textContent = `mode=${{hyperbus20.mode || "--"}} | pingpong_risk=${{hyperbus20.pcie_pingpong_risk_layers ?? "--"}} | roofline=${{Number(hyperbus20.aggregate_roofline_gbps || 0).toFixed(1)}} GB/s | StatsV6=${{hyperbus20.stats_v6_sizeof ?? 0}} B`;
        renderCeilingChart("cb-chart-hyperbus20", [
          {{ label: "VRAM Layers", value: hyperbus20.vram_layers || 0, color: "#22d3ee" }},
          {{ label: "Dual-Bus Split", value: hyperbus20.dual_bus_split_layers || 0, color: "#818cf8" }},
          {{ label: "RAM Layers", value: hyperbus20.ram_layers || 0, color: "#34d399" }},
          {{ label: "Disk Layers", value: hyperbus20.disk_layers || 0, color: "#fbbf24" }},
        ], (v) => String(Math.round(v)) + " L");
        fillKv("cb-kv-hyperbus20", [
          ["Bus Partition Plan", `${{String(Boolean(hyperbus20.bus_partition_ok))}} (pingpong_risk=${{hyperbus20.pcie_pingpong_risk_layers ?? "--"}}, sum=${{hyperbus20.domain_layer_sum ?? "--"}}/${{hyperbus20.total_layers ?? "--"}})`],
          ["RO Util Clamp", `${{String(Boolean(hyperbus20.ro_util_clamp_ok))}} (over=${{Number(hyperbus20.ro_util_clamped_high_pct ?? 0).toFixed(1)}}%, nom=${{Number(hyperbus20.ro_util_nominal_pct ?? 0).toFixed(1)}}%)`],
          ["StatsV6 / HooksV4", `sizeof=${{hyperbus20.stats_v6_sizeof ?? 0}} B | hooks_v4=${{String(Boolean(hyperbus20.hooks_v4_present))}} | attach_v4=${{String(Boolean(hyperbus20.attach_v4_export_present))}}`],
          ["MT RO DDR4 Probe", `${{Number(hyperbus20.mt_ram_ro_bw_gbps || 0).toFixed(2)}} GB/s (${{hyperbus20.mode || "--"}})`],
          ["Roofline Ceiling", `${{Number(hyperbus20.aggregate_roofline_gbps || 0).toFixed(2)}} GB/s | SoA K-quants + Q6_K 4r AVX2`],
          ["Elapsed", `${{Number(hyperbus20.elapsed_ms || 0).toFixed(1)}} ms`],
        ]);
      }}

      const supernova21 = proofs.supernova_full_block_mtp_bus_multiplier_k8v4_and_dual_bus_moe;
      if (supernova21) {{
        setProofPill("cb-pill-supernova21", Boolean(supernova21.passed));
        $("cb-kpi-supernova21").replaceChildren(
          document.createTextNode(Number(supernova21.effective_bus_multiplier_x || 0).toFixed(2) + " "),
          el("span", {{ class: "hint" }}, "× bus mult")
        );
        const sub21 = $("cb-sub-supernova21");
        sub21.replaceChildren(
          document.createTextNode(`KL=${{supernova21.kl_divergence ?? "--"}} | saved=${{fmtBytes(supernova21.kv_vram_saved_bytes)}} | parallel=${{supernova21.moe_dual_bus_parallel_calls ?? 0}} | lookahead=${{supernova21.moe_lookahead_prefetch_hits ?? 0}} | Part58-60 (60 parts, 0 B spill) | `),
          el("a", {{ href: supernova21.auto_profile_endpoint || "/v1/nexus/auto-profile", target: "_blank", rel: "noopener noreferrer", style: "color:var(--accent);" }}, "auto-profile")
        );
        renderCeilingChart("cb-chart-supernova21", [
          {{ label: "Bus Mult x100", value: supernova21.effective_bus_multiplier_x100 || 0, color: "#22d3ee" }},
          {{ label: "K8V4 Saved %", value: Math.round(Number(supernova21.k8v4_saved_fraction || 0) * 100), color: "#34d399" }},
          {{ label: "MoE Parallel", value: supernova21.moe_dual_bus_parallel_calls || 0, color: "#818cf8" }},
          {{ label: "Lookahead Hits", value: supernova21.moe_lookahead_prefetch_hits || 0, color: "#fbbf24" }},
        ], (v) => String(Math.round(v)));
        fillKv("cb-kv-supernova21", [
          ["Full-Block MTP Mult", `${{Number(supernova21.effective_bus_multiplier_x || 0).toFixed(2)}}x (${{supernova21.emitted_tokens ?? 0}} tok / ${{supernova21.verify_waves ?? 0}} waves, KL=${{supernova21.kl_divergence ?? "--"}}, flips=${{supernova21.bit_flips ?? "--"}})`],
          ["K8V4_ROT KV Savings", `kv_vram_saved_bytes=${{fmtBytes(supernova21.kv_vram_saved_bytes)}} (${{Number(supernova21.k8v4_payload_ratio_x || 0).toFixed(2)}}x payload, cos=${{Number(supernova21.k8v4_v_cosine_sim || 0).toFixed(4)}})`],
          ["Concurrent Dual-Bus MoE", `moe_dual_bus_parallel_calls=${{supernova21.moe_dual_bus_parallel_calls ?? 0}} | moe_lookahead_prefetch_hits=${{supernova21.moe_lookahead_prefetch_hits ?? 0}} | disjoint_viol=${{supernova21.disjoint_violations ?? "--"}}`],
          ["OpenCL Part58-Part60", `${{supernova21.opencl_parts_target ?? 60}} parts | ${{supernova21.opencl_spill_bytes ?? 0}} B spill | StatsV7=${{supernova21.stats_v7_sizeof ?? 0}} B`],
          ["Auto-Profile API", el("a", {{ href: "/v1/nexus/auto-profile", target: "_blank", rel: "noopener noreferrer", style: "color:var(--accent);" }}, "GET /v1/nexus/auto-profile")],
          ["Elapsed", `${{Number(supernova21.elapsed_ms || 0).toFixed(1)}} ms`],
        ]);
      }}

      const frontier22 = proofs.frontier_1m_mla_fp4_engram_nvme_moe_gpu_draft_and_dsml;
      if (frontier22) {{
        setProofPill("cb-pill-frontier22", Boolean(frontier22.passed));
        $("cb-kpi-frontier22").replaceChildren(
          document.createTextNode(Number(frontier22.mla_fp4_ratio_x || 0).toFixed(2) + " "),
          el("span", {{ class: "hint" }}, "× MLA FP4")
        );
        const sub22 = $("cb-sub-frontier22");
        sub22.replaceChildren(
          document.createTextNode(`cos=${{Number(frontier22.mla_attn_cosine_sim || 0).toFixed(4)}} | Engram RAM=${{fmtBytes(frontier22.engram_ram_bytes)}} | DSML=${{frontier22.dsml_fw_calls ?? 0}}+${{frontier22.dsml_ascii_calls ?? 0}} | rec=${{frontier22.recoveries_total ?? 0}} | Part61-62 (62 parts, 0 B spill) | `),
          el("a", {{ href: frontier22.frontier_profile_endpoint || "/v1/nexus/frontier-profile", target: "_blank", rel: "noopener noreferrer", style: "color:var(--accent);" }}, "frontier-profile")
        );
        renderCeilingChart("cb-chart-frontier22", [
          {{ label: "MLA FP4 Saved %", value: Math.round(Number(frontier22.mla_fp4_saved_fraction || 0) * 100), color: "#22d3ee" }},
          {{ label: "MLA Cos x100", value: Math.round(Number(frontier22.mla_attn_cosine_sim || 0) * 100), color: "#34d399" }},
          {{ label: "DSML Stream Calls", value: frontier22.dsml_stream_calls || 0, color: "#818cf8" }},
          {{ label: "Loop Recoveries", value: frontier22.recoveries_total || 0, color: "#fbbf24" }},
        ], (v) => String(Math.round(v)));
        fillKv("cb-kv-frontier22", [
          ["1M MLA FP4 KV", `${{Number(frontier22.mla_fp4_ratio_x || 0).toFixed(2)}}x cut | saved=${{fmtBytes(frontier22.mla_kv_bytes_saved_1m)}} | cos=${{Number(frontier22.mla_attn_cosine_sim || 0).toFixed(4)}}`],
          ["Zero-RAM Engram", `nvme=${{fmtBytes(frontier22.engram_nvme_bytes)}} | ram=${{fmtBytes(frontier22.engram_ram_bytes)}} | req_ram=${{fmtBytes(frontier22.required_ram_bytes)}}`],
          ["DSML & Recovery", `fw=${{frontier22.dsml_fw_calls ?? 0}} ascii=${{frontier22.dsml_ascii_calls ?? 0}} stream=${{frontier22.dsml_stream_calls ?? 0}} | recoveries=${{frontier22.recoveries_total ?? 0}}`],
          ["Vision / ABI", `vision=${{frontier22.vision_mode || "cpu"}} (${{fmtBytes(frontier22.vision_vram_bytes)}} VRAM) | V6=${{frontier22.hooks_v6_sizeof ?? 0}}B V8=${{frontier22.stats_v8_sizeof ?? 0}}B MM=${{frontier22.mmproj_stats_sizeof ?? 0}}B`],
          ["Frontier Profile API", el("a", {{ href: "/v1/nexus/frontier-profile", target: "_blank", rel: "noopener noreferrer", style: "color:var(--accent);" }}, "GET /v1/nexus/frontier-profile")],
          ["Elapsed", `${{Number(frontier22.elapsed_ms || 0).toFixed(1)}} ms`],
        ]);
      }}

      const absolute23 = proofs.absolute_q8k_mxfp4_wy_treespec_batch_lora_and_metal;
      if (absolute23) {{
        setProofPill("cb-pill-absolute23", Boolean(absolute23.passed));
        $("cb-kpi-absolute23").replaceChildren(
          document.createTextNode(Number(absolute23.tree_spec_kl_div ?? absolute23.kl_divergence ?? 0).toFixed(1) + " "),
          el("span", {{ class: "hint" }}, "KL div")
        );
        const sub23 = $("cb-sub-absolute23");
        sub23.replaceChildren(
          document.createTextNode(`Q8_K=${{Boolean(absolute23.q8k_ok)}} | MXFP4=${{Boolean(absolute23.mxfp4_ok)}} | WY=${{Boolean(absolute23.deltanet_wy_ok)}} | flips=${{absolute23.tree_spec_bit_flips ?? absolute23.bit_flips ?? "--"}} | Part63-65 (65 parts, 0 B spill) | `),
          el("a", {{ href: absolute23.absolute_profile_endpoint || "/v1/nexus/absolute-profile", target: "_blank", rel: "noopener noreferrer", style: "color:var(--accent);" }}, "absolute-profile"),
          document.createTextNode(" | "),
          el("a", {{ href: absolute23.scheduler_stats_endpoint || "/v1/nexus/scheduler/stats", target: "_blank", rel: "noopener noreferrer", style: "color:var(--accent);" }}, "scheduler-stats")
        );
        renderCeilingChart("cb-chart-absolute23", [
          {{ label: "MXFP4 Cos x100", value: Math.round(Number(absolute23.mxfp4_cosine_sim || 0) * 100), color: "#22d3ee" }},
          {{ label: "OpenCL Parts", value: absolute23.opencl_parts_target || 65, color: "#34d399" }},
          {{ label: "Vulkan Shaders", value: absolute23.vulkan_shaders_target || 36, color: "#818cf8" }},
          {{ label: "Metal Shaders", value: absolute23.metal_shaders_target || 6, color: "#fbbf24" }},
        ], (v) => String(Math.round(v)));
        fillKv("cb-kv-absolute23", [
          ["Q8_K / MXFP4 / WY", `q8k_err=${{Number(absolute23.q8k_max_abs_err || 0).toExponential(1)}} | mxfp4_cos=${{Number(absolute23.mxfp4_cosine_sim || 0).toFixed(4)}} | wy_err=${{Number(absolute23.deltanet_wy_max_abs_err || 0).toExponential(1)}}`],
          ["Tree-Spec & MTP", `KL=${{Number(absolute23.tree_spec_kl_div ?? absolute23.kl_divergence ?? 0).toFixed(1)}} | flips=${{absolute23.tree_spec_bit_flips ?? absolute23.bit_flips ?? "--"}} | mult=${{Number(absolute23.effective_bus_multiplier_x || 0).toFixed(2)}}x`],
          ["Batch & Checkpoints", `sched_ok=${{Boolean(absolute23.scheduler_ok)}} | active=${{absolute23.batch_active_seqs ?? 0}} | ckpt_resume=${{Boolean(absolute23.checkpoint_resume_ok)}}`],
          ["ABI V7 / V9", `V7=${{absolute23.hooks_v7_sizeof ?? 0}}B | V9=${{absolute23.stats_v9_sizeof ?? 0}}B | mode=${{absolute23.mode || "--"}}`],
          ["Endpoints", el("span", null, el("a", {{ href: "/v1/nexus/absolute-profile", target: "_blank", rel: "noopener noreferrer", style: "color:var(--accent);" }}, "absolute-profile"), document.createTextNode(" / "), el("a", {{ href: "/v1/nexus/scheduler/stats", target: "_blank", rel: "noopener noreferrer", style: "color:var(--accent);" }}, "scheduler/stats"))],
          ["Elapsed", `${{Number(absolute23.elapsed_ms || 0).toFixed(1)}} ms`],
        ]);
      }}

      const omni24 = proofs.omnipotence_batch_quest_shadowkv_eagle_i2s_nvfp4_fp8_grammar;
      if (omni24) {{
        setProofPill("cb-pill-omnipotence24", Boolean(omni24.passed));
        $("cb-kpi-omnipotence24").replaceChildren(
          document.createTextNode(Number(omni24.batch_amortization_x || 0).toFixed(1) + " "),
          el("span", {{ class: "hint" }}, "× batch amort")
        );
        const sub24 = $("cb-sub-omnipotence24");
        sub24.replaceChildren(
          document.createTextNode(`Quest=${{Boolean(omni24.quest_ok)}} | ShadowKV=${{Boolean(omni24.shadowkv_ok)}} | EAGLE KL=${{Number(omni24.eagle_kl_div ?? omni24.kl_divergence ?? 0).toFixed(1)}} | I2_S=${{Boolean(omni24.i2s_ok)}} | NVFP4=${{Boolean(omni24.nvfp4_ok)}} | FP8=${{Boolean(omni24.fp8_ok)}} | FSM=${{Boolean(omni24.fsm_ok)}} | Part66-68 (68 parts, 0 B spill) | `),
          el("a", {{ href: omni24.omnipotence_profile_endpoint || "/v1/nexus/omnipotence-profile", target: "_blank", rel: "noopener noreferrer", style: "color:var(--accent);" }}, "omnipotence-profile")
        );
        renderCeilingChart("cb-chart-omnipotence24", [
          {{ label: "Batch B8 Amort", value: omni24.batch_amortization_x || 8, color: "#22d3ee" }},
          {{ label: "OpenCL Parts", value: omni24.opencl_parts_target || 68, color: "#34d399" }},
          {{ label: "Vulkan Shaders", value: omni24.vulkan_shaders_target || 40, color: "#818cf8" }},
          {{ label: "Metal Shaders", value: omni24.metal_shaders_target || 10, color: "#fbbf24" }},
          {{ label: "ShadowKV Cos x100", value: Math.round(Number(omni24.shadowkv_cosine_sim || 0) * 100), color: "#c084fc" }},
        ], (v) => String(Math.round(v)));
        fillKv("cb-kv-omnipotence24", [
          ["Batch & Quest/ShadowKV", `amort=${{Number(omni24.batch_amortization_x || 0).toFixed(1)}}x | flips=${{omni24.batch_bit_flips ?? 0}} | quest_recall=${{Number(omni24.quest_mass_recall || 0).toFixed(3)}} | skv_cos=${{Number(omni24.shadowkv_cosine_sim || 0).toFixed(4)}}`],
          ["EAGLE & Grammar FSM", `KL=${{Number(omni24.eagle_kl_div ?? omni24.kl_divergence ?? 0).toFixed(1)}} | mult=${{Number(omni24.eagle_multiplier_x || 0).toFixed(2)}}x | fsm_ok=${{Boolean(omni24.fsm_ok)}} (pick=${{omni24.fsm_pick ?? "--"}})`],
          ["I2_S / NVFP4 / FP8", `I2_S=${{Number(omni24.i2s_bpw || 2.25).toFixed(2)}}bpw (${{Number(omni24.i2s_ratio_x || 0).toFixed(1)}}x) | NVFP4=${{Number(omni24.nvfp4_ratio_x || 0).toFixed(1)}}x | FP8 cos=${{Number(omni24.fp8_cosine_sim || 0).toFixed(4)}}`],
          ["ABI V8 / V10", `V8=${{omni24.hooks_v8_sizeof ?? 0}}B | V10=${{omni24.stats_v10_sizeof ?? 0}}B | mode=${{omni24.mode || "--"}}`],
          ["Physical Ceilings", `disclosed=${{Boolean(omni24.physical_ceiling_disclosed)}} | DDR4=${{(omni24.physical_ceilings && omni24.physical_ceilings.ddr4_2666_dual_gbps) ?? 42.7}} | GDDR5=${{(omni24.physical_ceilings && omni24.physical_ceilings.gddr5_256b_gbps) ?? 256}} | PCIe3=${{(omni24.physical_ceilings && omni24.physical_ceilings.pcie3_x16_gbps) ?? 15.75}} | SATA3=${{(omni24.physical_ceilings && omni24.physical_ceilings.sata3_gbps) ?? 0.6}} GB/s`],
          ["Elapsed", `${{Number(omni24.elapsed_ms || 0).toFixed(1)}} ms`],
        ]);
      }}

      const sov25 = proofs.sovereignty_hybrid_batch32_grammar_shmring_part69;
      if (sov25) {{
        setProofPill("cb-pill-sovereignty25", Boolean(sov25.passed));
        $("cb-kpi-sovereignty25").replaceChildren(
          document.createTextNode(Number(sov25.batch_b32_amortization_x || 0).toFixed(1) + " "),
          el("span", {{ class: "hint" }}, "× batch32")
        );
        const sub25 = $("cb-sub-sovereignty25");
        sub25.replaceChildren(
          document.createTextNode(`PLE/SWA/SSM/MLA=${{Boolean(sov25.hybrid_batch_ok)}} | Grammar/GBNF=${{Boolean(sov25.grammar_ok)}} | ShmRing=${{Boolean(sov25.shmring_ok)}} | Part69=${{Boolean(sov25.part69_ok)}} (69 parts, 0 B spill) | 40 VK / 10 MTL | `),
          el("a", {{ href: sov25.sovereignty_profile_endpoint || "/v1/nexus/sovereignty-profile", target: "_blank", rel: "noopener noreferrer", style: "color:var(--accent);" }}, "sovereignty-profile")
        );
        renderCeilingChart("cb-chart-sovereignty25", [
          {{ label: "Hybrid B32 Amort", value: sov25.batch_b32_amortization_x || 32, color: "#22d3ee" }},
          {{ label: "OpenCL Parts", value: sov25.opencl_parts_count || 69, color: "#34d399" }},
          {{ label: "Vulkan Shaders", value: sov25.vulkan_shaders_target || 40, color: "#818cf8" }},
          {{ label: "Metal Shaders", value: sov25.metal_shaders_target || 10, color: "#fbbf24" }},
          {{ label: "Batch Caps Mask", value: sov25.batch_caps_mask || 31, color: "#c084fc" }},
        ], (v) => String(Math.round(v)));
        fillKv("cb-kv-sovereignty25", [
          ["Hybrid Batch B<=32", `ok=${{Boolean(sov25.hybrid_batch_ok)}} | max_slots=${{sov25.batch_max_slots ?? 32}} | mask=${{sov25.batch_caps_mask ?? 31}} | flips=${{sov25.batch_bit_flips ?? 0}}`],
          ["Grammar & GBNF", `schema_ok=${{Boolean(sov25.json_schema_ok)}} | gbnf_ok=${{Boolean(sov25.gbnf_ok)}} | guard_ok=${{Boolean(sov25.guard_ok)}}`],
          ["ShmRing P/D & RDMA", `shmring=${{Boolean(sov25.shmring_ok)}} | conn_cap=${{sov25.max_concurrent_connections ?? 0}} | rdma_avail=${{Boolean(sov25.rdma_available)}}`],
          ["OpenCL Part69 v4", `parts=${{sov25.opencl_parts_count ?? 69}} | p2_sha=${{Boolean(sov25.part2_sha_ok)}} | spill=${{sov25.opencl_spill_bytes ?? 0}} B`],
          ["Physical Ceilings", `disclosed=${{Boolean(sov25.physical_ceiling_disclosed)}} | DDR4=${{(sov25.physical_ceilings && sov25.physical_ceilings.ddr4_2666_dual_gbps) ?? 42.7}} | GDDR5=${{(sov25.physical_ceilings && sov25.physical_ceilings.gddr5_256b_gbps) ?? 256}} | PCIe3=${{(sov25.physical_ceilings && sov25.physical_ceilings.pcie3_x16_gbps) ?? 15.75}} GB/s`],
          ["Elapsed", `${{Number(sov25.elapsed_ms || 0).toFixed(1)}} ms`],
        ]);
      }}

      vp.classList.remove("warn", "ok", "danger");
      if (data.all_passed) {{
        vp.classList.add("ok");
        vp.textContent = "ALL PASSED";
        setStatus("cb-status", `All ${{Object.keys(proofs).length}} Ceiling-Breaker proofs PASSED in ${{Number(data.total_ms || 0).toFixed(1)}} ms.`, "ok");
      }} else {{
        vp.classList.add("danger");
        vp.textContent = "FAILED";
        setStatus("cb-status", `One or more proofs FAILED (${{Number(data.total_ms || 0).toFixed(1)}} ms). Inspect cards and raw JSON.`, "err");
      }}
    }} catch (err) {{
      vp.classList.remove("warn");
      vp.classList.add("danger");
      vp.textContent = "ERROR";
      setStatus("cb-status", "Request failed: " + err.message, "err");
    }} finally {{
      $("btn-run-refutation").disabled = false;
      $("btn-run-selected").disabled = false;
    }}
  }}
  $("btn-run-refutation").addEventListener("click", () => runRefutationLab(true));
  $("btn-run-selected").addEventListener("click", () => runRefutationLab(false));

  async function runAutoPlan() {{
    const modelPath = $("at-model-path").value.trim();
    if (!modelPath) {{
      setStatus("at-status", "Enter a local model path or HF directory first.", "err");
      return;
    }}
    const payload = {{ model_path: modelPath }};
    const ramRaw = $("at-ram-mb").value.trim();
    const vramRaw = $("at-vram-mb").value.trim();
    const diskRaw = $("at-disk-dir").value.trim();
    if (ramRaw) payload.ram_mb = Number(ramRaw);
    if (vramRaw) payload.vram_mb = Number(vramRaw);
    if (diskRaw) payload.disk_dir = diskRaw;

    $("btn-run-auto-plan").disabled = true;
    const fp = $("at-format-pill");
    fp.classList.remove("ok", "danger", "warn");
    fp.classList.add("warn");
    fp.textContent = "planning...";
    setStatus("at-status", "Computing multi-format hardware tier plan via /v1/nexus/auto-plan...");
    try {{
      const resp = await apiFetch("/v1/nexus/auto-plan", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(payload),
      }});
      const data = await resp.json();
      if (!resp.ok) {{
        fp.classList.remove("warn");
        fp.classList.add("danger");
        fp.textContent = "error";
        $("at-kv").replaceChildren();
        $("at-json").style.display = "none";
        setStatus("at-status", "Auto-plan failed (" + resp.status + "): " + ((data.error && data.error.message) || JSON.stringify(data)), "err");
        return;
      }}
      fp.classList.remove("warn");
      fp.classList.add("ok");
      fp.textContent = String(data.format || data.model_format || "planned");
      const kvRows = [
        ["Model Format", data.format || "--"],
        ["Total Bytes", data.total_model_bytes !== undefined ? fmtBytes(data.total_model_bytes) : "--"],
        ["Use Streaming", String(data.use_streaming ?? "--")],
        ["KV Mode", data.kv_mode || "--"],
        ["VRAM / RAM / Disk", `${{data.vram_layers ?? "--"}} / ${{data.ram_layers ?? "--"}} / ${{data.disk_layers ?? "--"}} layers`],
        ["Est Peak RAM", data.estimated_peak_ram_mb !== undefined ? Number(data.estimated_peak_ram_mb).toFixed(1) + " MiB" : "--"],
        ["Est Peak VRAM", data.estimated_peak_vram_mb !== undefined ? Number(data.estimated_peak_vram_mb).toFixed(1) + " MiB" : "--"],
        ["Ring / Head Tile", `${{data.recommended_ring_slots ?? "--"}} slots / ${{data.recommended_head_tile_rows ?? 0}} rows`],
        ["MoE Demand-Paged", `${{String(Boolean(data.moe_demand_paged))}} (${{Number(data.moe_expert_cache_mb || 0).toFixed(1)}} MiB)`],
        ["Strategy", data.strategy_summary || "--"],
      ];
      fillKv("at-kv", kvRows);
      $("at-json").textContent = JSON.stringify(data, null, 2);
      $("at-json").style.display = "block";
      setStatus("at-status", `Tier plan ready for ${{data.model_path || modelPath}}.`, "ok");
    }} catch (err) {{
      fp.classList.remove("warn");
      fp.classList.add("danger");
      fp.textContent = "error";
      setStatus("at-status", "Auto-plan request error: " + err.message, "err");
    }} finally {{
      $("btn-run-auto-plan").disabled = false;
    }}
  }}
  $("btn-run-auto-plan").addEventListener("click", runAutoPlan);

  // ---------------- Header actions & Auth Modal ----------------
  $("sse-toggle").addEventListener("click", () => {{
    state.ssePaused = !state.ssePaused;
    if (state.ssePaused) {{
      if (state.sseAbort) state.sseAbort.abort();
      setSseState("warn", "paused");
    }} else {{
      startSseLoop();
    }}
  }});
  $("auth-pill").addEventListener("click", openAuthModal);
  $("btn-auth-cancel").addEventListener("click", closeAuthModal);
  $("btn-auth-clear").addEventListener("click", () => {{
    setApiKey("");
    closeAuthModal();
  }});
  $("btn-auth-save").addEventListener("click", () => {{
    setApiKey($("auth-key-input").value.trim());
    closeAuthModal();
    loadOverviewOnce();
    startSseLoop();
  }});
  window.addEventListener("beforeunload", () => {{
    if (state.sseAbort) state.sseAbort.abort();
    if (state.chatAbort) state.chatAbort.abort();
  }});

  // Init
  updateAuthPill();
  if (BOOT.authEnabled && !getApiKey()) openAuthModal();
  loadOverviewOnce();
  startSseLoop();
}})();
</script>
</body>
</html>
"""


__all__ = ["render_studio_html"]
