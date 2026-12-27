"""NEXUS v25.0 Omni-Core — Local Cloud Cube Multi-Node Orchestrator & Dashboard.

Brings up a self-contained multi-node NXC2 Local Cloud Cube pooling worker RAM,
CPU threads, and disk vaults under a single coordinator with:
  - R=2 replica placement & OMNI-SPLIT row sharding
  - OmniPlanner LP/KKT tier planning, Sigma_Nx phase diagram, and thermal guard
  - Graceful chaos failover testing (`kill_worker`)
  - Optional lightweight localhost HTTP JSON + HTML dashboard
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from ..core.planner import (
    CANONICAL_LINKS,
    HardwareProfile,
    ModelProfile,
    OmniPlanner,
    sigma_nx_phase,
    solve_tier_lp,
    thermal_coupled_guard,
)
from .coordinator import NexusCloudCoordinator
from .worker import NexusWorkerServer


class NexusLocalCloudCube:
    """Self-contained multi-node NXC2 Local Cloud Cube."""

    def __init__(
        self,
        *,
        num_workers: int = 3,
        host: str = "127.0.0.1",
        base_port: int = 0,
        ram_per_worker_mb: float = 256.0,
        threads_per_worker: int = 2,
        vault_root: str | None = None,
    ) -> None:
        self.num_workers = max(1, int(num_workers))
        self.host = host
        self.base_port = int(base_port)
        self.ram_per_worker_mb = float(ram_per_worker_mb)
        self.threads_per_worker = max(1, int(threads_per_worker))
        self.vault_root = vault_root or tempfile.mkdtemp(prefix="nexus_cube_")
        os.makedirs(self.vault_root, exist_ok=True)

        self.workers: list[NexusWorkerServer] = []
        self.coordinator = NexusCloudCoordinator(node_id="cube-coord")
        self.planner = OmniPlanner()
        self.started_at: float = 0.0

    async def start(self) -> dict[str, Any]:
        self.started_at = time.time()
        for i in range(self.num_workers):
            port = (self.base_port + i) if self.base_port > 0 else 0
            wdir = os.path.join(self.vault_root, f"node-{i}")
            srv = NexusWorkerServer(
                host=self.host,
                port=port,
                node_id=f"nx-node-{i}",
                ram_budget_mb=self.ram_per_worker_mb,
                vault_dir=wdir,
                threads=self.threads_per_worker,
            )
            await srv.start()
            self.workers.append(srv)
            await self.coordinator.add_peer(srv.node_id, self.host, srv.port)
        await self.coordinator.ping_all()
        return self.snapshot()

    async def kill_worker(self, node_id: str) -> bool:
        """Stop one worker cleanly to simulate failover chaos."""
        for srv in self.workers:
            if srv.node_id == node_id:
                await srv.stop()
                if node_id in self.coordinator.peers:
                    self.coordinator.peers[node_id].alive = False
                return True
        return False

    def snapshot(self) -> dict[str, Any]:
        alive_count = sum(1 for p in self.coordinator.peers.values() if p.alive)
        pooled_ram_mb = alive_count * self.ram_per_worker_mb
        pooled_threads = alive_count * self.threads_per_worker
        hw = HardwareProfile(
            tier_id="local_cube",
            vram_gib=0.0,
            ram_gib=pooled_ram_mb / 1024.0,
        )
        lp = solve_tier_lp(model_gib=32.0, vram_gib=12.0, ram_gib=32.0, hardware=hw)
        sig = sigma_nx_phase(nodes=max(1, alive_count), link="10G_ETH", ai_flop_per_byte=64.0)
        th = thermal_coupled_guard(regime="high_flux_coldplate", v_dd_v=0.45)

        peers_out: list[dict[str, Any]] = []
        for nid, p in sorted(self.coordinator.peers.items()):
            peers_out.append(
                {
                    "node_id": nid,
                    "host": p.host,
                    "port": p.port,
                    "alive": p.alive,
                    "rtt_ms": round(p.last_rtt_ms, 3),
                    "ops": p.last_caps.get("ops", 0),
                    "shards_count": p.last_caps.get("shards_count", 0),
                    "native_lib": bool(p.last_caps.get("native_lib", False)),
                    "isa": p.last_caps.get("isa", "unknown"),
                }
            )

        return {
            "cloud_name": "NEXUS v25.0 Omni-Core Local Cloud Cube",
            "protocol": "NXC2",
            "uptime_s": round(max(0.0, time.time() - self.started_at), 2) if self.started_at else 0.0,
            "alive_nodes": alive_count,
            "total_nodes": len(self.coordinator.peers),
            "pooled_ram_mb": round(pooled_ram_mb, 2),
            "pooled_threads": pooled_threads,
            "wire_stats": self.coordinator.wire_stats(),
            "planner": {
                "lp_32gib_model": lp.to_dict(),
                "sigma_nx_10g": sig.to_dict(),
                "thermal_coldplate": th.to_dict(),
                "sample_plan": self.planner.plan(ModelProfile(total_params_b=7.0, bpw=12.0), hardware=hw),
            },
            "canonical_links": {k: v.to_dict() for k, v in CANONICAL_LINKS.items()},
            "peers": peers_out,
        }

    async def stop(self) -> None:
        await self.coordinator.close()
        for srv in self.workers:
            try:
                await srv.stop()
            except Exception:
                pass
        self.workers.clear()


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>NEXUS v25.0 Omni-Core Local Cloud Cube</title>
<style>
  :root { --bg:#080c14; --card:#101827; --border:#1f2d45; --acc:#38bdf8; --ok:#34d399; --txt:#e2e8f0; --mut:#94a3b8; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--txt); padding:24px; }
  .wrap { max-width:1080px; margin:0 auto; }
  h1 { margin:0 0 6px; font-size:24px; color:#fff; }
  .sub { color:var(--mut); font-size:13px; margin-bottom:20px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; margin-bottom:18px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; }
  .k { font-size:11px; color:var(--mut); text-transform:uppercase; letter-spacing:0.05em; }
  .v { font-size:20px; font-weight:700; margin-top:6px; color:var(--acc); }
  .ok { color:var(--ok); }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); }
  th { color:var(--mut); font-size:11px; text-transform:uppercase; }
  .pill { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; background:#12332a; color:var(--ok); }
  .pill.dead { background:#3b161b; color:#fb7185; }
  pre { margin:0; font-family:Consolas,monospace; font-size:12px; color:#cbd5e1; white-space:pre-wrap; }
</style>
</head>
<body>
<div class="wrap">
  <h1>NEXUS v25.0 Omni-Core &middot; Local Cloud Cube</h1>
  <div class="sub">NXC2 Multiplexed Binary Fabric &middot; BF16-X12 + GGML Quant Shards &middot; OMNI-SPLIT &amp; R=2 Failover</div>
  <div class="grid">
    <div class="card"><div class="k">Alive Nodes</div><div class="v ok" id="nodes">-</div></div>
    <div class="card"><div class="k">Pooled RAM</div><div class="v" id="ram">-</div></div>
    <div class="card"><div class="k">Pooled Threads</div><div class="v" id="thr">-</div></div>
    <div class="card"><div class="k">Wire Reduction</div><div class="v ok" id="wred">-</div></div>
  </div>
  <div class="card" style="margin-bottom:16px">
    <div class="k" style="margin-bottom:8px">Cluster Nodes</div>
    <table>
      <thead><tr><th>Node ID</th><th>Endpoint</th><th>Status</th><th>RTT (ms)</th><th>Shards</th><th>ISA</th></tr></thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>
  <div class="card">
    <div class="k" style="margin-bottom:8px">OmniPlanner Telemetry</div>
    <pre id="planner">loading...</pre>
  </div>
</div>
<script>
async function refresh() {
  try {
    const r = await fetch('/api/status');
    const j = await r.json();
    document.getElementById('nodes').textContent = `${j.alive_nodes} / ${j.total_nodes}`;
    document.getElementById('ram').textContent = `${j.pooled_ram_mb.toFixed(0)} MiB`;
    document.getElementById('thr').textContent = `${j.pooled_threads}`;
    document.getElementById('wred').textContent = `${j.wire_stats.wire_reduction_x}x`;
    document.getElementById('tbody').innerHTML = j.peers.map(p => `<tr>
      <td>${p.node_id}</td>
      <td>${p.host}:${p.port}</td>
      <td><span class="pill ${p.alive ? '' : 'dead'}">${p.alive ? 'ONLINE' : 'OFFLINE'}</span></td>
      <td>${p.rtt_ms}</td>
      <td>${p.shards_count}</td>
      <td>${p.isa}</td>
    </tr>`).join('');
    document.getElementById('planner').textContent = JSON.stringify(j.planner, null, 2);
  } catch (e) {}
}
setInterval(refresh, 1500);
refresh();
</script>
</body>
</html>
"""


def start_dashboard_server(
    cube: NexusLocalCloudCube,
    loop: asyncio.AbstractEventLoop | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> tuple[ThreadingHTTPServer, threading.Thread]:
    """Launch lightweight HTTP dashboard + /api/status JSON endpoint for a live cube."""
    del loop

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, ctype: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.startswith("/api/status") or self.path.startswith("/health"):
                data = cube.snapshot()
                self._send(200, "application/json; charset=utf-8", json.dumps(data, indent=2).encode("utf-8"))
                return
            if self.path == "/" or self.path.startswith("/index"):
                self._send(200, "text/html; charset=utf-8", _DASHBOARD_HTML.encode("utf-8"))
                return
            self._send(404, "application/json", b'{"error":"not_found"}')

    srv = ThreadingHTTPServer((host, int(port)), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True, name="nexus-cube-dashboard")
    th.start()
    return srv, th


__all__ = ["NexusLocalCloudCube", "start_dashboard_server"]
