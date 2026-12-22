"""NEXUS Local Cloud Cube: Multi-Worker Orchestrator & Unified Nexter Control Plane.

Brings up a real multi-node NXC2 Local Cloud Cube (in-process async workers or
multi-port TCP nodes) pooling every worker's CPU/RAM/disk/optional-GPU into a
single typed NexterVector tensor product with:
  - Ed25519 / HMAC-SHA256 authenticated handshake + anti-replay
  - Power-of-Two-Choices (Po2C) queue-aware job dispatch
  - R=2 content-addressed block replication (EntropyGate + ThrashGuard + 48B descriptors)
  - Zero-loss NexterV4Runtime distributed execution
  - Two-round convergent CvRDT gossip sync
  - Convex LP tier planner, Sigma_Nx phase diagram, and coupled thermal guard
  - Live localhost HTTP JSON + HTML dashboard (optional)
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

from ..nexter.planner import (
    sigma_nx_phase,
    solve_tier_lp,
    thermal_coupled_guard,
)
from ..nexter.security import generate_cluster_secret
from ..nexter.spec import CANONICAL_LINKS, CANONICAL_NODE
from .coordinator import NexusCloudCoordinator
from .worker import NexusWorkerServer


class NexusLocalCloudCube:
    """Self-contained multi-node NXC2 Local Cloud Cube powered by Nexter v4.1."""

    def __init__(
        self,
        *,
        num_workers: int = 3,
        host: str = "127.0.0.1",
        base_port: int = 0,
        ram_per_worker_mb: float = 256.0,
        disk_per_worker_mb: float = 512.0,
        threads_per_worker: int = 2,
        enable_native: bool = False,
        require_hmac: bool = True,
        vault_root: str | None = None,
    ) -> None:
        self.num_workers = max(1, int(num_workers))
        self.host = host
        self.base_port = int(base_port)
        self.ram_per_worker_mb = float(ram_per_worker_mb)
        self.disk_per_worker_mb = float(disk_per_worker_mb)
        self.threads_per_worker = max(1, int(threads_per_worker))
        self.enable_native = bool(enable_native)
        self.cluster_secret = generate_cluster_secret() if require_hmac else None
        self.vault_root = vault_root or tempfile.mkdtemp(prefix="nexus_cube_")
        os.makedirs(self.vault_root, exist_ok=True)

        self.workers: list[NexusWorkerServer] = []
        self.coordinator = NexusCloudCoordinator(
            node_id="cube-coord",
            cluster_secret=self.cluster_secret,
        )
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
                disk_budget_mb=self.disk_per_worker_mb,
                vault_dir=wdir,
                threads=self.threads_per_worker,
                cluster_secret=self.cluster_secret,
                enable_native=self.enable_native,
            )
            await srv.start()
            self.workers.append(srv)
            await self.coordinator.add_peer(
                srv.node_id,
                self.host,
                srv.port,
                authenticate=True,
                fetch_caps=True,
            )
        await self.coordinator.sync_crdt_all()
        if self.workers:
            self.workers[0].warmup()
        return self.snapshot()

    async def kill_worker(self, node_id: str) -> bool:
        """Stop one worker server cleanly to simulate node failure / failover chaos."""
        for srv in self.workers:
            if srv.node_id == node_id:
                await srv.stop()
                return True
        return False

    def snapshot(self) -> dict[str, Any]:
        pooled = self.coordinator.pooled_nexter_unit()
        alive_count = sum(1 for p in self.coordinator.peers.values() if p.alive)
        lp = solve_tier_lp(model_gib=38.0, vram_gib=CANONICAL_NODE.vram_gib, ram_gib=CANONICAL_NODE.ram_gib)
        sig = sigma_nx_phase(nodes=max(1, alive_count), link="10G_ETH", ai_flop_per_byte=64.0)
        th = thermal_coupled_guard(regime="sic_nf20nm_K75", v_dd_v=0.45)

        peers_out: list[dict[str, Any]] = []
        for nid, p in sorted(self.coordinator.peers.items()):
            peers_out.append({
                "node_id": nid,
                "host": p.host,
                "port": p.port,
                "alive": p.alive,
                "authenticated": p.authenticated,
                "auth_scheme": p.last_caps.get("auth_scheme", "unknown"),
                "rtt_ms": round(p.last_rtt_ms, 3),
                "inflight": p.inflight_est,
                "ops": p.last_caps.get("ops", 0),
                "native_dll": bool(p.last_caps.get("native_dll", False)),
                "nx_cap_gib": round(p.nexter_unit.m_cap_gib, 3),
            })

        return {
            "cloud_name": "NEXUS x nexter v4.1 Local Cloud Cube",
            "protocol": "NXC2",
            "uptime_s": round(max(0.0, time.time() - self.started_at), 2) if self.started_at else 0.0,
            "alive_nodes": alive_count,
            "total_nodes": len(self.coordinator.peers),
            "pooled_nexter_unit": pooled.to_dict(),
            "wire_stats": self.coordinator.wire_stats(),
            "crdt": self.coordinator.crdt.summary(),
            "blocks_tracked": len(self.coordinator.crdt.all_blocks()),
            "planner": {
                "lp_38gib_model": lp.to_dict(),
                "sigma_nx_10g": sig.to_dict(),
                "thermal_sic_k75": th.to_dict(),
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
<title>NEXUS x nexter v4.1 Local Cloud Cube</title>
<style>
  :root { --bg:#080c14; --card:#101827; --border:#1f2d45; --acc:#38bdf8; --ok:#34d399; --warn:#fbbf24; --txt:#e2e8f0; --mut:#94a3b8; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--txt); padding:24px; }
  .wrap { max-width:1100px; margin:0 auto; }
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
  <h1>NEXUS x nexter v4.1 &middot; Local Cloud Cube</h1>
  <div class="sub">NXC2 Multiplexed Binary Fabric &middot; Zero-Loss Runtime &middot; R=2 CRDT Replication &middot; Po2C Scheduler &middot; Ed25519/HMAC Auth</div>
  <div class="grid">
    <div class="card"><div class="k">Alive Nodes</div><div class="v ok" id="nodes">-</div></div>
    <div class="card"><div class="k">Pooled Capacity (Nx)</div><div class="v" id="cap">-</div></div>
    <div class="card"><div class="k">Pooled Bandwidth</div><div class="v" id="bw">-</div></div>
    <div class="card"><div class="k">CRDT Jobs / Blocks</div><div class="v" id="jobs">-</div></div>
    <div class="card"><div class="k">Bytes Saved (Zero-Loss)</div><div class="v ok" id="saved">-</div></div>
  </div>
  <div class="card" style="margin-bottom:16px">
    <div class="k" style="margin-bottom:8px">Cluster Nodes</div>
    <table>
      <thead><tr><th>Node ID</th><th>Endpoint</th><th>Status</th><th>Auth</th><th>RTT (ms)</th><th>Cap (GiB)</th><th>Native DLL</th></tr></thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>
  <div class="card">
    <div class="k" style="margin-bottom:8px">Physics Planner (Convex LP / Sigma_Nx / Coupled Thermal)</div>
    <pre id="planner">loading...</pre>
  </div>
</div>
<script>
async function refresh() {
  try {
    const r = await fetch('/api/status');
    const j = await r.json();
    document.getElementById('nodes').textContent = `${j.alive_nodes} / ${j.total_nodes}`;
    document.getElementById('cap').textContent = `${j.pooled_nexter_unit.m_cap_gib.toFixed(2)} GiB`;
    document.getElementById('bw').textContent = `${j.pooled_nexter_unit.b_rw_gb_s.toFixed(1)} GB/s`;
    document.getElementById('jobs').textContent = `${j.crdt.jobs_completed} / ${j.blocks_tracked}`;
    document.getElementById('saved').textContent = `${(j.crdt.bytes_saved / 1024).toFixed(1)} KiB`;
    const tb = document.getElementById('tbody');
    tb.innerHTML = j.peers.map(p => `<tr>
      <td>${p.node_id}</td>
      <td>${p.host}:${p.port}</td>
      <td><span class="pill ${p.alive ? '' : 'dead'}">${p.alive ? 'ONLINE' : 'QUARANTINED'}</span></td>
      <td>${p.authenticated ? p.auth_scheme : 'no'}</td>
      <td>${p.rtt_ms}</td>
      <td>${p.nx_cap_gib}</td>
      <td>${p.native_dll ? 'yes' : 'py-zero-loss'}</td>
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
    loop: asyncio.AbstractEventLoop,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> tuple[ThreadingHTTPServer, threading.Thread]:
    """Launch lightweight HTTP dashboard + /api/status JSON endpoint for a live cube."""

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
