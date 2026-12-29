"""NEXUS v28.0 OMNI-SINGULARITY — Zero-Trust Local Cloud Cube & Control-Plane Dashboard.

Brings up a self-contained multi-node NXC2 Local Cloud Cube pooling worker RAM,
CPU threads, NXAR cold vaults, and replicated CRDT state under zero-trust auth:
  - Optional mutual Ed25519/HMAC authentication (`require_auth`, `identity`, `cluster_secret`)
  - Replicated `MeshStateCRDT` across coordinator and all workers
  - `NexterControlPlane` pooled resource & routing snapshot
  - R=2 replica placement & OMNI-SPLIT row sharding
  - OmniPlanner LP/KKT tier planning, Sigma_Nx phase diagram, and thermal guard
  - Deterministic EOF chaos failover testing (`kill_worker`)
  - Lightweight localhost HTTP JSON + HTML dashboard
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import os
import secrets
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .._version import CODENAME, __version__
from ..native_ffi import get_num_threads, native_available, set_num_threads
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
from .protocol import load_security_types
from . import worker as _worker_mod
from .worker import (
    NexusWorkerServer,
    _crdt_digest_safe,
    _crdt_snapshot_safe,
    _crdt_upsert_peer_safe,
    _make_crdt,
)


class _FallbackNexterControlPlane:
    """Lightweight control plane exposing pooled Nexter metrics and planner hooks."""

    def __init__(self, coordinator: NexusCloudCoordinator, planner: OmniPlanner, crdt: Any) -> None:
        self.coordinator = coordinator
        self.planner = planner
        self.crdt = crdt

    def snapshot(self) -> dict[str, Any]:
        return {
            "pooled_unit": self.coordinator.pooled_nexter_unit(),
            "crdt_digest": _crdt_digest_safe(self.crdt),
            "crdt_key_count": len(_crdt_snapshot_safe(self.crdt)),
            "failovers": len(self.coordinator.failover_events),
        }


_CACHED_CTRL_PLANE_CLS: Any = None
_CTRL_PLANE_CHECKED: bool = False


def _make_control_plane(coordinator: NexusCloudCoordinator, planner: OmniPlanner, crdt: Any) -> Any:
    global _CACHED_CTRL_PLANE_CLS, _CTRL_PLANE_CHECKED
    if not _CTRL_PLANE_CHECKED:
        for mod_name in ("nexus.nexter", "nexus.nexter.control_plane"):
            try:
                mod = importlib.import_module(mod_name)
                cls = getattr(mod, "NexterControlPlane", None)
                if cls is not None:
                    _CACHED_CTRL_PLANE_CLS = cls
                    break
            except Exception:
                continue
        _CTRL_PLANE_CHECKED = True
    if _CACHED_CTRL_PLANE_CLS is not None:
        try:
            return _CACHED_CTRL_PLANE_CLS(planner=planner)
        except TypeError:
            try:
                return _CACHED_CTRL_PLANE_CLS()
            except Exception:
                pass
    return _FallbackNexterControlPlane(coordinator, planner, crdt)


class NexusLocalCloudCube:
    """Self-contained zero-trust multi-node NXC2 Local Cloud Cube."""

    def __init__(
        self,
        *,
        num_workers: int = 3,
        host: str = "127.0.0.1",
        base_port: int = 0,
        ram_per_worker_mb: float = 256.0,
        threads_per_worker: int = 2,
        vault_root: str | None = None,
        require_auth: bool = False,
        identity: Any | None = None,
        cluster_secret: str | None = None,
    ) -> None:
        self.num_workers = max(1, int(num_workers))
        self.host = host
        self.base_port = int(base_port)
        self.ram_per_worker_mb = float(ram_per_worker_mb)
        self.threads_per_worker = max(1, int(threads_per_worker))
        self._fresh_vault_root = vault_root is None
        self.vault_root = vault_root or tempfile.mkdtemp(prefix="nexus_cube_")
        os.makedirs(self.vault_root, exist_ok=True)
        self.last_startup_timings: dict[str, float] = {}
        self._prev_num_threads: int | None = None

        self.require_auth = bool(require_auth)
        node_id_cls, _, _ = load_security_types()
        if self.require_auth and not cluster_secret:
            self.cluster_secret: str | None = secrets.token_hex(32)
        else:
            self.cluster_secret = cluster_secret

        self._psk_bytes: bytes | None = (
            hashlib.sha256(self.cluster_secret.encode("utf-8")).digest()
            if self.cluster_secret
            else None
        )
        if identity is not None:
            self.identity = identity
        elif self._psk_bytes is not None:
            try:
                self.identity = node_id_cls("cube-cluster", cluster_secret=self._psk_bytes)
            except TypeError:
                self.identity = node_id_cls("cube-cluster")
        else:
            self.identity = node_id_cls("cube-cluster")

        self.crdt: Any = _make_crdt("cube-coord")
        self.workers: list[NexusWorkerServer] = []
        self.coordinator = NexusCloudCoordinator(
            node_id="cube-coord",
            identity=self.identity,
            cluster_secret=self.cluster_secret,
            require_auth=self.require_auth,
            crdt=self.crdt,
            _psk_bytes=self._psk_bytes,
        )
        self.planner = OmniPlanner()
        self.control_plane = _make_control_plane(self.coordinator, self.planner, self.crdt)
        self.started_at: float = 0.0

    async def start(self) -> dict[str, Any]:
        t_start = time.perf_counter()
        self.started_at = time.time()
        if self._prev_num_threads is None and native_available:
            self._prev_num_threads = int(get_num_threads())

        t0 = time.perf_counter()

        def _build_worker(i: int) -> NexusWorkerServer:
            port = (self.base_port + i) if self.base_port > 0 else 0
            wdir = os.path.join(self.vault_root, f"node-{i}")
            is_fresh = self._fresh_vault_root or (not os.path.exists(wdir))
            return NexusWorkerServer(
                host=self.host,
                port=port,
                node_id=f"nx-node-{i}",
                ram_budget_mb=self.ram_per_worker_mb,
                vault_dir=wdir,
                threads=self.threads_per_worker,
                require_auth=self.require_auth,
                cluster_secret=self.cluster_secret,
                _psk_bytes=self._psk_bytes,
                fresh_dir=is_fresh,
            )

        new_workers = [_build_worker(i) for i in range(self.num_workers)]
        t_build = time.perf_counter()

        # Lazy SHM slabs & lazy write-behind threads eliminate eager OS allocations on startup.
        await asyncio.gather(*(srv.start(eager_disk_threads=False) for srv in new_workers))
        self.workers.extend(new_workers)
        t_listen = time.perf_counter()

        await asyncio.gather(
            *(self.coordinator.add_peer(srv.node_id, self.host, srv.port) for srv in new_workers)
        )
        t_conn = time.perf_counter()

        # Skip redundant ping/telemetry/CRDT RPCs when handshake already piggybacked & matched expected digest.
        alive_peers = [p for p in self.coordinator.peers.values() if p.alive]
        need_ping = any(not p.last_caps for p in alive_peers)
        need_tel = any(not p.last_telemetry for p in alive_peers)
        need_crdt = any(
            (not p.last_crdt_digest)
            or (
                p.expected_crdt_digest
                and p.last_crdt_digest != p.expected_crdt_digest
            )
            for p in alive_peers
        )
        post_tasks: list[Any] = []
        if need_crdt:
            post_tasks.append(self.coordinator.sync_crdt_all(push_first=True))
        if need_ping:
            post_tasks.append(self.coordinator.ping_all())
        if need_tel:
            post_tasks.append(self.coordinator.fetch_peer_telemetry())
        if post_tasks:
            await asyncio.gather(*post_tasks)
        t_post = time.perf_counter()

        snap = self.snapshot(include_planner=False)
        t_snap = time.perf_counter()
        self.last_startup_timings = {
            "build_workers": round((t_build - t0) * 1000.0, 3),
            "listen_start": round((t_listen - t_build) * 1000.0, 3),
            "connect_auth": round((t_conn - t_listen) * 1000.0, 3),
            "post_sync": round((t_post - t_conn) * 1000.0, 3),
            "snapshot": round((t_snap - t_post) * 1000.0, 3),
            "total": round((t_snap - t_start) * 1000.0, 3),
        }
        return snap

    async def sync_crdt(self) -> dict[str, Any]:
        return await self.coordinator.sync_crdt_all()

    def pooled_nexter_unit(self) -> dict[str, Any]:
        return self.coordinator.pooled_nexter_unit()

    async def kill_worker(self, node_id: str) -> bool:
        """Stop one worker and abort client sockets immediately for deterministic EOF failover."""
        for srv in self.workers:
            if srv.node_id == node_id:
                await srv.stop()
                if node_id in self.coordinator.peers:
                    self.coordinator.peers[node_id].alive = False
                _crdt_upsert_peer_safe(self.crdt, node_id, {"node_id": node_id, "alive": False})
                return True
        return False

    def snapshot(self, *, include_planner: bool = True) -> dict[str, Any]:
        alive_count = sum(1 for p in self.coordinator.peers.values() if p.alive)
        pooled_ram_mb = alive_count * self.ram_per_worker_mb
        pooled_threads = alive_count * self.threads_per_worker
        planner_info: dict[str, Any] = {}
        if include_planner:
            hw = HardwareProfile(
                tier_id="local_cube",
                vram_gib=0.0,
                ram_gib=pooled_ram_mb / 1024.0,
            )
            lp = solve_tier_lp(model_gib=32.0, vram_gib=12.0, ram_gib=32.0, hardware=hw)
            sig = sigma_nx_phase(nodes=max(1, alive_count), link="10G_ETH", ai_flop_per_byte=64.0)
            th = thermal_coupled_guard(regime="high_flux_coldplate", v_dd_v=0.45)
            planner_info = {
                "lp_32gib_model": lp.to_dict(),
                "sigma_nx_10g": sig.to_dict(),
                "thermal_coldplate": th.to_dict(),
                "sample_plan": self.planner.plan(ModelProfile(total_params_b=7.0, bpw=12.0), hardware=hw),
            }

        peers_out: list[dict[str, Any]] = []
        for nid, p in sorted(self.coordinator.peers.items()):
            vt = p.last_caps.get("vault", p.last_telemetry.get("vault", {}))
            peers_out.append(
                {
                    "node_id": nid,
                    "host": p.host,
                    "port": p.port,
                    "alive": p.alive,
                    "authenticated": p.authenticated,
                    "rtt_ms": round(p.last_rtt_ms, 3),
                    "ops": p.last_caps.get("ops", 0),
                    "shards_count": p.last_caps.get("shards_count", 0),
                    "native_lib": bool(p.last_caps.get("native_lib", False)),
                    "isa": p.last_caps.get("isa", "unknown"),
                    "vault_bytes_saved": vt.get("vault_bytes_saved", 0),
                    "vault_cold_bpw": vt.get("vault_cold_bpw", 0.0),
                    "entropy_bypass_count": vt.get("entropy_bypass_count", 0),
                }
            )

        cp_snap = self.control_plane.snapshot() if hasattr(self.control_plane, "snapshot") else {}

        return {
            "cloud_name": f"NEXUS v{__version__} {CODENAME} Local Cloud Cube",
            "version": __version__,
            "protocol": "NXC2",
            "require_auth": self.require_auth,
            "uptime_s": round(max(0.0, time.time() - self.started_at), 2) if self.started_at else 0.0,
            "alive_nodes": alive_count,
            "total_nodes": len(self.coordinator.peers),
            "pooled_ram_mb": round(pooled_ram_mb, 2),
            "pooled_threads": pooled_threads,
            "crdt_digest": _crdt_digest_safe(self.crdt),
            "crdt_entries": len(_crdt_snapshot_safe(self.crdt)),
            "pooled_nexter_unit": self.pooled_nexter_unit(),
            "nexter_control_plane": cp_snap,
            "wire_stats": self.coordinator.wire_stats(),
            "planner": planner_info,
            "canonical_links": {k: v.to_dict() for k, v in CANONICAL_LINKS.items()},
            "peers": peers_out,
        }

    async def stop(self) -> None:
        try:
            await self.coordinator.close()
            for srv in self.workers:
                try:
                    await srv.stop()
                except Exception:
                    pass
            self.workers.clear()
        finally:
            if self._prev_num_threads is not None and self._prev_num_threads > 0:
                prev_nt = int(self._prev_num_threads)
                self._prev_num_threads = None
                if native_available:
                    set_num_threads(prev_nt)
                _worker_mod._LAST_NUM_THREADS = prev_nt


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>NEXUS v__NEXUS_VER__ __NEXUS_CODENAME__ Local Cloud Cube</title>
<style>
  :root { --bg:#080c14; --card:#101827; --border:#1f2d45; --acc:#38bdf8; --ok:#34d399; --warn:#fbbf24; --txt:#e2e8f0; --mut:#94a3b8; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--txt); padding:24px; }
  .wrap { max-width:1160px; margin:0 auto; }
  h1 { margin:0 0 6px; font-size:24px; color:#fff; }
  .sub { color:var(--mut); font-size:13px; margin-bottom:20px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin-bottom:18px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; }
  .k { font-size:11px; color:var(--mut); text-transform:uppercase; letter-spacing:0.05em; }
  .v { font-size:20px; font-weight:700; margin-top:6px; color:var(--acc); }
  .ok { color:var(--ok); }
  .warn { color:var(--warn); }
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
  <h1>NEXUS v__NEXUS_VER__ __NEXUS_CODENAME__ &middot; Zero-Trust Cloud Cube</h1>
  <div class="sub">NXC2 Signed Mesh &middot; CRDT Digest Gossip &middot; NXAR Vault &middot; Po2C Routing &middot; R=2 Failover</div>
  <div class="grid">
    <div class="card"><div class="k">Alive Nodes</div><div class="v ok" id="nodes">-</div></div>
    <div class="card"><div class="k">Auth Mode</div><div class="v" id="auth">-</div></div>
    <div class="card"><div class="k">Pooled RAM</div><div class="v" id="ram">-</div></div>
    <div class="card"><div class="k">Infer Wire Red.</div><div class="v ok" id="wred">-</div></div>
    <div class="card"><div class="k">Upload / Infer KB</div><div class="v" id="wsplit">-</div></div>
    <div class="card"><div class="k">CRDT Digest</div><div class="v warn" id="crdt" style="font-size:13px;word-break:break-all">-</div></div>
  </div>
  <div class="card" style="margin-bottom:16px">
    <div class="k" style="margin-bottom:8px">Cluster Mesh Nodes</div>
    <table>
      <thead><tr><th>Node ID</th><th>Endpoint</th><th>Status</th><th>Auth</th><th>RTT (ms)</th><th>Shards</th><th>Vault Saved (B)</th><th>Cold BPW</th><th>ISA</th></tr></thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>
  <div class="card">
    <div class="k" style="margin-bottom:8px">Nexter Control Plane &amp; OmniPlanner</div>
    <pre id="planner">loading...</pre>
  </div>
</div>
<script>
async function refresh() {
  try {
    const r = await fetch('/api/status');
    const j = await r.json();
    document.getElementById('nodes').textContent = `${j.alive_nodes} / ${j.total_nodes}`;
    document.getElementById('auth').textContent = j.require_auth ? 'ZERO-TRUST' : 'LOCAL';
    document.getElementById('ram').textContent = `${j.pooled_ram_mb.toFixed(0)} MiB`;
    document.getElementById('wred').textContent = `${j.wire_stats.infer_wire_reduction_x}x`;
    document.getElementById('wsplit').textContent = `${j.wire_stats.upload_wire_kb} / ${j.wire_stats.infer_wire_kb}`;
    document.getElementById('crdt').textContent = (j.crdt_digest || '').slice(0, 16);
    document.getElementById('tbody').innerHTML = j.peers.map(p => `<tr>
      <td>${p.node_id}</td>
      <td>${p.host}:${p.port}</td>
      <td><span class="pill ${p.alive ? '' : 'dead'}">${p.alive ? 'ONLINE' : 'OFFLINE'}</span></td>
      <td>${p.authenticated ? 'SIGNED' : 'OPEN'}</td>
      <td>${p.rtt_ms}</td>
      <td>${p.shards_count}</td>
      <td>${p.vault_bytes_saved}</td>
      <td>${p.vault_cold_bpw}</td>
      <td>${p.isa}</td>
    </tr>`).join('');
    document.getElementById('planner').textContent = JSON.stringify({nexter: j.pooled_nexter_unit, planner: j.planner}, null, 2);
  } catch (e) {}
}
setInterval(refresh, 1500);
refresh();
</script>
</body>
</html>
""".replace("__NEXUS_VER__", __version__).replace("__NEXUS_CODENAME__", CODENAME)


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
