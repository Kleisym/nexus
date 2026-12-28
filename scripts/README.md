# Optional NEXUS Scripts

## `resource_limiter.py` — OS & Runtime Resource Governor

Standalone, stdlib-only helper script that lets you cap how much **CPU**, **RAM**,
**GPU/VRAM**, and **KV cache memory** a model run (NEXUS, `disk_context`, PyTorch,
or any external CLI engine) is allowed to consume.

- **Windows:** Attaches a real Win32 **Job Object** (`CpuRateControl` hard cap,
  process affinity mask, priority class, `KILL_ON_JOB_CLOSE`, and opt-in commit
  limit via `--hard-ram-cap`).
- **Linux / macOS / Android:** Applies Linux cgroups v2 (where writable), macOS
  `taskpolicy`/`vm_stat` awareness, `os.sched_setaffinity` (where supported),
  `os.nice`, and opt-in `RLIMIT_AS` (`--hard-ram-cap`). Includes
  `MultiModelBudgetPlan` for partitioning CPU/RAM/VRAM across concurrent model
  slots in `NexusModelPool`.
- **All platforms:** Exports matching `NEXUS_CLOUD_ENDPOINTS`, `NEXUS_CPU_THREADS`,
  `NEXUS_CORE_POLICY` (`auto`|`big_only`|`all`), `NEXUS_RAM_MB`, `NEXUS_VRAM_MB`,
  `NEXUS_GPU_MODE`, `NEXUS_GPU_SPLIT`, `NEXUS_DISK_CONTEXT`,
  `NEXUS_DISK_CONTEXT_RAM_PAGES`, `NEXUS_DISK_CONTEXT_DIR`,
  `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
  `TORCH_NUM_THREADS`, `LLAMA_ARG_THREADS`, and clears GPU visibility env vars
  in `--gpu-mode cpu`. As of **NEXUS v35.0 QUASAR**, `nexus.native_ffi`,
  `nexus.mobile_sparse`, `nexus.accelerate`, and `nexus.engine` automatically
  honor these env vars (including heterogeneous big.LITTLE core affinity via
  `nexus_set_core_policy`) when explicit arguments are omitted.

> RAM hard caps (`--hard-ram-cap`) are opt-in so OpenCL/GPU drivers that reserve
> large virtual address ranges are not terminated unexpectedly.

### Built-in Presets

| Preset | CPU Cores / Rate | Priority | RAM Budget | GPU / VRAM | Zero-RAM KV |
|---|---|---|---|---|---|
| `ultra_low` | 25% / 25% hard cap | `low` | `min(2 GiB, 25% host)` | CPU-only | Yes (`0` RAM pages) |
| `background` | 35% / 35% hard cap | `below_normal` | `min(4 GiB, 33% host)` | `split=30`, `2048 MiB` | Yes (`0` RAM pages) |
| `gaming_safe` | 40% / 45% hard cap | `below_normal` | `min(6 GiB, 50% host)` | `split=40`, `3072 MiB` | Yes (`0` RAM pages) |
| `balanced` | 70% | `normal` | `50% host` | `split=auto`, `70% VRAM` | No |
| `max` | 100% | `normal` | Unrestricted | `auto` | No |

### Quickstart

```powershell
# Inspect host CPU/RAM and resolved presets
python scripts/resource_limiter.py inspect
python scripts/resource_limiter.py presets

# Print PowerShell / Bash / JSON env vars (optional OmniPlanner placement hint)
python scripts/resource_limiter.py env --preset gaming_safe --shell powershell
python scripts/resource_limiter.py env --preset background --shell bash --params-b 14
python scripts/resource_limiter.py env --cpu-threads 4 --vram-mb 2048 --ram-gb 4 --zero-ram-kv --shell json

# Run any model server or script under enforced OS + env limits
python scripts/resource_limiter.py run --preset gaming_safe -- python -m nexus serve --model ./model.gguf
python scripts/resource_limiter.py run --cpu-pct 40 --cpu-rate-pct 40 --pin-cores --core-policy big_only --priority below_normal --ram-gb 4 --gpu-mode cpu -- python my_infer.py

# Verify structs, presets, URI formatting, core policy, multi-model budgets & child Job Object execution (11/11 checks)
python scripts/resource_limiter.py self-test
```

### Python API

```python
from scripts.resource_limiter import ResourceBudget, apply_budget, run_limited

report = apply_budget(
    ResourceBudget(
        cpu_pct=40,
        cpu_rate_pct=45,
        pin_cores=True,
        priority="below_normal",
        core_policy="auto",
        ram_mb=4096,
        gpu_mode="split",
        vram_mb=3072,
        gpu_split="40",
        zero_ram_kv=True,
    )
)
print(report["cloud_endpoints"])
print(report["disk_context_kwargs"])
```
