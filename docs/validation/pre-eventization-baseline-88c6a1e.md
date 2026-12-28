# Pre-eventization full-GPU baseline

Status: complete for the eight workloads pinned in
`config/accel_sim_workloads.json`.

This is the behavior baseline required by [the design notes](../architecture/nvas-ref.md) before the next
event-driven execution change.

```
host                 ada-01.example (`ada-01`)
gpu                  NVIDIA GeForce RTX 4090, compute capability 8.9
driver / CUDA        565.57.01 / 12.6
simulator commit     88c6a1e92d9109a6ba720fd9640fc2c6d5ebd002
simulator bytes      1140920
campaign             campaign-dc37f80-v3-20260821
campaign commit      dc37f804c65f5f7e215837ad748ae43aa2f11a90
gpu-app commit       1d6922b811d98d4e5907d041edf647cd9d94ce5c
result root          $HOME/nvarchsim-cache-results-20260823/
                     nvas-ref/pre-eventization-88c6a1e
```

The replay identity records `?? nvas-ref.md`: that was the only worktree status
entry and is this documentation file, not simulator source or configuration.
The binary was built before the file was added. Hardware lanes and producer-v3
traces were reused unchanged; no hardware measurement was recollected.

| Workload | Status | Kernels | HW cycles | Sim cycles | Total err % | MAPE % | Wall s | Rows/s | RSS MiB | Trace MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rodinia-bfs | ok | 16 | 108137 | 114324 | 5.72 | 5.66 | 0.45 | 355524 | 66.11 | 0.37 |
| rodinia-hotspot | ok | 7 | 90314 | 84419 | -6.53 | 6.33 | 2.83 | 399734 | 130.83 | 0.29 |
| rodinia-lud | ok | 10 | 196200 | 200985 | 2.44 | 4.20 | 0.16 | 249600 | 62.10 | 0.21 |
| rodinia-nw | ok | 15 | 136737 | 130387 | -4.64 | 4.57 | 0.17 | 248353 | 60.67 | 0.19 |
| rodinia-pathfinder | ok | 4 | 25842 | 26113 | 1.05 | 6.36 | 0.10 | 281960 | 59.96 | 0.02 |
| parboil-sgemm | ok | 1 | 288033 | 250386 | -13.07 | 13.07 | 98.51 | 507493 | 10972.62 | 0.16 |
| parboil-spmv | ok | 50 | 1366042 | 1379559 | 0.99 | 1.24 | 447.08 | 143188 | 9173.25 | 138.49 |
| parboil-stencil | ok | 100 | 3148599 | 2976889 | -5.45 | 6.51 | 180.07 | 363174 | 8883.14 | 1.51 |

Every row has status `ok`; all simulator reports exist and the report generator
accepted simulator fault, launch count, CTA completion, shared-conflict and
tensor-support checks. Post-change behavior comparison uses the complete report
files under the result root, not only this rounded table.

This baseline supersedes older simulator-cycle tables for behavior-preserving
changes based on `88c6a1e`. It does not supersede their historical hardware or
architecture evidence.
