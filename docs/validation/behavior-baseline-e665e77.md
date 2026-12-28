# Full-GPU behavior baseline at e665e77

Status: complete for the eight workloads pinned in
`config/accel_sim_workloads.json`.

This baseline was recorded after repairing the model test fixture's trace
target. The repair does not enter the simulator binary. The hardware, Nsys/NCU
records, and producer-v3 traces were reused from the fixed
`campaign-dc37f80-v3-20260821` campaign; no GPU workload or trace collection
was run.

```text
host                 ada-01.example (`ada-01`)
gpu                  NVIDIA GeForce RTX 4090, compute capability 8.9
driver / CUDA        565.57.01 / 12.6
simulator HEAD       e665e77987f52192ec864deb777d504d57ed0b6d
simulator bytes      1270904
campaign commit      dc37f804c65f5f7e215837ad748ae43aa2f11a90
gpu-app commit       1d6922b811d98d4e5907d041edf647cd9d94ce5c
result root          $HOME/nvarchsim-cache-results-20260825/
                     p0-e665e77-fixture
```

The remote `cuda-build` lane built both required NVBit targets and passed all
54 portable tests. The replay identity records the two P0 source changes
and the detached runner's `p0-eight-workloads.log`; the log was output from the
runner and was not an input to the simulator.

| Workload | Status | Kernels | Sim cycles | Wall s | Rows/s | RSS MiB | Trace MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| rodinia-bfs | ok | 16 | 114324 | 0.44 | 363605 | 67.66 | 0.37 |
| rodinia-hotspot | ok | 7 | 84419 | 2.48 | 456148 | 132.58 | 0.29 |
| rodinia-lud | ok | 10 | 200985 | 0.19 | 210189 | 63.59 | 0.21 |
| rodinia-nw | ok | 15 | 130387 | 0.18 | 234556 | 62.00 | 0.19 |
| rodinia-pathfinder | ok | 4 | 26113 | 0.13 | 216892 | 61.36 | 0.02 |
| parboil-sgemm | ok | 1 | 250386 | 161.45 | 309651 | 10972.65 | 0.16 |
| parboil-spmv | ok | 50 | 1379559 | 423.69 | 151093 | 9173.30 | 138.49 |
| parboil-stencil | ok | 100 | 2976889 | 206.47 | 316738 | 8883.29 | 1.51 |

Every row has status `ok`. The report generator accepted simulator fault,
launch count, CTA completion, shared-conflict, and tensor-support checks. The
eight simulated-cycle totals also equal the earlier `88c6a1e` table row for
row, but later optimization work uses the complete reports under this result
root as its behavior oracle.
