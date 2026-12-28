# Model Workload Runtime Extrapolation

Status: estimate only. The numbers below are not a substitute for replaying the
same 1,756-kernel trace in both simulators.

The measured NVArchSim anchor is the fixed GPT-2 124M BF16 validation forward
on an RTX 4090: 196 kernel launches and 391.85 seconds of simulator wall time.
The simulator run time inside its report is 390.792246 seconds. The wall time
is used for the estimates because the Accel-Sim figures are end-to-end replay
times.

The Accel-Sim measurements supplied for comparison are:

| Workload | Accel-Sim kernels | Accel-Sim time |
|---|---:|---:|
| Full truth replay | 1,756 | 19,688.99 s |
| Representative subset | 18 | 633.2 s |
| Full genT=64 inference | not measured | 28.9 h (extrapolated) |

## Method

The fixed per-kernel NVArchSim estimate is:

```text
391.85 s / 196 kernels = 1.999234694 s per kernel
T_nvarchsim_estimate(N) = N * 1.999234694 s
speedup = T_accel_sim / T_nvarchsim_estimate
```

This is a kernel-count linear model. It does not use workload MAPE, cycle
residuals, or any fitted simulator parameter.

## Comparison

| Comparison | Accel-Sim time | NVArchSim estimate | Estimated speedup | Estimated time reduction |
|---|---:|---:|---:|---:|
| 18 representative kernels | 633.2 s | 35.99 s | 17.60x | 94.32% |
| 1,756-kernel truth replay | 19,688.99 s | 3,510.66 s (58 m 30.66 s) | 5.61x | 82.17% |
| genT=64, using the same 5.284x scale as Accel-Sim | 28.9 h | 5.15 h | 5.61x | 82.17% |

For the full truth replay estimate, the nominal time reduction is 16,178.33 s,
or 4 h 29 m 57.33 s. For genT=64, both sides use the supplied Accel-Sim
extrapolation factor, so the 5.61x ratio is also an extrapolation.

The 5.61x and 17.60x values must not be presented as same-trace measured
speedups. Kernel composition, memory contention, synchronization, and launch
overhead are not uniform per kernel. A defensible measured speedup requires
collecting the 1,756-kernel NVArchSim trace and replaying it with the same
launch ordering and hardware reference data.

ResNet-20 has a measured NVArchSim wall time of 15.97 seconds over 49 launches,
but no Accel-Sim baseline is available, so its speedup is not estimated here.
