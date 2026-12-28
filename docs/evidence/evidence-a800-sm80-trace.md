# A800 sm_80 trace baseline

Status: measured on `a800` (`ampere.example`), device 0, on
2026-08-28. The device was an NVIDIA A800-SXM4-80GB with compute capability
8.0. CUDA 12.8.93 built both the workload and the NVBit 1.8 tool.

This campaign was sampled after the sm_80 target contract was added. No RTX
4090 container or hardware result was used as an input.

## Device query

`microbench/device_properties_probe.cu` reported:

```text
sm_count                             108
warp_size                             32
max_threads_per_block               1024
max_threads_per_sm                  2048
max_warps_per_sm                      64
max_ctas_per_sm                       32
registers_per_sm                   65536
shared_memory_per_sm_bytes        167936
shared_memory_per_block_optin     166912
reserved_shared_memory_per_block    1024
l2_bytes                         41943040
memory_bus_width_bits               5120
sm_clock_khz                     1410000
```

These observations are the device-query inputs of `config/target_a800.txt`.
Fields not exposed by the query remain explicitly `paper-quoted` or `assumed`.

## Fresh trace

The GEMM corpus was executed as one CTA and one launch with a newly built
multi-architecture injection tool. The loaded cubin reported `EF_CUDA_SM=80`,
which mapped to container target 2. The tracer wrote an indexed v2 container:

```text
file bytes                           31751
dynamic warp instructions            5453
lane addresses                      46179
warps                                  32
launch events                           2
memcpy events                           5
bytes per dynamic instruction        5.82
```

An independently linked `nvas-size` opened that container with
`config/trace_reader_sm80.txt`, inverted the selected v2 stages, validated the
static table and raw control-word round trips, and drained all 5,453 dynamic
instructions. Its diagnostic was `none`.

The measured sm_80 GEMM region contained 96 instructions between the two
`clock64()` reads. That count is sampled from the sm_80 SASS and does not borrow
the sm_89 listing.

## Fresh conformance corpus

A second A800 sampling run traced `irregular`, one-CTA `gemm`, `vector_add`,
`divergent`, and `spinloop`. Each process produced v1, null-stage v2, and the
shipped v2 stage selection from the same captured stream. All five points
traced successfully and all nine formed pairs conformed. The spinloop carried
six operand events, so its v1/v2 pair was intentionally not formed; its
v2-null/v2-full pair conformed.

```text
points                              5
points that could not be traced     0
formed pairs                        9
conforming pairs                    9
```

## Control layout boundary

The sm_80 producer verifies reserved bits, barrier domains, and the complete
20-bit control-region round trip on every static instruction before encoding.
The reader reconstructs and checks the same fields through its independent
decoder. This run establishes the shared Ampere/Ada control layout over the
static instructions reached by this CUDA 12.8 GEMM image. It does not claim an
exhaustive opcode set; an unknown opcode or a non-round-tripping word remains a
named instrumentation failure.
