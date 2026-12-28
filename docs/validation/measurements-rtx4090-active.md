# Ground-truth measurements on NVIDIA GeForce RTX 4090

Produced by microbench/main.cu. Every value is a clock64() difference taken inside the kernel around
the region whose SASS is printed with it, with exactly one CTA resident on the SM, asserted from
inside the kernel through %smid rather than inferred from the launch. One row below is one manifest
in microbench/rows, and the manifests are the acceptance set of spec-07 section 4.

Two rows of that set are deferred and this harness does not measure them. L1 and L2 capacity
would have measured the working-set size at which each level stops holding the set, and DRAM
bandwidth would have measured the rate the memory system sustains once neither level does.
Both need a sweep over a working set larger than an SM's own structures rather than a region
between two clock reads on one resident CTA, so they are named here and not silently absent.

## Environment

```
host                ada-02.example
gpu                 NVIDIA GeForce RTX 4090
compute capability  8.9
driver              610.57.04
cuda toolkit        12.6
nvcc command line   $HOME/.local/cuda-12.6.3/bin/nvcc -std=c++17 -O3 -DNDEBUG -gencode arch=compute_80,code=sm_80 -gencode arch=compute_89,code=sm_89 -c <source>
sass architecture   sm_89
clock behaviour     not locked: nvidia-smi refused (The current user does not have permission to change clocks for GPU 00000000:01:00.0.
Terminating early due to previous errors.)
recorded at         2026-08-26T23:08:55
```

## Measurements

Every value below is the difference of two in-kernel clock64() reads, divided by the
number of operations the kernel counted between them. The dispersion is the maximum
minus the minimum over the repetitions that survived the clock tolerance; repetitions
the clock moved through are discarded rather than averaged, and their count is here.

### execution-pipe latency -- FFMA dependent chain

```
kernel              alu_latency_ffma
mechanism           a warp with one dependent chain and nothing else to issue starts its next instruction only when the previous one has written back, so the interval between two instructions of the same class is that class's issue-to-write-back latency
owning spec         spec-04 section 8
measured            cycles per instruction issued by one warp with a full dependence on the instruction before it = 4.141, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per instruction issued by one warp with a full dependence on the instruction before it = 4 [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            67842.0000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              69 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  MOV R8, RZ ;
/*0160*/  MOV R17, R5 ;
/*0170*/  FFMA R7, R5, R17, R6 ;
/*0180*/  IADD3 R8, R8, 0x1, RZ ;
/*0190*/  FFMA R7, R5, R7, R6 ;
/*01a0*/  ISETP.NE.AND P1, PT, R8, 0x100, PT ;
/*01b0*/  FFMA R7, R5, R7, R6 ;
/*01c0*/  FFMA R7, R5, R7, R6 ;
/*01d0*/  FFMA R7, R5, R7, R6 ;
/*01e0*/  FFMA R7, R5, R7, R6 ;
/*01f0*/  FFMA R7, R5, R7, R6 ;
/*0200*/  FFMA R7, R5, R7, R6 ;
/*0210*/  FFMA R7, R5, R7, R6 ;
/*0220*/  FFMA R7, R5, R7, R6 ;
/*0230*/  FFMA R7, R5, R7, R6 ;
/*0240*/  FFMA R7, R5, R7, R6 ;
/*0250*/  FFMA R7, R5, R7, R6 ;
/*0260*/  FFMA R7, R5, R7, R6 ;
/*0270*/  FFMA R7, R5, R7, R6 ;
/*0280*/  FFMA R7, R5, R7, R6 ;
/*0290*/  FFMA R7, R5, R7, R6 ;
/*02a0*/  FFMA R7, R5, R7, R6 ;
/*02b0*/  FFMA R7, R5, R7, R6 ;
/*02c0*/  FFMA R7, R5, R7, R6 ;
/*02d0*/  FFMA R7, R5, R7, R6 ;
/*02e0*/  FFMA R7, R5, R7, R6 ;
/*02f0*/  FFMA R7, R5, R7, R6 ;
/*0300*/  FFMA R7, R5, R7, R6 ;
/*0310*/  FFMA R7, R5, R7, R6 ;
/*0320*/  FFMA R7, R5, R7, R6 ;
/*0330*/  FFMA R7, R5, R7, R6 ;
/*0340*/  FFMA R7, R5, R7, R6 ;
/*0350*/  FFMA R7, R5, R7, R6 ;
/*0360*/  FFMA R7, R5, R7, R6 ;
/*0370*/  FFMA R7, R5, R7, R6 ;
/*0380*/  FFMA R7, R5, R7, R6 ;
/*0390*/  FFMA R7, R5, R7, R6 ;
/*03a0*/  FFMA R7, R5, R7, R6 ;
/*03b0*/  FFMA R7, R5, R7, R6 ;
/*03c0*/  FFMA R7, R5, R7, R6 ;
/*03d0*/  FFMA R7, R5, R7, R6 ;
/*03e0*/  FFMA R7, R5, R7, R6 ;
/*03f0*/  FFMA R7, R5, R7, R6 ;
/*0400*/  FFMA R7, R5, R7, R6 ;
/*0410*/  FFMA R7, R5, R7, R6 ;
/*0420*/  FFMA R7, R5, R7, R6 ;
/*0430*/  FFMA R7, R5, R7, R6 ;
/*0440*/  FFMA R7, R5, R7, R6 ;
/*0450*/  FFMA R7, R5, R7, R6 ;
/*0460*/  FFMA R7, R5, R7, R6 ;
/*0470*/  FFMA R7, R5, R7, R6 ;
/*0480*/  FFMA R7, R5, R7, R6 ;
/*0490*/  FFMA R7, R5, R7, R6 ;
/*04a0*/  FFMA R7, R5, R7, R6 ;
/*04b0*/  FFMA R7, R5, R7, R6 ;
/*04c0*/  FFMA R7, R5, R7, R6 ;
/*04d0*/  FFMA R7, R5, R7, R6 ;
/*04e0*/  FFMA R7, R5, R7, R6 ;
/*04f0*/  FFMA R7, R5, R7, R6 ;
/*0500*/  FFMA R7, R5, R7, R6 ;
/*0510*/  FFMA R7, R5, R7, R6 ;
/*0520*/  FFMA R7, R5, R7, R6 ;
/*0530*/  FFMA R7, R5, R7, R6 ;
/*0540*/  FFMA R7, R5, R7, R6 ;
/*0550*/  FFMA R7, R5, R7, R6 ;
/*0560*/  FFMA R7, R5, R7, R6 ;
/*0570*/  FFMA R7, R5, R7, R6 ;
/*0580*/  FFMA R17, R5, R7, R6 ;
/*0590*/  @P1 BRA 0x170 ;
```

### execution-pipe latency -- FADD dependent chain

```
kernel              alu_latency_fadd
mechanism           a warp with one dependent chain and nothing else to issue starts its next instruction only when the previous one has written back, so the interval between two instructions of the same class is that class's issue-to-write-back latency
owning spec         spec-04 section 8
measured            cycles per instruction issued by one warp with a full dependence on the instruction before it = 4.109, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per instruction issued by one warp with a full dependence on the instruction before it = 4 [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            67330.0000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              68 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  MOV R7, RZ ;
/*0160*/  FADD R6, R5, R6 ;
/*0170*/  IADD3 R7, R7, 0x1, RZ ;
/*0180*/  FADD R6, R5, R6 ;
/*0190*/  ISETP.NE.AND P1, PT, R7, 0x100, PT ;
/*01a0*/  FADD R6, R5, R6 ;
/*01b0*/  FADD R6, R5, R6 ;
/*01c0*/  FADD R6, R5, R6 ;
/*01d0*/  FADD R6, R5, R6 ;
/*01e0*/  FADD R6, R5, R6 ;
/*01f0*/  FADD R6, R5, R6 ;
/*0200*/  FADD R6, R5, R6 ;
/*0210*/  FADD R6, R5, R6 ;
/*0220*/  FADD R6, R5, R6 ;
/*0230*/  FADD R6, R5, R6 ;
/*0240*/  FADD R6, R5, R6 ;
/*0250*/  FADD R6, R5, R6 ;
/*0260*/  FADD R6, R5, R6 ;
/*0270*/  FADD R6, R5, R6 ;
/*0280*/  FADD R6, R5, R6 ;
/*0290*/  FADD R6, R5, R6 ;
/*02a0*/  FADD R6, R5, R6 ;
/*02b0*/  FADD R6, R5, R6 ;
/*02c0*/  FADD R6, R5, R6 ;
/*02d0*/  FADD R6, R5, R6 ;
/*02e0*/  FADD R6, R5, R6 ;
/*02f0*/  FADD R6, R5, R6 ;
/*0300*/  FADD R6, R5, R6 ;
/*0310*/  FADD R6, R5, R6 ;
/*0320*/  FADD R6, R5, R6 ;
/*0330*/  FADD R6, R5, R6 ;
/*0340*/  FADD R6, R5, R6 ;
/*0350*/  FADD R6, R5, R6 ;
/*0360*/  FADD R6, R5, R6 ;
/*0370*/  FADD R6, R5, R6 ;
/*0380*/  FADD R6, R5, R6 ;
/*0390*/  FADD R6, R5, R6 ;
/*03a0*/  FADD R6, R5, R6 ;
/*03b0*/  FADD R6, R5, R6 ;
/*03c0*/  FADD R6, R5, R6 ;
/*03d0*/  FADD R6, R5, R6 ;
/*03e0*/  FADD R6, R5, R6 ;
/*03f0*/  FADD R6, R5, R6 ;
/*0400*/  FADD R6, R5, R6 ;
/*0410*/  FADD R6, R5, R6 ;
/*0420*/  FADD R6, R5, R6 ;
/*0430*/  FADD R6, R5, R6 ;
/*0440*/  FADD R6, R5, R6 ;
/*0450*/  FADD R6, R5, R6 ;
/*0460*/  FADD R6, R5, R6 ;
/*0470*/  FADD R6, R5, R6 ;
/*0480*/  FADD R6, R5, R6 ;
/*0490*/  FADD R6, R5, R6 ;
/*04a0*/  FADD R6, R5, R6 ;
/*04b0*/  FADD R6, R5, R6 ;
/*04c0*/  FADD R6, R5, R6 ;
/*04d0*/  FADD R6, R5, R6 ;
/*04e0*/  FADD R6, R5, R6 ;
/*04f0*/  FADD R6, R5, R6 ;
/*0500*/  FADD R6, R5, R6 ;
/*0510*/  FADD R6, R5, R6 ;
/*0520*/  FADD R6, R5, R6 ;
/*0530*/  FADD R6, R5, R6 ;
/*0540*/  FADD R6, R5, R6 ;
/*0550*/  FADD R6, R5, R6 ;
/*0560*/  FADD R6, R5, R6 ;
/*0570*/  FADD R6, R5, R6 ;
/*0580*/  @P1 BRA 0x160 ;
```

### execution-pipe latency -- half add chain, HADD2 alternating with HFMA2.MMA

```
kernel              alu_latency_hadd2
mechanism           a warp with one dependent chain and nothing else to issue starts its next instruction only when the previous one has written back, so the interval between two instructions of the same class is that class's issue-to-write-back latency
owning spec         spec-04 section 8
measured            cycles per instruction issued by one warp with a full dependence on the instruction before it = 4.109, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per instruction issued by one warp with a full dependence on the instruction before it = 5 [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            67330.0000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              68 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  IMAD.MOV.U32 R6, RZ, RZ, RZ ;
/*0160*/  HADD2 R10, R10, R5 ;
/*0170*/  IADD3 R6, R6, 0x1, RZ ;
/*0180*/  HADD2 R10, R10, R5 ;
/*0190*/  ISETP.NE.AND P1, PT, R6, 0x100, PT ;
/*01a0*/  HADD2 R10, R10, R5 ;
/*01b0*/  HADD2 R10, R10, R5 ;
/*01c0*/  HADD2 R10, R10, R5 ;
/*01d0*/  HADD2 R10, R10, R5 ;
/*01e0*/  HADD2 R10, R10, R5 ;
/*01f0*/  HADD2 R10, R10, R5 ;
/*0200*/  HADD2 R10, R10, R5 ;
/*0210*/  HADD2 R10, R10, R5 ;
/*0220*/  HADD2 R10, R10, R5 ;
/*0230*/  HADD2 R10, R10, R5 ;
/*0240*/  HADD2 R10, R10, R5 ;
/*0250*/  HADD2 R10, R10, R5 ;
/*0260*/  HADD2 R10, R10, R5 ;
/*0270*/  HADD2 R10, R10, R5 ;
/*0280*/  HADD2 R10, R10, R5 ;
/*0290*/  HADD2 R10, R10, R5 ;
/*02a0*/  HADD2 R10, R10, R5 ;
/*02b0*/  HADD2 R10, R10, R5 ;
/*02c0*/  HADD2 R10, R10, R5 ;
/*02d0*/  HADD2 R10, R10, R5 ;
/*02e0*/  HADD2 R10, R10, R5 ;
/*02f0*/  HADD2 R10, R10, R5 ;
/*0300*/  HADD2 R10, R10, R5 ;
/*0310*/  HADD2 R10, R10, R5 ;
/*0320*/  HADD2 R10, R10, R5 ;
/*0330*/  HADD2 R10, R10, R5 ;
/*0340*/  HADD2 R10, R10, R5 ;
/*0350*/  HADD2 R10, R10, R5 ;
/*0360*/  HADD2 R10, R10, R5 ;
/*0370*/  HADD2 R10, R10, R5 ;
/*0380*/  HADD2 R10, R10, R5 ;
/*0390*/  HADD2 R10, R10, R5 ;
/*03a0*/  HADD2 R10, R10, R5 ;
/*03b0*/  HADD2 R10, R10, R5 ;
/*03c0*/  HADD2 R10, R10, R5 ;
/*03d0*/  HADD2 R10, R10, R5 ;
/*03e0*/  HADD2 R10, R10, R5 ;
/*03f0*/  HADD2 R10, R10, R5 ;
/*0400*/  HADD2 R10, R10, R5 ;
/*0410*/  HADD2 R10, R10, R5 ;
/*0420*/  HADD2 R10, R10, R5 ;
/*0430*/  HADD2 R10, R10, R5 ;
/*0440*/  HADD2 R10, R10, R5 ;
/*0450*/  HADD2 R10, R10, R5 ;
/*0460*/  HADD2 R10, R10, R5 ;
/*0470*/  HADD2 R10, R10, R5 ;
/*0480*/  HADD2 R10, R10, R5 ;
/*0490*/  HADD2 R10, R10, R5 ;
/*04a0*/  HADD2 R10, R10, R5 ;
/*04b0*/  HADD2 R10, R10, R5 ;
/*04c0*/  HADD2 R10, R10, R5 ;
/*04d0*/  HADD2 R10, R10, R5 ;
/*04e0*/  HADD2 R10, R10, R5 ;
/*04f0*/  HADD2 R10, R10, R5 ;
/*0500*/  HADD2 R10, R10, R5 ;
/*0510*/  HADD2 R10, R10, R5 ;
/*0520*/  HADD2 R10, R10, R5 ;
/*0530*/  HADD2 R10, R10, R5 ;
/*0540*/  HADD2 R10, R10, R5 ;
/*0550*/  HADD2 R10, R10, R5 ;
/*0560*/  HADD2 R10, R10, R5 ;
/*0570*/  HADD2 R10, R10, R5 ;
/*0580*/  @P1 BRA 0x160 ;
```

### execution-pipe latency -- IADD3 dependent chain

```
kernel              alu_latency_iadd3
mechanism           a warp with one dependent chain and nothing else to issue starts its next instruction only when the previous one has written back, so the interval between two instructions of the same class is that class's issue-to-write-back latency
owning spec         spec-04 section 8
measured            cycles per instruction issued by one warp with a full dependence on the instruction before it = 4.219, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per instruction issued by one warp with a full dependence on the instruction before it = 4 [assumed]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            34564.0000 cycles over 8192 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              37 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0140*/  IMAD.MOV.U32 R7, RZ, RZ, RZ ;
/*0150*/  IMAD.MOV.U32 R6, RZ, RZ, R5 ;
/*0160*/  IADD3 R6, R5, R6, R5.reuse ;
/*0170*/  IADD3 R7, R7, 0x1, RZ ;
/*0180*/  IADD3 R6, R5, R6, R5.reuse ;
/*0190*/  ISETP.NE.AND P1, PT, R7, 0x100, PT ;
/*01a0*/  IADD3 R6, R5, R6, R5 ;
/*01b0*/  IADD3 R6, R5, R6, R5 ;
/*01c0*/  IADD3 R6, R5, R6, R5 ;
/*01d0*/  IADD3 R6, R5, R6, R5 ;
/*01e0*/  IADD3 R6, R5, R6, R5 ;
/*01f0*/  IADD3 R6, R5, R6, R5 ;
/*0200*/  IADD3 R6, R5, R6, R5 ;
/*0210*/  IADD3 R6, R5, R6, R5 ;
/*0220*/  IADD3 R6, R5, R6, R5 ;
/*0230*/  IADD3 R6, R5, R6, R5 ;
/*0240*/  IADD3 R6, R5, R6, R5 ;
/*0250*/  IADD3 R6, R5, R6, R5 ;
/*0260*/  IADD3 R6, R5, R6, R5 ;
/*0270*/  IADD3 R6, R5, R6, R5 ;
/*0280*/  IADD3 R6, R5, R6, R5 ;
/*0290*/  IADD3 R6, R5, R6, R5 ;
/*02a0*/  IADD3 R6, R5, R6, R5 ;
/*02b0*/  IADD3 R6, R5, R6, R5 ;
/*02c0*/  IADD3 R6, R5, R6, R5 ;
/*02d0*/  IADD3 R6, R5, R6, R5 ;
/*02e0*/  IADD3 R6, R5, R6, R5 ;
/*02f0*/  IADD3 R6, R5, R6, R5 ;
/*0300*/  IADD3 R6, R5, R6, R5 ;
/*0310*/  IADD3 R6, R5, R6, R5 ;
/*0320*/  IADD3 R6, R5, R6, R5 ;
/*0330*/  IADD3 R6, R5, R6, R5 ;
/*0340*/  IADD3 R6, R5, R6, R5 ;
/*0350*/  IADD3 R6, R5, R6, R5 ;
/*0360*/  IADD3 R6, R5, R6, R5 ;
/*0370*/  IADD3 R6, R5, R6, R5 ;
/*0380*/  @P1 BRA 0x160 ;
```

### execution-pipe latency -- DADD dependent chain

```
kernel              alu_latency_dadd
mechanism           a warp with one dependent chain and nothing else to issue starts its next instruction only when the previous one has written back, so the interval between two instructions of the same class is that class's issue-to-write-back latency
owning spec         spec-04 section 8
measured            cycles per instruction issued by one warp with a full dependence on the instruction before it = 47.999, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per instruction issued by one warp with a full dependence on the instruction before it = 48 [assumed]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            786408.0000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              71 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  MOV R9, R3 ;
/*0160*/  IMAD.MOV.U32 R8, RZ, RZ, R2.reuse ;
/*0170*/  MOV R5, RZ ;
/*0180*/  IMAD.MOV.U32 R3, RZ, RZ, R2 ;
/*0190*/  DADD R8, R2, R8 ;
/*01a0*/  IADD3 R5, R5, 0x1, RZ ;
/*01b0*/  ISETP.NE.AND P1, PT, R5, 0x100, PT ;
/*01c0*/  DADD R8, R2, R8 ;
/*01d0*/  DADD R8, R2, R8 ;
/*01e0*/  DADD R8, R2, R8 ;
/*01f0*/  DADD R8, R2, R8 ;
/*0200*/  DADD R8, R2, R8 ;
/*0210*/  DADD R8, R2, R8 ;
/*0220*/  DADD R8, R2, R8 ;
/*0230*/  DADD R8, R2, R8 ;
/*0240*/  DADD R8, R2, R8 ;
/*0250*/  DADD R8, R2, R8 ;
/*0260*/  DADD R8, R2, R8 ;
/*0270*/  DADD R8, R2, R8 ;
/*0280*/  DADD R8, R2, R8 ;
/*0290*/  DADD R8, R2, R8 ;
/*02a0*/  DADD R8, R2, R8 ;
/*02b0*/  DADD R8, R2, R8 ;
/*02c0*/  DADD R8, R2, R8 ;
/*02d0*/  DADD R8, R2, R8 ;
/*02e0*/  DADD R8, R2, R8 ;
/*02f0*/  DADD R8, R2, R8 ;
/*0300*/  DADD R8, R2, R8 ;
/*0310*/  DADD R8, R2, R8 ;
/*0320*/  DADD R8, R2, R8 ;
/*0330*/  DADD R8, R2, R8 ;
/*0340*/  DADD R8, R2, R8 ;
/*0350*/  DADD R8, R2, R8 ;
/*0360*/  DADD R8, R2, R8 ;
/*0370*/  DADD R8, R2, R8 ;
/*0380*/  DADD R8, R2, R8 ;
/*0390*/  DADD R8, R2, R8 ;
/*03a0*/  DADD R8, R2, R8 ;
/*03b0*/  DADD R8, R2, R8 ;
/*03c0*/  DADD R8, R2, R8 ;
/*03d0*/  DADD R8, R2, R8 ;
/*03e0*/  DADD R8, R2, R8 ;
/*03f0*/  DADD R8, R2, R8 ;
/*0400*/  DADD R8, R2, R8 ;
/*0410*/  DADD R8, R2, R8 ;
/*0420*/  DADD R8, R2, R8 ;
/*0430*/  DADD R8, R2, R8 ;
/*0440*/  DADD R8, R2, R8 ;
/*0450*/  DADD R8, R2, R8 ;
/*0460*/  DADD R8, R2, R8 ;
/*0470*/  DADD R8, R2, R8 ;
/*0480*/  DADD R8, R2, R8 ;
/*0490*/  DADD R8, R2, R8 ;
/*04a0*/  DADD R8, R2, R8 ;
/*04b0*/  DADD R8, R2, R8 ;
/*04c0*/  DADD R8, R2, R8 ;
/*04d0*/  DADD R8, R2, R8 ;
/*04e0*/  DADD R8, R2, R8 ;
/*04f0*/  DADD R8, R2, R8 ;
/*0500*/  DADD R8, R2, R8 ;
/*0510*/  DADD R8, R2, R8 ;
/*0520*/  DADD R8, R2, R8 ;
/*0530*/  DADD R8, R2, R8 ;
/*0540*/  DADD R8, R2, R8 ;
/*0550*/  DADD R8, R2, R8 ;
/*0560*/  DADD R8, R2, R8 ;
/*0570*/  DADD R8, R2, R8 ;
/*0580*/  DADD R8, R2, R8 ;
/*0590*/  DADD R8, R2, R8 ;
/*05a0*/  DADD R8, R2, R8 ;
/*05b0*/  @P1 BRA 0x190 ;
```

### execution-pipe latency -- DFMA dependent chain

```
kernel              alu_latency_dfma
mechanism           a warp with one dependent chain and nothing else to issue starts its next instruction only when the previous one has written back, so the interval between two instructions of the same class is that class's issue-to-write-back latency
owning spec         spec-04 section 8
measured            cycles per instruction issued by one warp with a full dependence on the instruction before it = 54.000, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per instruction issued by one warp with a full dependence on the instruction before it = 48 [assumed]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            884742.0000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              70 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0170*/  IMAD.MOV.U32 R5, RZ, RZ, RZ ;
/*0180*/  MOV R10, R2 ;
/*0190*/  IMAD.MOV.U32 R11, RZ, RZ, R3 ;
/*01a0*/  DFMA R10, R2, R10, R8 ;
/*01b0*/  IADD3 R5, R5, 0x1, RZ ;
/*01c0*/  ISETP.NE.AND P1, PT, R5, 0x100, PT ;
/*01d0*/  DFMA R10, R2, R10, R8 ;
/*01e0*/  DFMA R10, R2, R10, R8 ;
/*01f0*/  DFMA R10, R2, R10, R8 ;
/*0200*/  DFMA R10, R2, R10, R8 ;
/*0210*/  DFMA R10, R2, R10, R8 ;
/*0220*/  DFMA R10, R2, R10, R8 ;
/*0230*/  DFMA R10, R2, R10, R8 ;
/*0240*/  DFMA R10, R2, R10, R8 ;
/*0250*/  DFMA R10, R2, R10, R8 ;
/*0260*/  DFMA R10, R2, R10, R8 ;
/*0270*/  DFMA R10, R2, R10, R8 ;
/*0280*/  DFMA R10, R2, R10, R8 ;
/*0290*/  DFMA R10, R2, R10, R8 ;
/*02a0*/  DFMA R10, R2, R10, R8 ;
/*02b0*/  DFMA R10, R2, R10, R8 ;
/*02c0*/  DFMA R10, R2, R10, R8 ;
/*02d0*/  DFMA R10, R2, R10, R8 ;
/*02e0*/  DFMA R10, R2, R10, R8 ;
/*02f0*/  DFMA R10, R2, R10, R8 ;
/*0300*/  DFMA R10, R2, R10, R8 ;
/*0310*/  DFMA R10, R2, R10, R8 ;
/*0320*/  DFMA R10, R2, R10, R8 ;
/*0330*/  DFMA R10, R2, R10, R8 ;
/*0340*/  DFMA R10, R2, R10, R8 ;
/*0350*/  DFMA R10, R2, R10, R8 ;
/*0360*/  DFMA R10, R2, R10, R8 ;
/*0370*/  DFMA R10, R2, R10, R8 ;
/*0380*/  DFMA R10, R2, R10, R8 ;
/*0390*/  DFMA R10, R2, R10, R8 ;
/*03a0*/  DFMA R10, R2, R10, R8 ;
/*03b0*/  DFMA R10, R2, R10, R8 ;
/*03c0*/  DFMA R10, R2, R10, R8 ;
/*03d0*/  DFMA R10, R2, R10, R8 ;
/*03e0*/  DFMA R10, R2, R10, R8 ;
/*03f0*/  DFMA R10, R2, R10, R8 ;
/*0400*/  DFMA R10, R2, R10, R8 ;
/*0410*/  DFMA R10, R2, R10, R8 ;
/*0420*/  DFMA R10, R2, R10, R8 ;
/*0430*/  DFMA R10, R2, R10, R8 ;
/*0440*/  DFMA R10, R2, R10, R8 ;
/*0450*/  DFMA R10, R2, R10, R8 ;
/*0460*/  DFMA R10, R2, R10, R8 ;
/*0470*/  DFMA R10, R2, R10, R8 ;
/*0480*/  DFMA R10, R2, R10, R8 ;
/*0490*/  DFMA R10, R2, R10, R8 ;
/*04a0*/  DFMA R10, R2, R10, R8 ;
/*04b0*/  DFMA R10, R2, R10, R8 ;
/*04c0*/  DFMA R10, R2, R10, R8 ;
/*04d0*/  DFMA R10, R2, R10, R8 ;
/*04e0*/  DFMA R10, R2, R10, R8 ;
/*04f0*/  DFMA R10, R2, R10, R8 ;
/*0500*/  DFMA R10, R2, R10, R8 ;
/*0510*/  DFMA R10, R2, R10, R8 ;
/*0520*/  DFMA R10, R2, R10, R8 ;
/*0530*/  DFMA R10, R2, R10, R8 ;
/*0540*/  DFMA R10, R2, R10, R8 ;
/*0550*/  DFMA R10, R2, R10, R8 ;
/*0560*/  DFMA R10, R2, R10, R8 ;
/*0570*/  DFMA R10, R2, R10, R8 ;
/*0580*/  DFMA R10, R2, R10, R8 ;
/*0590*/  DFMA R10, R2, R10, R8 ;
/*05a0*/  DFMA R10, R2, R10, R8 ;
/*05b0*/  DFMA R10, R2, R10, R8 ;
/*05c0*/  @P1 BRA 0x1a0 ;
```

### execution-pipe latency -- MUFU.RSQ dependent chain

```
kernel              alu_latency_mufu_rsq
mechanism           a warp with one dependent chain and nothing else to issue starts its next instruction only when the previous one has written back, so the interval between two instructions of the same class is that class's issue-to-write-back latency
owning spec         spec-04 section 8
measured            cycles per instruction issued by one warp with a full dependence on the instruction before it = 17.000, bound spread 0.0001 over 15 repetitions [ada-measured]
expected            cycles per instruction issued by one warp with a full dependence on the instruction before it = 16 [assumed]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0001
interval            278535.0000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              68 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0140*/  IMAD.MOV.U32 R5, RZ, RZ, RZ ;
/*0150*/  MUFU.RSQ R6, R6 ;
/*0160*/  IADD3 R5, R5, 0x1, RZ ;
/*0170*/  ISETP.NE.AND P1, PT, R5, 0x100, PT ;
/*0180*/  MUFU.RSQ R7, R6 ;
/*0190*/  MUFU.RSQ R7, R7 ;
/*01a0*/  MUFU.RSQ R8, R7 ;
/*01b0*/  MUFU.RSQ R8, R8 ;
/*01c0*/  MUFU.RSQ R9, R8 ;
/*01d0*/  MUFU.RSQ R9, R9 ;
/*01e0*/  MUFU.RSQ R10, R9 ;
/*01f0*/  MUFU.RSQ R10, R10 ;
/*0200*/  MUFU.RSQ R11, R10 ;
/*0210*/  MUFU.RSQ R11, R11 ;
/*0220*/  MUFU.RSQ R12, R11 ;
/*0230*/  MUFU.RSQ R12, R12 ;
/*0240*/  MUFU.RSQ R6, R12 ;
/*0250*/  MUFU.RSQ R6, R6 ;
/*0260*/  MUFU.RSQ R7, R6 ;
/*0270*/  MUFU.RSQ R7, R7 ;
/*0280*/  MUFU.RSQ R8, R7 ;
/*0290*/  MUFU.RSQ R8, R8 ;
/*02a0*/  MUFU.RSQ R9, R8 ;
/*02b0*/  MUFU.RSQ R9, R9 ;
/*02c0*/  MUFU.RSQ R10, R9 ;
/*02d0*/  MUFU.RSQ R10, R10 ;
/*02e0*/  MUFU.RSQ R11, R10 ;
/*02f0*/  MUFU.RSQ R11, R11 ;
/*0300*/  MUFU.RSQ R12, R11 ;
/*0310*/  MUFU.RSQ R12, R12 ;
/*0320*/  MUFU.RSQ R6, R12 ;
/*0330*/  MUFU.RSQ R6, R6 ;
/*0340*/  MUFU.RSQ R7, R6 ;
/*0350*/  MUFU.RSQ R7, R7 ;
/*0360*/  MUFU.RSQ R8, R7 ;
/*0370*/  MUFU.RSQ R8, R8 ;
/*0380*/  MUFU.RSQ R9, R8 ;
/*0390*/  MUFU.RSQ R9, R9 ;
/*03a0*/  MUFU.RSQ R10, R9 ;
/*03b0*/  MUFU.RSQ R10, R10 ;
/*03c0*/  MUFU.RSQ R11, R10 ;
/*03d0*/  MUFU.RSQ R11, R11 ;
/*03e0*/  MUFU.RSQ R12, R11 ;
/*03f0*/  MUFU.RSQ R12, R12 ;
/*0400*/  MUFU.RSQ R6, R12 ;
/*0410*/  MUFU.RSQ R6, R6 ;
/*0420*/  MUFU.RSQ R7, R6 ;
/*0430*/  MUFU.RSQ R7, R7 ;
/*0440*/  MUFU.RSQ R8, R7 ;
/*0450*/  MUFU.RSQ R8, R8 ;
/*0460*/  MUFU.RSQ R9, R8 ;
/*0470*/  MUFU.RSQ R9, R9 ;
/*0480*/  MUFU.RSQ R10, R9 ;
/*0490*/  MUFU.RSQ R10, R10 ;
/*04a0*/  MUFU.RSQ R11, R10 ;
/*04b0*/  MUFU.RSQ R11, R11 ;
/*04c0*/  MUFU.RSQ R12, R11 ;
/*04d0*/  MUFU.RSQ R12, R12 ;
/*04e0*/  MUFU.RSQ R13, R12 ;
/*04f0*/  MUFU.RSQ R13, R13 ;
/*0500*/  MUFU.RSQ R7, R13 ;
/*0510*/  MUFU.RSQ R7, R7 ;
/*0520*/  MUFU.RSQ R8, R7 ;
/*0530*/  MUFU.RSQ R8, R8 ;
/*0540*/  MUFU.RSQ R9, R8 ;
/*0550*/  MUFU.RSQ R9, R9 ;
/*0560*/  MUFU.RSQ R6, R9 ;
/*0570*/  @P1 BRA 0x150 ;
```

### execution-pipe latency -- predicated MUFU.RCP chain

```
kernel              alu_latency_predicated_mufu_rcp
mechanism           a warp with one dependent chain and nothing else to issue starts its next instruction only when the previous one has written back, so the interval between two instructions of the same class is that class's issue-to-write-back latency
owning spec         spec-04 section 8
measured            cycles per instruction issued by one warp with a full dependence on the instruction before it = 17.110, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per instruction issued by one warp with a full dependence on the instruction before it = 16 [assumed]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            280335.0000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              72 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  ISETP.NE.AND P0, PT, R8, RZ, PT ;
/*0160*/  IMAD.MOV.U32 R17, RZ, RZ, R8 ;
/*0170*/  MOV R2, RZ ;
/*0180*/  @P0 MUFU.RCP R17, R17 ;
/*0190*/  ISETP.NE.AND P1, PT, R10, RZ, PT ;
/*01a0*/  IADD3 R2, R2, 0x1, RZ ;
/*01b0*/  @P1 MUFU.RCP R17, R17 ;
/*01c0*/  @P0 MUFU.RCP R17, R17 ;
/*01d0*/  @P1 MUFU.RCP R17, R17 ;
/*01e0*/  @P0 MUFU.RCP R17, R17 ;
/*01f0*/  @P1 MUFU.RCP R17, R17 ;
/*0200*/  @P0 MUFU.RCP R17, R17 ;
/*0210*/  @P1 MUFU.RCP R17, R17 ;
/*0220*/  @P0 MUFU.RCP R17, R17 ;
/*0230*/  @P1 MUFU.RCP R17, R17 ;
/*0240*/  @P0 MUFU.RCP R17, R17 ;
/*0250*/  @P1 MUFU.RCP R17, R17 ;
/*0260*/  @P0 MUFU.RCP R17, R17 ;
/*0270*/  @P1 MUFU.RCP R17, R17 ;
/*0280*/  @P0 MUFU.RCP R17, R17 ;
/*0290*/  @P1 MUFU.RCP R17, R17 ;
/*02a0*/  @P0 MUFU.RCP R17, R17 ;
/*02b0*/  @P1 MUFU.RCP R17, R17 ;
/*02c0*/  @P0 MUFU.RCP R17, R17 ;
/*02d0*/  @P1 MUFU.RCP R17, R17 ;
/*02e0*/  @P0 MUFU.RCP R17, R17 ;
/*02f0*/  @P1 MUFU.RCP R17, R17 ;
/*0300*/  @P0 MUFU.RCP R17, R17 ;
/*0310*/  @P1 MUFU.RCP R17, R17 ;
/*0320*/  @P0 MUFU.RCP R17, R17 ;
/*0330*/  @P1 MUFU.RCP R17, R17 ;
/*0340*/  @P0 MUFU.RCP R17, R17 ;
/*0350*/  @P1 MUFU.RCP R17, R17 ;
/*0360*/  @P0 MUFU.RCP R17, R17 ;
/*0370*/  @P1 MUFU.RCP R17, R17 ;
/*0380*/  @P0 MUFU.RCP R17, R17 ;
/*0390*/  @P1 MUFU.RCP R17, R17 ;
/*03a0*/  @P0 MUFU.RCP R17, R17 ;
/*03b0*/  @P1 MUFU.RCP R17, R17 ;
/*03c0*/  @P0 MUFU.RCP R17, R17 ;
/*03d0*/  @P1 MUFU.RCP R17, R17 ;
/*03e0*/  @P0 MUFU.RCP R17, R17 ;
/*03f0*/  @P1 MUFU.RCP R17, R17 ;
/*0400*/  @P0 MUFU.RCP R17, R17 ;
/*0410*/  @P1 MUFU.RCP R17, R17 ;
/*0420*/  @P0 MUFU.RCP R17, R17 ;
/*0430*/  @P1 MUFU.RCP R17, R17 ;
/*0440*/  @P0 MUFU.RCP R17, R17 ;
/*0450*/  @P1 MUFU.RCP R17, R17 ;
/*0460*/  @P0 MUFU.RCP R17, R17 ;
/*0470*/  @P1 MUFU.RCP R17, R17 ;
/*0480*/  @P0 MUFU.RCP R17, R17 ;
/*0490*/  @P1 MUFU.RCP R17, R17 ;
/*04a0*/  @P0 MUFU.RCP R17, R17 ;
/*04b0*/  @P1 MUFU.RCP R17, R17 ;
/*04c0*/  @P0 MUFU.RCP R17, R17 ;
/*04d0*/  @P1 MUFU.RCP R17, R17 ;
/*04e0*/  @P0 MUFU.RCP R17, R17 ;
/*04f0*/  @P1 MUFU.RCP R17, R17 ;
/*0500*/  @P0 MUFU.RCP R17, R17 ;
/*0510*/  @P1 MUFU.RCP R17, R17 ;
/*0520*/  @P0 MUFU.RCP R17, R17 ;
/*0530*/  @P1 MUFU.RCP R17, R17 ;
/*0540*/  @P0 MUFU.RCP R17, R17 ;
/*0550*/  @P1 MUFU.RCP R17, R17 ;
/*0560*/  @P0 MUFU.RCP R17, R17 ;
/*0570*/  @P1 MUFU.RCP R17, R17 ;
/*0580*/  @P0 MUFU.RCP R17, R17 ;
/*0590*/  @P1 MUFU.RCP R17, R17 ;
/*05a0*/  ISETP.NE.AND P1, PT, R2, 0x100, PT ;
/*05b0*/  @P1 BRA 0x180 ;
/*05c0*/  S2R R9, SR_TID.X ;
```

### execution-pipe latency -- predicated MUFU.RSQ control

```
kernel              alu_latency_predicated_mufu_rsq
mechanism           a warp with one dependent chain and nothing else to issue starts its next instruction only when the previous one has written back, so the interval between two instructions of the same class is that class's issue-to-write-back latency
owning spec         spec-04 section 8
measured            cycles per instruction issued by one warp with a full dependence on the instruction before it = 17.110, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per instruction issued by one warp with a full dependence on the instruction before it = 16 [assumed]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            280335.0000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              72 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  ISETP.NE.AND P0, PT, R8, RZ, PT ;
/*0160*/  IMAD.MOV.U32 R17, RZ, RZ, R8 ;
/*0170*/  MOV R2, RZ ;
/*0180*/  @P0 MUFU.RSQ R17, R17 ;
/*0190*/  ISETP.NE.AND P1, PT, R10, RZ, PT ;
/*01a0*/  IADD3 R2, R2, 0x1, RZ ;
/*01b0*/  @P1 MUFU.RSQ R17, R17 ;
/*01c0*/  @P0 MUFU.RSQ R17, R17 ;
/*01d0*/  @P1 MUFU.RSQ R17, R17 ;
/*01e0*/  @P0 MUFU.RSQ R17, R17 ;
/*01f0*/  @P1 MUFU.RSQ R17, R17 ;
/*0200*/  @P0 MUFU.RSQ R17, R17 ;
/*0210*/  @P1 MUFU.RSQ R17, R17 ;
/*0220*/  @P0 MUFU.RSQ R17, R17 ;
/*0230*/  @P1 MUFU.RSQ R17, R17 ;
/*0240*/  @P0 MUFU.RSQ R17, R17 ;
/*0250*/  @P1 MUFU.RSQ R17, R17 ;
/*0260*/  @P0 MUFU.RSQ R17, R17 ;
/*0270*/  @P1 MUFU.RSQ R17, R17 ;
/*0280*/  @P0 MUFU.RSQ R17, R17 ;
/*0290*/  @P1 MUFU.RSQ R17, R17 ;
/*02a0*/  @P0 MUFU.RSQ R17, R17 ;
/*02b0*/  @P1 MUFU.RSQ R17, R17 ;
/*02c0*/  @P0 MUFU.RSQ R17, R17 ;
/*02d0*/  @P1 MUFU.RSQ R17, R17 ;
/*02e0*/  @P0 MUFU.RSQ R17, R17 ;
/*02f0*/  @P1 MUFU.RSQ R17, R17 ;
/*0300*/  @P0 MUFU.RSQ R17, R17 ;
/*0310*/  @P1 MUFU.RSQ R17, R17 ;
/*0320*/  @P0 MUFU.RSQ R17, R17 ;
/*0330*/  @P1 MUFU.RSQ R17, R17 ;
/*0340*/  @P0 MUFU.RSQ R17, R17 ;
/*0350*/  @P1 MUFU.RSQ R17, R17 ;
/*0360*/  @P0 MUFU.RSQ R17, R17 ;
/*0370*/  @P1 MUFU.RSQ R17, R17 ;
/*0380*/  @P0 MUFU.RSQ R17, R17 ;
/*0390*/  @P1 MUFU.RSQ R17, R17 ;
/*03a0*/  @P0 MUFU.RSQ R17, R17 ;
/*03b0*/  @P1 MUFU.RSQ R17, R17 ;
/*03c0*/  @P0 MUFU.RSQ R17, R17 ;
/*03d0*/  @P1 MUFU.RSQ R17, R17 ;
/*03e0*/  @P0 MUFU.RSQ R17, R17 ;
/*03f0*/  @P1 MUFU.RSQ R17, R17 ;
/*0400*/  @P0 MUFU.RSQ R17, R17 ;
/*0410*/  @P1 MUFU.RSQ R17, R17 ;
/*0420*/  @P0 MUFU.RSQ R17, R17 ;
/*0430*/  @P1 MUFU.RSQ R17, R17 ;
/*0440*/  @P0 MUFU.RSQ R17, R17 ;
/*0450*/  @P1 MUFU.RSQ R17, R17 ;
/*0460*/  @P0 MUFU.RSQ R17, R17 ;
/*0470*/  @P1 MUFU.RSQ R17, R17 ;
/*0480*/  @P0 MUFU.RSQ R17, R17 ;
/*0490*/  @P1 MUFU.RSQ R17, R17 ;
/*04a0*/  @P0 MUFU.RSQ R17, R17 ;
/*04b0*/  @P1 MUFU.RSQ R17, R17 ;
/*04c0*/  @P0 MUFU.RSQ R17, R17 ;
/*04d0*/  @P1 MUFU.RSQ R17, R17 ;
/*04e0*/  @P0 MUFU.RSQ R17, R17 ;
/*04f0*/  @P1 MUFU.RSQ R17, R17 ;
/*0500*/  @P0 MUFU.RSQ R17, R17 ;
/*0510*/  @P1 MUFU.RSQ R17, R17 ;
/*0520*/  @P0 MUFU.RSQ R17, R17 ;
/*0530*/  @P1 MUFU.RSQ R17, R17 ;
/*0540*/  @P0 MUFU.RSQ R17, R17 ;
/*0550*/  @P1 MUFU.RSQ R17, R17 ;
/*0560*/  @P0 MUFU.RSQ R17, R17 ;
/*0570*/  @P1 MUFU.RSQ R17, R17 ;
/*0580*/  @P0 MUFU.RSQ R17, R17 ;
/*0590*/  @P1 MUFU.RSQ R17, R17 ;
/*05a0*/  ISETP.NE.AND P1, PT, R2, 0x100, PT ;
/*05b0*/  @P1 BRA 0x180 ;
/*05c0*/  S2R R9, SR_TID.X ;
```

### execution-pipe latency -- alternating F32/F64 F2F chain

```
kernel              alu_latency_f2f_f64_pair
mechanism           a warp with one dependent chain and nothing else to issue starts its next instruction only when the previous one has written back, so the interval between two instructions of the same class is that class's issue-to-write-back latency
owning spec         spec-04 section 8
measured            cycles per instruction issued by one warp with a full dependence on the instruction before it = 41.999, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per instruction issued by one warp with a full dependence on the instruction before it = 4 [assumed]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            688110.0000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              68 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0140*/  IMAD.MOV.U32 R3, RZ, RZ, RZ ;
/*0150*/  F2F.F64.F32 R6, R6 ;
/*0160*/  IADD3 R3, R3, 0x1, RZ ;
/*0170*/  ISETP.NE.AND P1, PT, R3, 0x100, PT ;
/*0180*/  F2F.F32.F64 R8, R6 ;
/*0190*/  F2F.F64.F32 R8, R8 ;
/*01a0*/  F2F.F32.F64 R10, R8 ;
/*01b0*/  F2F.F64.F32 R10, R10 ;
/*01c0*/  F2F.F32.F64 R12, R10 ;
/*01d0*/  F2F.F64.F32 R12, R12 ;
/*01e0*/  F2F.F32.F64 R14, R12 ;
/*01f0*/  F2F.F64.F32 R14, R14 ;
/*0200*/  F2F.F32.F64 R16, R14 ;
/*0210*/  F2F.F64.F32 R16, R16 ;
/*0220*/  F2F.F32.F64 R18, R16 ;
/*0230*/  F2F.F64.F32 R6, R18 ;
/*0240*/  F2F.F32.F64 R19, R6 ;
/*0250*/  F2F.F64.F32 R8, R19 ;
/*0260*/  F2F.F32.F64 R20, R8 ;
/*0270*/  F2F.F64.F32 R10, R20 ;
/*0280*/  F2F.F32.F64 R21, R10 ;
/*0290*/  F2F.F64.F32 R12, R21 ;
/*02a0*/  F2F.F32.F64 R22, R12 ;
/*02b0*/  F2F.F64.F32 R14, R22 ;
/*02c0*/  F2F.F32.F64 R23, R14 ;
/*02d0*/  F2F.F64.F32 R16, R23 ;
/*02e0*/  F2F.F32.F64 R18, R16 ;
/*02f0*/  F2F.F64.F32 R6, R18 ;
/*0300*/  F2F.F32.F64 R19, R6 ;
/*0310*/  F2F.F64.F32 R8, R19 ;
/*0320*/  F2F.F32.F64 R20, R8 ;
/*0330*/  F2F.F64.F32 R10, R20 ;
/*0340*/  F2F.F32.F64 R21, R10 ;
/*0350*/  F2F.F64.F32 R12, R21 ;
/*0360*/  F2F.F32.F64 R22, R12 ;
/*0370*/  F2F.F64.F32 R14, R22 ;
/*0380*/  F2F.F32.F64 R23, R14 ;
/*0390*/  F2F.F64.F32 R16, R23 ;
/*03a0*/  F2F.F32.F64 R18, R16 ;
/*03b0*/  F2F.F64.F32 R6, R18 ;
/*03c0*/  F2F.F32.F64 R19, R6 ;
/*03d0*/  F2F.F64.F32 R8, R19 ;
/*03e0*/  F2F.F32.F64 R20, R8 ;
/*03f0*/  F2F.F64.F32 R10, R20 ;
/*0400*/  F2F.F32.F64 R21, R10 ;
/*0410*/  F2F.F64.F32 R12, R21 ;
/*0420*/  F2F.F32.F64 R22, R12 ;
/*0430*/  F2F.F64.F32 R14, R22 ;
/*0440*/  F2F.F32.F64 R23, R14 ;
/*0450*/  F2F.F64.F32 R16, R23 ;
/*0460*/  F2F.F32.F64 R18, R16 ;
/*0470*/  F2F.F64.F32 R6, R18 ;
/*0480*/  F2F.F32.F64 R6, R6 ;
/*0490*/  F2F.F64.F32 R8, R6 ;
/*04a0*/  F2F.F32.F64 R8, R8 ;
/*04b0*/  F2F.F64.F32 R10, R8 ;
/*04c0*/  F2F.F32.F64 R10, R10 ;
/*04d0*/  F2F.F64.F32 R12, R10 ;
/*04e0*/  F2F.F32.F64 R12, R12 ;
/*04f0*/  F2F.F64.F32 R14, R12 ;
/*0500*/  F2F.F32.F64 R14, R14 ;
/*0510*/  F2F.F64.F32 R16, R14 ;
/*0520*/  F2F.F32.F64 R16, R16 ;
/*0530*/  F2F.F64.F32 R18, R16 ;
/*0540*/  F2F.F32.F64 R7, R18 ;
/*0550*/  F2F.F64.F32 R6, R7 ;
/*0560*/  F2F.F32.F64 R6, R6 ;
/*0570*/  @P1 BRA 0x150 ;
```

### execution-pipe latency -- F2F.F64.F32 dependent chain

```
kernel              alu_latency_f2f_f64_up
mechanism           a warp with one dependent chain and nothing else to issue starts its next instruction only when the previous one has written back, so the interval between two instructions of the same class is that class's issue-to-write-back latency
owning spec         spec-04 section 8
measured            cycles per instruction issued by one warp with a full dependence on the instruction before it = 42.173, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per instruction issued by one warp with a full dependence on the instruction before it = 4 [assumed]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            690957.0000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              69 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0140*/  MOV R3, RZ ;
/*0150*/  F2F.F64.F32 R6, R18 ;
/*0160*/  IADD3 R3, R3, 0x1, RZ ;
/*0170*/  ISETP.NE.AND P1, PT, R3, 0x100, PT ;
/*0180*/  F2F.F64.F32 R6, R7 ;
/*0190*/  F2F.F64.F32 R8, R7 ;
/*01a0*/  F2F.F64.F32 R8, R9 ;
/*01b0*/  F2F.F64.F32 R10, R9 ;
/*01c0*/  F2F.F64.F32 R10, R11 ;
/*01d0*/  F2F.F64.F32 R12, R11 ;
/*01e0*/  F2F.F64.F32 R12, R13 ;
/*01f0*/  F2F.F64.F32 R14, R13 ;
/*0200*/  F2F.F64.F32 R14, R15 ;
/*0210*/  F2F.F64.F32 R16, R15 ;
/*0220*/  F2F.F64.F32 R16, R17 ;
/*0230*/  F2F.F64.F32 R18, R17 ;
/*0240*/  F2F.F64.F32 R18, R19 ;
/*0250*/  F2F.F64.F32 R6, R19 ;
/*0260*/  F2F.F64.F32 R6, R7 ;
/*0270*/  F2F.F64.F32 R8, R7 ;
/*0280*/  F2F.F64.F32 R8, R9 ;
/*0290*/  F2F.F64.F32 R10, R9 ;
/*02a0*/  F2F.F64.F32 R10, R11 ;
/*02b0*/  F2F.F64.F32 R12, R11 ;
/*02c0*/  F2F.F64.F32 R12, R13 ;
/*02d0*/  F2F.F64.F32 R14, R13 ;
/*02e0*/  F2F.F64.F32 R14, R15 ;
/*02f0*/  F2F.F64.F32 R16, R15 ;
/*0300*/  F2F.F64.F32 R16, R17 ;
/*0310*/  F2F.F64.F32 R18, R17 ;
/*0320*/  F2F.F64.F32 R18, R19 ;
/*0330*/  F2F.F64.F32 R6, R19 ;
/*0340*/  F2F.F64.F32 R6, R7 ;
/*0350*/  F2F.F64.F32 R8, R7 ;
/*0360*/  F2F.F64.F32 R8, R9 ;
/*0370*/  F2F.F64.F32 R10, R9 ;
/*0380*/  F2F.F64.F32 R10, R11 ;
/*0390*/  F2F.F64.F32 R12, R11 ;
/*03a0*/  F2F.F64.F32 R12, R13 ;
/*03b0*/  F2F.F64.F32 R14, R13 ;
/*03c0*/  F2F.F64.F32 R14, R15 ;
/*03d0*/  F2F.F64.F32 R16, R15 ;
/*03e0*/  F2F.F64.F32 R16, R17 ;
/*03f0*/  F2F.F64.F32 R18, R17 ;
/*0400*/  F2F.F64.F32 R18, R19 ;
/*0410*/  F2F.F64.F32 R6, R19 ;
/*0420*/  F2F.F64.F32 R6, R7 ;
/*0430*/  F2F.F64.F32 R8, R7 ;
/*0440*/  F2F.F64.F32 R8, R9 ;
/*0450*/  F2F.F64.F32 R10, R9 ;
/*0460*/  F2F.F64.F32 R10, R11 ;
/*0470*/  F2F.F64.F32 R12, R11 ;
/*0480*/  F2F.F64.F32 R12, R13 ;
/*0490*/  F2F.F64.F32 R14, R13 ;
/*04a0*/  F2F.F64.F32 R14, R15 ;
/*04b0*/  F2F.F64.F32 R16, R15 ;
/*04c0*/  F2F.F64.F32 R16, R17 ;
/*04d0*/  F2F.F64.F32 R18, R17 ;
/*04e0*/  F2F.F64.F32 R18, R19 ;
/*04f0*/  F2F.F64.F32 R6, R19 ;
/*0500*/  F2F.F64.F32 R6, R7 ;
/*0510*/  F2F.F64.F32 R8, R7 ;
/*0520*/  F2F.F64.F32 R8, R9 ;
/*0530*/  F2F.F64.F32 R10, R9 ;
/*0540*/  F2F.F64.F32 R10, R11 ;
/*0550*/  F2F.F64.F32 R12, R11 ;
/*0560*/  F2F.F64.F32 R12, R13 ;
/*0570*/  IMAD.MOV.U32 R18, RZ, RZ, R13 ;
/*0580*/  @P1 BRA 0x150 ;
```

### execution-pipe latency -- F2F.F32.F64 dependent chain

```
kernel              alu_latency_f2f_f64_down
mechanism           a warp with one dependent chain and nothing else to issue starts its next instruction only when the previous one has written back, so the interval between two instructions of the same class is that class's issue-to-write-back latency
owning spec         spec-04 section 8
measured            cycles per instruction issued by one warp with a full dependence on the instruction before it = 42.092, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per instruction issued by one warp with a full dependence on the instruction before it = 4 [assumed]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            689640.0000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              74 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0140*/  IMAD.MOV.U32 R18, RZ, RZ, R3 ;
/*0150*/  MOV R6, RZ ;
/*0160*/  IMAD.MOV.U32 R8, RZ, RZ, R18 ;
/*0170*/  MOV R9, R3.reuse ;
/*0180*/  IMAD.MOV.U32 R11, RZ, RZ, R3.reuse ;
/*0190*/  MOV R13, R3 ;
/*01a0*/  IMAD.MOV.U32 R15, RZ, RZ, R3 ;
/*01b0*/  IADD3 R6, R6, 0x1, RZ ;
/*01c0*/  F2F.F32.F64 R8, R8 ;
/*01d0*/  ISETP.NE.AND P1, PT, R6, 0x100, PT ;
/*01e0*/  F2F.F32.F64 R10, R8 ;
/*01f0*/  F2F.F32.F64 R10, R10 ;
/*0200*/  F2F.F32.F64 R12, R10 ;
/*0210*/  F2F.F32.F64 R12, R12 ;
/*0220*/  F2F.F32.F64 R14, R12 ;
/*0230*/  F2F.F32.F64 R14, R14 ;
/*0240*/  F2F.F32.F64 R8, R14 ;
/*0250*/  F2F.F32.F64 R8, R8 ;
/*0260*/  F2F.F32.F64 R10, R8 ;
/*0270*/  F2F.F32.F64 R10, R10 ;
/*0280*/  F2F.F32.F64 R12, R10 ;
/*0290*/  F2F.F32.F64 R12, R12 ;
/*02a0*/  F2F.F32.F64 R14, R12 ;
/*02b0*/  F2F.F32.F64 R14, R14 ;
/*02c0*/  F2F.F32.F64 R8, R14 ;
/*02d0*/  F2F.F32.F64 R8, R8 ;
/*02e0*/  F2F.F32.F64 R10, R8 ;
/*02f0*/  F2F.F32.F64 R10, R10 ;
/*0300*/  F2F.F32.F64 R12, R10 ;
/*0310*/  F2F.F32.F64 R12, R12 ;
/*0320*/  F2F.F32.F64 R14, R12 ;
/*0330*/  F2F.F32.F64 R14, R14 ;
/*0340*/  F2F.F32.F64 R8, R14 ;
/*0350*/  F2F.F32.F64 R8, R8 ;
/*0360*/  F2F.F32.F64 R10, R8 ;
/*0370*/  F2F.F32.F64 R10, R10 ;
/*0380*/  F2F.F32.F64 R12, R10 ;
/*0390*/  F2F.F32.F64 R12, R12 ;
/*03a0*/  F2F.F32.F64 R14, R12 ;
/*03b0*/  F2F.F32.F64 R14, R14 ;
/*03c0*/  F2F.F32.F64 R8, R14 ;
/*03d0*/  F2F.F32.F64 R8, R8 ;
/*03e0*/  F2F.F32.F64 R10, R8 ;
/*03f0*/  F2F.F32.F64 R10, R10 ;
/*0400*/  F2F.F32.F64 R12, R10 ;
/*0410*/  F2F.F32.F64 R12, R12 ;
/*0420*/  F2F.F32.F64 R14, R12 ;
/*0430*/  F2F.F32.F64 R14, R14 ;
/*0440*/  F2F.F32.F64 R8, R14 ;
/*0450*/  F2F.F32.F64 R8, R8 ;
/*0460*/  F2F.F32.F64 R10, R8 ;
/*0470*/  F2F.F32.F64 R10, R10 ;
/*0480*/  F2F.F32.F64 R12, R10 ;
/*0490*/  F2F.F32.F64 R12, R12 ;
/*04a0*/  F2F.F32.F64 R14, R12 ;
/*04b0*/  F2F.F32.F64 R14, R14 ;
/*04c0*/  F2F.F32.F64 R8, R14 ;
/*04d0*/  F2F.F32.F64 R8, R8 ;
/*04e0*/  F2F.F32.F64 R10, R8 ;
/*04f0*/  F2F.F32.F64 R10, R10 ;
/*0500*/  F2F.F32.F64 R12, R10 ;
/*0510*/  F2F.F32.F64 R12, R12 ;
/*0520*/  F2F.F32.F64 R14, R12 ;
/*0530*/  F2F.F32.F64 R14, R14 ;
/*0540*/  F2F.F32.F64 R8, R14 ;
/*0550*/  F2F.F32.F64 R8, R8 ;
/*0560*/  F2F.F32.F64 R10, R8 ;
/*0570*/  F2F.F32.F64 R10, R10 ;
/*0580*/  F2F.F32.F64 R12, R10 ;
/*0590*/  F2F.F32.F64 R12, R12 ;
/*05a0*/  F2F.F32.F64 R14, R12 ;
/*05b0*/  F2F.F32.F64 R14, R14 ;
/*05c0*/  F2F.F32.F64 R18, R14 ;
/*05d0*/  @P1 BRA 0x160 ;
```

### fixed-latency ALU throughput -- FFMA independent stream

```
kernel              alu_throughput_ffma
mechanism           a pipe accepts one instruction every interval cycles, so a warp issuing instructions of one class with no dependence between them is spaced by the pipe and by nothing else
owning spec         spec-04 section 8
measured            cycles per instruction issued by one warp with no dependence on the instruction before it = 1.110, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per instruction issued by one warp with no dependence on the instruction before it = 1 [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            36369.0000 cycles over 32768 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              141 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  IADD3 R7, R8.reuse, 0x7, RZ ;
/*0160*/  IADD3 R10, R8.reuse, 0x6, RZ ;
/*0170*/  IADD3 R12, R8.reuse, 0x5, RZ ;
/*0180*/  IADD3 R14, R8.reuse, 0x4, RZ ;
/*0190*/  IADD3 R16, R8.reuse, 0x3, RZ ;
/*01a0*/  IADD3 R18, R8, 0x2, RZ ;
/*01b0*/  IADD3 R20, R8, 0x1, RZ ;
/*01c0*/  MOV R6, R8 ;
/*01d0*/  MOV R9, RZ ;
/*01e0*/  FFMA R10, R6.reuse, R10, R5.reuse ;
/*01f0*/  FFMA R8, R6.reuse, R8, R5.reuse ;
/*0200*/  FFMA R20, R6.reuse, R20, R5.reuse ;
/*0210*/  FFMA R18, R6.reuse, R18, R5.reuse ;
/*0220*/  FFMA R10, R6.reuse, R10, R5.reuse ;
/*0230*/  FFMA R16, R6.reuse, R16, R5.reuse ;
/*0240*/  FFMA R14, R6.reuse, R14, R5.reuse ;
/*0250*/  FFMA R12, R6.reuse, R12, R5.reuse ;
/*0260*/  FFMA R22, R6.reuse, R7, R5.reuse ;
/*0270*/  FFMA R10, R6.reuse, R10, R5.reuse ;
/*0280*/  FFMA R8, R6.reuse, R8, R5.reuse ;
/*0290*/  FFMA R20, R6.reuse, R20, R5.reuse ;
/*02a0*/  FFMA R18, R6.reuse, R18, R5.reuse ;
/*02b0*/  FFMA R16, R6.reuse, R16, R5.reuse ;
/*02c0*/  FFMA R14, R6.reuse, R14, R5.reuse ;
/*02d0*/  FFMA R12, R6.reuse, R12, R5.reuse ;
/*02e0*/  FFMA R22, R6.reuse, R22, R5.reuse ;
/*02f0*/  FFMA R10, R6.reuse, R10, R5.reuse ;
/*0300*/  FFMA R8, R6.reuse, R8, R5.reuse ;
/*0310*/  FFMA R20, R6.reuse, R20, R5.reuse ;
/*0320*/  FFMA R18, R6.reuse, R18, R5.reuse ;
/*0330*/  FFMA R16, R6.reuse, R16, R5.reuse ;
/*0340*/  FFMA R14, R6.reuse, R14, R5.reuse ;
/*0350*/  FFMA R12, R6.reuse, R12, R5.reuse ;
/*0360*/  FFMA R22, R6.reuse, R22, R5.reuse ;
/*0370*/  FFMA R10, R6.reuse, R10, R5.reuse ;
/*0380*/  FFMA R8, R6.reuse, R8, R5.reuse ;
/*0390*/  FFMA R20, R6.reuse, R20, R5.reuse ;
/*03a0*/  FFMA R18, R6.reuse, R18, R5.reuse ;
/*03b0*/  FFMA R16, R6.reuse, R16, R5.reuse ;
/*03c0*/  FFMA R14, R6.reuse, R14, R5.reuse ;
/*03d0*/  FFMA R12, R6.reuse, R12, R5.reuse ;
/*03e0*/  FFMA R22, R6.reuse, R22, R5.reuse ;
/*03f0*/  FFMA R10, R6.reuse, R10, R5.reuse ;
/*0400*/  FFMA R8, R6.reuse, R8, R5.reuse ;
/*0410*/  FFMA R20, R6.reuse, R20, R5.reuse ;
/*0420*/  FFMA R18, R6.reuse, R18, R5.reuse ;
/*0430*/  FFMA R16, R6.reuse, R16, R5.reuse ;
/*0440*/  FFMA R14, R6.reuse, R14, R5.reuse ;
/*0450*/  FFMA R12, R6.reuse, R12, R5.reuse ;
/*0460*/  FFMA R22, R6.reuse, R22, R5.reuse ;
/*0470*/  FFMA R10, R6.reuse, R10, R5.reuse ;
/*0480*/  FFMA R8, R6.reuse, R8, R5.reuse ;
/*0490*/  FFMA R20, R6.reuse, R20, R5.reuse ;
/*04a0*/  FFMA R18, R6.reuse, R18, R5.reuse ;
/*04b0*/  FFMA R16, R6.reuse, R16, R5.reuse ;
/*04c0*/  FFMA R14, R6.reuse, R14, R5.reuse ;
/*04d0*/  FFMA R12, R6.reuse, R12, R5.reuse ;
/*04e0*/  FFMA R22, R6.reuse, R22, R5.reuse ;
/*04f0*/  FFMA R10, R6.reuse, R10, R5.reuse ;
/*0500*/  FFMA R8, R6.reuse, R8, R5.reuse ;
/*0510*/  FFMA R20, R6.reuse, R20, R5.reuse ;
/*0520*/  FFMA R18, R6.reuse, R18, R5.reuse ;
/*0530*/  FFMA R16, R6.reuse, R16, R5.reuse ;
/*0540*/  FFMA R14, R6.reuse, R14, R5.reuse ;
/*0550*/  FFMA R12, R6.reuse, R12, R5.reuse ;
/*0560*/  FFMA R22, R6.reuse, R22, R5.reuse ;
/*0570*/  FFMA R10, R6.reuse, R10, R5.reuse ;
/*0580*/  FFMA R8, R6.reuse, R8, R5.reuse ;
/*0590*/  FFMA R20, R6.reuse, R20, R5.reuse ;
/*05a0*/  FFMA R18, R6.reuse, R18, R5.reuse ;
/*05b0*/  FFMA R16, R6.reuse, R16, R5.reuse ;
/*05c0*/  FFMA R14, R6.reuse, R14, R5.reuse ;
/*05d0*/  FFMA R12, R6.reuse, R12, R5.reuse ;
/*05e0*/  FFMA R22, R6.reuse, R22, R5.reuse ;
/*05f0*/  FFMA R10, R6.reuse, R10, R5.reuse ;
/*0600*/  FFMA R8, R6.reuse, R8, R5.reuse ;
/*0610*/  FFMA R20, R6.reuse, R20, R5.reuse ;
/*0620*/  FFMA R18, R6.reuse, R18, R5.reuse ;
/*0630*/  FFMA R16, R6.reuse, R16, R5.reuse ;
/*0640*/  FFMA R14, R6.reuse, R14, R5.reuse ;
/*0650*/  FFMA R12, R6.reuse, R12, R5.reuse ;
/*0660*/  FFMA R22, R6.reuse, R22, R5.reuse ;
/*0670*/  FFMA R10, R6.reuse, R10, R5.reuse ;
/*0680*/  FFMA R8, R6.reuse, R8, R5.reuse ;
/*0690*/  FFMA R20, R6.reuse, R20, R5.reuse ;
/*06a0*/  FFMA R18, R6.reuse, R18, R5.reuse ;
/*06b0*/  FFMA R16, R6.reuse, R16, R5.reuse ;
/*06c0*/  FFMA R14, R6.reuse, R14, R5.reuse ;
/*06d0*/  FFMA R12, R6.reuse, R12, R5.reuse ;
/*06e0*/  FFMA R22, R6.reuse, R22, R5.reuse ;
/*06f0*/  FFMA R10, R6.reuse, R10, R5.reuse ;
/*0700*/  FFMA R8, R6.reuse, R8, R5.reuse ;
/*0710*/  FFMA R20, R6.reuse, R20, R5.reuse ;
/*0720*/  FFMA R18, R6.reuse, R18, R5.reuse ;
/*0730*/  FFMA R16, R6.reuse, R16, R5.reuse ;
/*0740*/  FFMA R14, R6.reuse, R14, R5.reuse ;
/*0750*/  FFMA R12, R6.reuse, R12, R5.reuse ;
/*0760*/  FFMA R22, R6.reuse, R22, R5.reuse ;
/*0770*/  IADD3 R9, R9, 0x1, RZ ;
/*0780*/  FFMA R10, R6.reuse, R10, R5.reuse ;
/*0790*/  FFMA R8, R6.reuse, R8, R5.reuse ;
/*07a0*/  FFMA R20, R6.reuse, R20, R5.reuse ;
/*07b0*/  FFMA R18, R6.reuse, R18, R5.reuse ;
/*07c0*/  FFMA R16, R6.reuse, R16, R5.reuse ;
/*07d0*/  FFMA R14, R6.reuse, R14, R5.reuse ;
/*07e0*/  FFMA R12, R6.reuse, R12, R5.reuse ;
/*07f0*/  FFMA R22, R6.reuse, R22, R5.reuse ;
/*0800*/  ISETP.NE.AND P1, PT, R9, 0x100, PT ;
/*0810*/  FFMA R10, R6.reuse, R10, R5.reuse ;
/*0820*/  FFMA R8, R6.reuse, R8, R5.reuse ;
/*0830*/  FFMA R20, R6.reuse, R20, R5.reuse ;
/*0840*/  FFMA R18, R6.reuse, R18, R5.reuse ;
/*0850*/  FFMA R16, R6.reuse, R16, R5.reuse ;
/*0860*/  FFMA R14, R6.reuse, R14, R5.reuse ;
/*0870*/  FFMA R12, R6.reuse, R12, R5.reuse ;
/*0880*/  FFMA R22, R6.reuse, R22, R5.reuse ;
/*0890*/  FFMA R10, R6.reuse, R10, R5.reuse ;
/*08a0*/  FFMA R8, R6.reuse, R8, R5.reuse ;
/*08b0*/  FFMA R20, R6.reuse, R20, R5.reuse ;
/*08c0*/  FFMA R18, R6.reuse, R18, R5.reuse ;
/*08d0*/  FFMA R16, R6.reuse, R16, R5.reuse ;
/*08e0*/  FFMA R14, R6.reuse, R14, R5.reuse ;
/*08f0*/  FFMA R12, R6.reuse, R12, R5.reuse ;
/*0900*/  FFMA R22, R6.reuse, R22, R5.reuse ;
/*0910*/  FFMA R24, R6.reuse, R10, R5.reuse ;
/*0920*/  FFMA R8, R6.reuse, R8, R5.reuse ;
/*0930*/  FFMA R20, R6.reuse, R20, R5.reuse ;
/*0940*/  FFMA R18, R6.reuse, R18, R5.reuse ;
/*0950*/  FFMA R16, R6.reuse, R16, R5.reuse ;
/*0960*/  FFMA R14, R6.reuse, R14, R5.reuse ;
/*0970*/  FFMA R12, R6.reuse, R12, R5.reuse ;
/*0980*/  FFMA R22, R6.reuse, R22, R5.reuse ;
/*0990*/  FFMA R8, R6.reuse, R8, R5.reuse ;
/*09a0*/  FFMA R20, R6.reuse, R20, R5.reuse ;
/*09b0*/  FFMA R18, R6.reuse, R18, R5.reuse ;
/*09c0*/  FFMA R16, R6.reuse, R16, R5.reuse ;
/*09d0*/  FFMA R14, R6.reuse, R14, R5.reuse ;
/*09e0*/  FFMA R12, R6.reuse, R12, R5.reuse ;
/*09f0*/  FFMA R7, R6, R22, R5 ;
/*0a00*/  MOV R10, R24 ;
/*0a10*/  @P1 BRA 0x1e0 ;
```

### fixed-latency ALU throughput -- IADD3 independent stream

```
kernel              alu_throughput_iadd3
mechanism           a pipe accepts one instruction every interval cycles, so a warp issuing instructions of one class with no dependence between them is spaced by the pipe and by nothing else
owning spec         spec-04 section 8
measured            cycles per instruction issued by one warp with no dependence on the instruction before it = 2.204, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per instruction issued by one warp with no dependence on the instruction before it = 2 [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            36107.0000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              76 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0140*/  IADD3 R8, R5.reuse, 0x7, RZ ;
/*0150*/  IMAD.MOV.U32 R7, RZ, RZ, RZ ;
/*0160*/  IADD3 R10, R5.reuse, 0x6, RZ ;
/*0170*/  IMAD.MOV.U32 R16, RZ, RZ, R5 ;
/*0180*/  IADD3 R9, R5.reuse, 0x5, RZ ;
/*0190*/  IADD3 R12, R5.reuse, 0x4, RZ ;
/*01a0*/  IADD3 R11, R5.reuse, 0x3, RZ ;
/*01b0*/  IADD3 R14, R5, 0x2, RZ ;
/*01c0*/  IADD3 R13, R5, 0x1, RZ ;
/*01d0*/  IADD3 R6, R5.reuse, R16, R5.reuse ;
/*01e0*/  IADD3 R16, R5.reuse, R13, R5.reuse ;
/*01f0*/  IADD3 R14, R5.reuse, R14, R5.reuse ;
/*0200*/  IADD3 R18, R5.reuse, R11, R5.reuse ;
/*0210*/  IADD3 R12, R5.reuse, R12, R5.reuse ;
/*0220*/  IADD3 R20, R5, R9, R5 ;
/*0230*/  IADD3 R10, R5.reuse, R10, R5.reuse ;
/*0240*/  IADD3 R8, R5.reuse, R8, R5.reuse ;
/*0250*/  IADD3 R6, R5.reuse, R6, R5.reuse ;
/*0260*/  IADD3 R16, R5.reuse, R16, R5.reuse ;
/*0270*/  IADD3 R14, R5.reuse, R14, R5.reuse ;
/*0280*/  IADD3 R18, R5, R18, R5 ;
/*0290*/  IADD3 R12, R5.reuse, R12, R5.reuse ;
/*02a0*/  IADD3 R20, R5.reuse, R20, R5.reuse ;
/*02b0*/  IADD3 R10, R5.reuse, R10, R5.reuse ;
/*02c0*/  IADD3 R8, R5.reuse, R8, R5.reuse ;
/*02d0*/  IADD3 R6, R5.reuse, R6, R5.reuse ;
/*02e0*/  IADD3 R16, R5, R16, R5 ;
/*02f0*/  IADD3 R14, R5.reuse, R14, R5.reuse ;
/*0300*/  IADD3 R18, R5.reuse, R18, R5.reuse ;
/*0310*/  IADD3 R12, R5.reuse, R12, R5.reuse ;
/*0320*/  IADD3 R20, R5.reuse, R20, R5.reuse ;
/*0330*/  IADD3 R10, R5.reuse, R10, R5.reuse ;
/*0340*/  IADD3 R8, R5, R8, R5 ;
/*0350*/  IADD3 R7, R7, 0x1, RZ ;
/*0360*/  IADD3 R6, R5.reuse, R6, R5.reuse ;
/*0370*/  IADD3 R16, R5.reuse, R16, R5.reuse ;
/*0380*/  IADD3 R14, R5.reuse, R14, R5.reuse ;
/*0390*/  IADD3 R18, R5.reuse, R18, R5.reuse ;
/*03a0*/  IADD3 R12, R5, R12, R5 ;
/*03b0*/  IADD3 R20, R5.reuse, R20, R5.reuse ;
/*03c0*/  IADD3 R10, R5.reuse, R10, R5.reuse ;
/*03d0*/  IADD3 R8, R5, R8, R5.reuse ;
/*03e0*/  ISETP.NE.AND P1, PT, R7, 0x100, PT ;
/*03f0*/  IADD3 R6, R5.reuse, R6, R5.reuse ;
/*0400*/  IADD3 R16, R5, R16, R5 ;
/*0410*/  IADD3 R14, R5.reuse, R14, R5.reuse ;
/*0420*/  IADD3 R18, R5.reuse, R18, R5.reuse ;
/*0430*/  IADD3 R12, R5.reuse, R12, R5.reuse ;
/*0440*/  IADD3 R20, R5.reuse, R20, R5.reuse ;
/*0450*/  IADD3 R10, R5.reuse, R10, R5.reuse ;
/*0460*/  IADD3 R8, R5, R8, R5 ;
/*0470*/  IADD3 R6, R5.reuse, R6, R5.reuse ;
/*0480*/  IADD3 R16, R5.reuse, R16, R5.reuse ;
/*0490*/  IADD3 R14, R5.reuse, R14, R5.reuse ;
/*04a0*/  IADD3 R18, R5.reuse, R18, R5.reuse ;
/*04b0*/  IADD3 R12, R5.reuse, R12, R5.reuse ;
/*04c0*/  IADD3 R20, R5, R20, R5 ;
/*04d0*/  IADD3 R10, R5.reuse, R10, R5.reuse ;
/*04e0*/  IADD3 R8, R5.reuse, R8, R5.reuse ;
/*04f0*/  IADD3 R6, R5.reuse, R6, R5.reuse ;
/*0500*/  IADD3 R22, R5.reuse, R16, R5.reuse ;
/*0510*/  IADD3 R14, R5.reuse, R14, R5.reuse ;
/*0520*/  IADD3 R18, R5, R18, R5 ;
/*0530*/  IADD3 R12, R5.reuse, R12, R5.reuse ;
/*0540*/  IADD3 R20, R5.reuse, R20, R5.reuse ;
/*0550*/  IADD3 R10, R5.reuse, R10, R5.reuse ;
/*0560*/  IADD3 R8, R5.reuse, R8, R5.reuse ;
/*0570*/  IADD3 R16, R5.reuse, R6, R5.reuse ;
/*0580*/  IADD3 R13, R5, R22, R5 ;
/*0590*/  IADD3 R14, R5.reuse, R14, R5.reuse ;
/*05a0*/  IADD3 R11, R5.reuse, R18, R5.reuse ;
/*05b0*/  IADD3 R12, R5.reuse, R12, R5.reuse ;
/*05c0*/  IADD3 R9, R5.reuse, R20, R5.reuse ;
/*05d0*/  IADD3 R10, R5.reuse, R10, R5.reuse ;
/*05e0*/  IADD3 R8, R5, R8, R5 ;
/*05f0*/  @P1 BRA 0x1d0 ;
```

### fixed-latency ALU throughput -- MUFU.RSQ independent stream

```
kernel              alu_throughput_mufu
mechanism           a pipe accepts one instruction every interval cycles, so a warp issuing instructions of one class with no dependence between them is spaced by the pipe and by nothing else
owning spec         spec-04 section 8
measured            cycles per instruction issued by one warp with no dependence on the instruction before it = 8.188, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per instruction issued by one warp with no dependence on the instruction before it = 8 [assumed]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            268295.0000 cycles over 32768 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              141 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0140*/  IADD3 R6, R8.reuse, 0x7, RZ ;
/*0150*/  IMAD.MOV.U32 R5, RZ, RZ, RZ ;
/*0160*/  IADD3 R7, R8.reuse, 0x6, RZ ;
/*0170*/  IADD3 R9, R8.reuse, 0x5, RZ ;
/*0180*/  IADD3 R10, R8.reuse, 0x4, RZ ;
/*0190*/  IADD3 R11, R8.reuse, 0x3, RZ ;
/*01a0*/  IADD3 R12, R8, 0x2, RZ ;
/*01b0*/  IADD3 R13, R8, 0x1, RZ ;
/*01c0*/  MUFU.RSQ R11, R11 ;
/*01d0*/  IADD3 R5, R5, 0x1, RZ ;
/*01e0*/  ISETP.NE.AND P1, PT, R5, 0x100, PT ;
/*01f0*/  MUFU.RSQ R10, R10 ;
/*0200*/  MUFU.RSQ R8, R8 ;
/*0210*/  MUFU.RSQ R13, R13 ;
/*0220*/  MUFU.RSQ R12, R12 ;
/*0230*/  MUFU.RSQ R9, R9 ;
/*0240*/  MUFU.RSQ R7, R7 ;
/*0250*/  MUFU.RSQ R6, R6 ;
/*0260*/  MUFU.RSQ R17, R11 ;
/*0270*/  MUFU.RSQ R18, R10 ;
/*0280*/  MUFU.RSQ R14, R8 ;
/*0290*/  MUFU.RSQ R15, R13 ;
/*02a0*/  MUFU.RSQ R16, R12 ;
/*02b0*/  MUFU.RSQ R19, R9 ;
/*02c0*/  MUFU.RSQ R20, R7 ;
/*02d0*/  MUFU.RSQ R21, R6 ;
/*02e0*/  MUFU.RSQ R17, R17 ;
/*02f0*/  MUFU.RSQ R18, R18 ;
/*0300*/  MUFU.RSQ R14, R14 ;
/*0310*/  MUFU.RSQ R15, R15 ;
/*0320*/  MUFU.RSQ R16, R16 ;
/*0330*/  MUFU.RSQ R19, R19 ;
/*0340*/  MUFU.RSQ R20, R20 ;
/*0350*/  MUFU.RSQ R21, R21 ;
/*0360*/  MUFU.RSQ R9, R17 ;
/*0370*/  MUFU.RSQ R10, R18 ;
/*0380*/  MUFU.RSQ R8, R14 ;
/*0390*/  MUFU.RSQ R7, R15 ;
/*03a0*/  MUFU.RSQ R6, R16 ;
/*03b0*/  MUFU.RSQ R11, R19 ;
/*03c0*/  MUFU.RSQ R12, R20 ;
/*03d0*/  MUFU.RSQ R13, R21 ;
/*03e0*/  MUFU.RSQ R9, R9 ;
/*03f0*/  MUFU.RSQ R10, R10 ;
/*0400*/  MUFU.RSQ R8, R8 ;
/*0410*/  MUFU.RSQ R7, R7 ;
/*0420*/  MUFU.RSQ R6, R6 ;
/*0430*/  MUFU.RSQ R11, R11 ;
/*0440*/  MUFU.RSQ R12, R12 ;
/*0450*/  MUFU.RSQ R13, R13 ;
/*0460*/  MUFU.RSQ R17, R9 ;
/*0470*/  MUFU.RSQ R18, R10 ;
/*0480*/  MUFU.RSQ R14, R8 ;
/*0490*/  MUFU.RSQ R15, R7 ;
/*04a0*/  MUFU.RSQ R16, R6 ;
/*04b0*/  MUFU.RSQ R19, R11 ;
/*04c0*/  MUFU.RSQ R20, R12 ;
/*04d0*/  MUFU.RSQ R21, R13 ;
/*04e0*/  MUFU.RSQ R17, R17 ;
/*04f0*/  MUFU.RSQ R18, R18 ;
/*0500*/  MUFU.RSQ R14, R14 ;
/*0510*/  MUFU.RSQ R15, R15 ;
/*0520*/  MUFU.RSQ R16, R16 ;
/*0530*/  MUFU.RSQ R19, R19 ;
/*0540*/  MUFU.RSQ R20, R20 ;
/*0550*/  MUFU.RSQ R21, R21 ;
/*0560*/  MUFU.RSQ R9, R17 ;
/*0570*/  MUFU.RSQ R10, R18 ;
/*0580*/  MUFU.RSQ R6, R14 ;
/*0590*/  MUFU.RSQ R7, R15 ;
/*05a0*/  MUFU.RSQ R8, R16 ;
/*05b0*/  MUFU.RSQ R11, R19 ;
/*05c0*/  MUFU.RSQ R12, R20 ;
/*05d0*/  MUFU.RSQ R13, R21 ;
/*05e0*/  MUFU.RSQ R9, R9 ;
/*05f0*/  MUFU.RSQ R10, R10 ;
/*0600*/  MUFU.RSQ R6, R6 ;
/*0610*/  MUFU.RSQ R7, R7 ;
/*0620*/  MUFU.RSQ R8, R8 ;
/*0630*/  MUFU.RSQ R11, R11 ;
/*0640*/  MUFU.RSQ R12, R12 ;
/*0650*/  MUFU.RSQ R13, R13 ;
/*0660*/  MUFU.RSQ R17, R9 ;
/*0670*/  MUFU.RSQ R18, R10 ;
/*0680*/  MUFU.RSQ R14, R6 ;
/*0690*/  MUFU.RSQ R15, R7 ;
/*06a0*/  MUFU.RSQ R16, R8 ;
/*06b0*/  MUFU.RSQ R19, R11 ;
/*06c0*/  MUFU.RSQ R20, R12 ;
/*06d0*/  MUFU.RSQ R21, R13 ;
/*06e0*/  MUFU.RSQ R17, R17 ;
/*06f0*/  MUFU.RSQ R18, R18 ;
/*0700*/  MUFU.RSQ R14, R14 ;
/*0710*/  MUFU.RSQ R15, R15 ;
/*0720*/  MUFU.RSQ R16, R16 ;
/*0730*/  MUFU.RSQ R19, R19 ;
/*0740*/  MUFU.RSQ R20, R20 ;
/*0750*/  MUFU.RSQ R21, R21 ;
/*0760*/  MUFU.RSQ R9, R17 ;
/*0770*/  MUFU.RSQ R10, R18 ;
/*0780*/  MUFU.RSQ R6, R14 ;
/*0790*/  MUFU.RSQ R7, R15 ;
/*07a0*/  MUFU.RSQ R8, R16 ;
/*07b0*/  MUFU.RSQ R11, R19 ;
/*07c0*/  MUFU.RSQ R12, R20 ;
/*07d0*/  MUFU.RSQ R13, R21 ;
/*07e0*/  MUFU.RSQ R9, R9 ;
/*07f0*/  MUFU.RSQ R10, R10 ;
/*0800*/  MUFU.RSQ R6, R6 ;
/*0810*/  MUFU.RSQ R7, R7 ;
/*0820*/  MUFU.RSQ R8, R8 ;
/*0830*/  MUFU.RSQ R11, R11 ;
/*0840*/  MUFU.RSQ R12, R12 ;
/*0850*/  MUFU.RSQ R13, R13 ;
/*0860*/  MUFU.RSQ R17, R9 ;
/*0870*/  MUFU.RSQ R18, R10 ;
/*0880*/  MUFU.RSQ R14, R6 ;
/*0890*/  MUFU.RSQ R15, R7 ;
/*08a0*/  MUFU.RSQ R16, R8 ;
/*08b0*/  MUFU.RSQ R19, R11 ;
/*08c0*/  MUFU.RSQ R20, R12 ;
/*08d0*/  MUFU.RSQ R21, R13 ;
/*08e0*/  MUFU.RSQ R17, R17 ;
/*08f0*/  MUFU.RSQ R18, R18 ;
/*0900*/  MUFU.RSQ R14, R14 ;
/*0910*/  MUFU.RSQ R15, R15 ;
/*0920*/  MUFU.RSQ R16, R16 ;
/*0930*/  MUFU.RSQ R19, R19 ;
/*0940*/  MUFU.RSQ R20, R20 ;
/*0950*/  MUFU.RSQ R21, R21 ;
/*0960*/  MUFU.RSQ R22, R17 ;
/*0970*/  MUFU.RSQ R24, R18 ;
/*0980*/  MUFU.RSQ R8, R14 ;
/*0990*/  MOV R11, R22 ;
/*09a0*/  MUFU.RSQ R13, R15 ;
/*09b0*/  IMAD.MOV.U32 R10, RZ, RZ, R24 ;
/*09c0*/  MUFU.RSQ R12, R16 ;
/*09d0*/  MUFU.RSQ R9, R19 ;
/*09e0*/  MUFU.RSQ R7, R20 ;
/*09f0*/  MUFU.RSQ R6, R21 ;
/*0a00*/  @P1 BRA 0x1c0 ;
```

### the asynchronous copy group counter -- wait_group 0, one copy in flight

```
kernel              async_group_wait0
mechanism           a warp tracks a bounded number of closed asynchronous copy groups and a wait releases when at most its operand remain, so the operand decides how many copies may be in flight and therefore what one copy costs
owning spec         spec-05 section 5
measured            cycles per asynchronous copy issued by one warp = 54.877, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per asynchronous copy issued by one warp = 39 [ampere-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            112388.0000 cycles over 2048 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              31 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0250*/  IMAD.MOV.U32 R10, RZ, RZ, RZ ;
/*0260*/  @!PT LDS RZ, [RZ] ;
/*0270*/  @!PT LDS RZ, [RZ] ;
/*0280*/  @!PT LDS RZ, [RZ] ;
/*0290*/  LDGSTS.E [R5], [R6.64] ;
/*02a0*/  IADD3 R10, R10, 0x1, RZ ;
/*02b0*/  LDGDEPBAR ;
/*02c0*/  ISETP.NE.AND P1, PT, R10, 0x100, PT ;
/*02d0*/  DEPBAR.LE SB0, 0x0 ;
/*02e0*/  LDGSTS.E [R5+0x80], [R6.64+0x80] ;
/*02f0*/  LDGDEPBAR ;
/*0300*/  DEPBAR.LE SB0, 0x0 ;
/*0310*/  LDGSTS.E [R5+0x100], [R6.64+0x100] ;
/*0320*/  LDGDEPBAR ;
/*0330*/  DEPBAR.LE SB0, 0x0 ;
/*0340*/  LDGSTS.E [R5+0x180], [R6.64+0x180] ;
/*0350*/  LDGDEPBAR ;
/*0360*/  DEPBAR.LE SB0, 0x0 ;
/*0370*/  LDGSTS.E [R5+0x200], [R6.64+0x200] ;
/*0380*/  LDGDEPBAR ;
/*0390*/  DEPBAR.LE SB0, 0x0 ;
/*03a0*/  LDGSTS.E [R5+0x280], [R6.64+0x280] ;
/*03b0*/  LDGDEPBAR ;
/*03c0*/  DEPBAR.LE SB0, 0x0 ;
/*03d0*/  LDGSTS.E [R5+0x300], [R6.64+0x300] ;
/*03e0*/  LDGDEPBAR ;
/*03f0*/  DEPBAR.LE SB0, 0x0 ;
/*0400*/  LDGSTS.E [R5+0x380], [R6.64+0x380] ;
/*0410*/  LDGDEPBAR ;
/*0420*/  DEPBAR.LE SB0, 0x0 ;
/*0430*/  @P1 BRA 0x260 ;
```

### the asynchronous copy group counter -- wait_group 1, two copies in flight

```
kernel              async_group_wait1
mechanism           a warp tracks a bounded number of closed asynchronous copy groups and a wait releases when at most its operand remain, so the operand decides how many copies may be in flight and therefore what one copy costs
owning spec         spec-05 section 5
measured            cycles per asynchronous copy issued by one warp = 28.377, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per asynchronous copy issued by one warp = 20 [ampere-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            58116.0000 cycles over 2048 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              31 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0250*/  IMAD.MOV.U32 R10, RZ, RZ, RZ ;
/*0260*/  @!PT LDS RZ, [RZ] ;
/*0270*/  @!PT LDS RZ, [RZ] ;
/*0280*/  @!PT LDS RZ, [RZ] ;
/*0290*/  LDGSTS.E [R5], [R6.64] ;
/*02a0*/  IADD3 R10, R10, 0x1, RZ ;
/*02b0*/  LDGDEPBAR ;
/*02c0*/  ISETP.NE.AND P1, PT, R10, 0x100, PT ;
/*02d0*/  DEPBAR.LE SB0, 0x1 ;
/*02e0*/  LDGSTS.E [R5+0x80], [R6.64+0x80] ;
/*02f0*/  LDGDEPBAR ;
/*0300*/  DEPBAR.LE SB0, 0x1 ;
/*0310*/  LDGSTS.E [R5+0x100], [R6.64+0x100] ;
/*0320*/  LDGDEPBAR ;
/*0330*/  DEPBAR.LE SB0, 0x1 ;
/*0340*/  LDGSTS.E [R5+0x180], [R6.64+0x180] ;
/*0350*/  LDGDEPBAR ;
/*0360*/  DEPBAR.LE SB0, 0x1 ;
/*0370*/  LDGSTS.E [R5+0x200], [R6.64+0x200] ;
/*0380*/  LDGDEPBAR ;
/*0390*/  DEPBAR.LE SB0, 0x1 ;
/*03a0*/  LDGSTS.E [R5+0x280], [R6.64+0x280] ;
/*03b0*/  LDGDEPBAR ;
/*03c0*/  DEPBAR.LE SB0, 0x1 ;
/*03d0*/  LDGSTS.E [R5+0x300], [R6.64+0x300] ;
/*03e0*/  LDGDEPBAR ;
/*03f0*/  DEPBAR.LE SB0, 0x1 ;
/*0400*/  LDGSTS.E [R5+0x380], [R6.64+0x380] ;
/*0410*/  LDGDEPBAR ;
/*0420*/  DEPBAR.LE SB0, 0x1 ;
/*0430*/  @P1 BRA 0x260 ;
```

### the asynchronous copy group counter -- wait_group 3, four copies in flight

```
kernel              async_group_wait3
mechanism           a warp tracks a bounded number of closed asynchronous copy groups and a wait releases when at most its operand remain, so the operand decides how many copies may be in flight and therefore what one copy costs
owning spec         spec-05 section 5
measured            cycles per asynchronous copy issued by one warp = 15.127, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per asynchronous copy issued by one warp = 10 [ampere-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            30980.0000 cycles over 2048 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              31 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0250*/  IMAD.MOV.U32 R10, RZ, RZ, RZ ;
/*0260*/  @!PT LDS RZ, [RZ] ;
/*0270*/  @!PT LDS RZ, [RZ] ;
/*0280*/  @!PT LDS RZ, [RZ] ;
/*0290*/  LDGSTS.E [R5], [R6.64] ;
/*02a0*/  IADD3 R10, R10, 0x1, RZ ;
/*02b0*/  LDGDEPBAR ;
/*02c0*/  ISETP.NE.AND P1, PT, R10, 0x100, PT ;
/*02d0*/  DEPBAR.LE SB0, 0x3 ;
/*02e0*/  LDGSTS.E [R5+0x80], [R6.64+0x80] ;
/*02f0*/  LDGDEPBAR ;
/*0300*/  DEPBAR.LE SB0, 0x3 ;
/*0310*/  LDGSTS.E [R5+0x100], [R6.64+0x100] ;
/*0320*/  LDGDEPBAR ;
/*0330*/  DEPBAR.LE SB0, 0x3 ;
/*0340*/  LDGSTS.E [R5+0x180], [R6.64+0x180] ;
/*0350*/  LDGDEPBAR ;
/*0360*/  DEPBAR.LE SB0, 0x3 ;
/*0370*/  LDGSTS.E [R5+0x200], [R6.64+0x200] ;
/*0380*/  LDGDEPBAR ;
/*0390*/  DEPBAR.LE SB0, 0x3 ;
/*03a0*/  LDGSTS.E [R5+0x280], [R6.64+0x280] ;
/*03b0*/  LDGDEPBAR ;
/*03c0*/  DEPBAR.LE SB0, 0x3 ;
/*03d0*/  LDGSTS.E [R5+0x300], [R6.64+0x300] ;
/*03e0*/  LDGDEPBAR ;
/*03f0*/  DEPBAR.LE SB0, 0x3 ;
/*0400*/  LDGSTS.E [R5+0x380], [R6.64+0x380] ;
/*0410*/  LDGDEPBAR ;
/*0420*/  DEPBAR.LE SB0, 0x3 ;
/*0430*/  @P1 BRA 0x260 ;
```

### the asynchronous copy group counter -- wait_group 7, eight copies in flight

```
kernel              async_group_wait7
mechanism           a warp tracks a bounded number of closed asynchronous copy groups and a wait releases when at most its operand remain, so the operand decides how many copies may be in flight and therefore what one copy costs
owning spec         spec-05 section 5
measured            cycles per asynchronous copy issued by one warp = 11.252, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per asynchronous copy issued by one warp = 8, bound a floor of three instructions a copy and not a division of the latency [assumed]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            23044.0000 cycles over 2048 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              31 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0250*/  IMAD.MOV.U32 R10, RZ, RZ, RZ ;
/*0260*/  @!PT LDS RZ, [RZ] ;
/*0270*/  @!PT LDS RZ, [RZ] ;
/*0280*/  @!PT LDS RZ, [RZ] ;
/*0290*/  LDGSTS.E [R5], [R6.64] ;
/*02a0*/  IADD3 R10, R10, 0x1, RZ ;
/*02b0*/  LDGDEPBAR ;
/*02c0*/  ISETP.NE.AND P1, PT, R10, 0x100, PT ;
/*02d0*/  DEPBAR.LE SB0, 0x7 ;
/*02e0*/  LDGSTS.E [R5+0x80], [R6.64+0x80] ;
/*02f0*/  LDGDEPBAR ;
/*0300*/  DEPBAR.LE SB0, 0x7 ;
/*0310*/  LDGSTS.E [R5+0x100], [R6.64+0x100] ;
/*0320*/  LDGDEPBAR ;
/*0330*/  DEPBAR.LE SB0, 0x7 ;
/*0340*/  LDGSTS.E [R5+0x180], [R6.64+0x180] ;
/*0350*/  LDGDEPBAR ;
/*0360*/  DEPBAR.LE SB0, 0x7 ;
/*0370*/  LDGSTS.E [R5+0x200], [R6.64+0x200] ;
/*0380*/  LDGDEPBAR ;
/*0390*/  DEPBAR.LE SB0, 0x7 ;
/*03a0*/  LDGSTS.E [R5+0x280], [R6.64+0x280] ;
/*03b0*/  LDGDEPBAR ;
/*03c0*/  DEPBAR.LE SB0, 0x7 ;
/*03d0*/  LDGSTS.E [R5+0x300], [R6.64+0x300] ;
/*03e0*/  LDGDEPBAR ;
/*03f0*/  DEPBAR.LE SB0, 0x7 ;
/*0400*/  LDGSTS.E [R5+0x380], [R6.64+0x380] ;
/*0410*/  LDGDEPBAR ;
/*0420*/  DEPBAR.LE SB0, 0x7 ;
/*0430*/  @P1 BRA 0x260 ;
```

### dependence through the barriers -- 32-bit shared load chase

```
kernel              barrier_dependence_shared_32
mechanism           a variable-latency instruction carries no stall count, so its consumer waits on the dependence counter the compiler assigned it, and a chain of loads whose address is the previous load's returned value issues at the rate that counter is released
owning spec         spec-04 section 5.4 with spec-05 section 4
measured            cycles per dependent load issued by one warp = 24.000, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per dependent load issued by one warp = 24 [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            196607.0000 cycles over 8192 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              36 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*01f0*/  IMAD.MOV.U32 R5, RZ, RZ, RZ ;
/*0200*/  LDS R6, [R6] ;
/*0210*/  IADD3 R5, R5, 0x1, RZ ;
/*0220*/  ISETP.NE.AND P1, PT, R5, 0x100, PT ;
/*0230*/  LDS R7, [R6] ;
/*0240*/  LDS R7, [R7] ;
/*0250*/  LDS R8, [R7] ;
/*0260*/  LDS R8, [R8] ;
/*0270*/  LDS R9, [R8] ;
/*0280*/  LDS R9, [R9] ;
/*0290*/  LDS R10, [R9] ;
/*02a0*/  LDS R10, [R10] ;
/*02b0*/  LDS R11, [R10] ;
/*02c0*/  LDS R11, [R11] ;
/*02d0*/  LDS R12, [R11] ;
/*02e0*/  LDS R12, [R12] ;
/*02f0*/  LDS R6, [R12] ;
/*0300*/  LDS R6, [R6] ;
/*0310*/  LDS R7, [R6] ;
/*0320*/  LDS R7, [R7] ;
/*0330*/  LDS R8, [R7] ;
/*0340*/  LDS R8, [R8] ;
/*0350*/  LDS R9, [R8] ;
/*0360*/  LDS R9, [R9] ;
/*0370*/  LDS R10, [R9] ;
/*0380*/  LDS R10, [R10] ;
/*0390*/  LDS R11, [R10] ;
/*03a0*/  LDS R11, [R11] ;
/*03b0*/  LDS R12, [R11] ;
/*03c0*/  LDS R12, [R12] ;
/*03d0*/  LDS R13, [R12] ;
/*03e0*/  LDS R13, [R13] ;
/*03f0*/  LDS R7, [R13] ;
/*0400*/  LDS R7, [R7] ;
/*0410*/  LDS R6, [R7] ;
/*0420*/  @P1 BRA 0x200 ;
```

### dependence through the barriers -- 64-bit global load chase in L1

```
kernel              barrier_dependence_global_64
mechanism           a variable-latency instruction carries no stall count, so its consumer waits on the dependence counter the compiler assigned it, and a chain of loads whose address is the previous load's returned value issues at the rate that counter is released
owning spec         spec-04 section 5.4 with spec-05 section 4
measured            cycles per dependent load issued by one warp = 36.000, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per dependent load issued by one warp = 34 [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            294911.0000 cycles over 8192 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              36 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0200*/  IMAD.MOV.U32 R4, RZ, RZ, RZ ;
/*0210*/  LDG.E.64 R8, [R8.64] ;
/*0220*/  LDG.E.64 R8, [R8.64] ;
/*0230*/  LDG.E.64 R10, [R8.64] ;
/*0240*/  LDG.E.64 R10, [R10.64] ;
/*0250*/  LDG.E.64 R12, [R10.64] ;
/*0260*/  LDG.E.64 R12, [R12.64] ;
/*0270*/  LDG.E.64 R14, [R12.64] ;
/*0280*/  LDG.E.64 R14, [R14.64] ;
/*0290*/  LDG.E.64 R16, [R14.64] ;
/*02a0*/  LDG.E.64 R16, [R16.64] ;
/*02b0*/  LDG.E.64 R18, [R16.64] ;
/*02c0*/  LDG.E.64 R18, [R18.64] ;
/*02d0*/  LDG.E.64 R20, [R18.64] ;
/*02e0*/  LDG.E.64 R20, [R20.64] ;
/*02f0*/  LDG.E.64 R8, [R20.64] ;
/*0300*/  LDG.E.64 R8, [R8.64] ;
/*0310*/  LDG.E.64 R10, [R8.64] ;
/*0320*/  LDG.E.64 R10, [R10.64] ;
/*0330*/  LDG.E.64 R12, [R10.64] ;
/*0340*/  LDG.E.64 R12, [R12.64] ;
/*0350*/  LDG.E.64 R14, [R12.64] ;
/*0360*/  LDG.E.64 R14, [R14.64] ;
/*0370*/  LDG.E.64 R16, [R14.64] ;
/*0380*/  LDG.E.64 R16, [R16.64] ;
/*0390*/  LDG.E.64 R18, [R16.64] ;
/*03a0*/  LDG.E.64 R18, [R18.64] ;
/*03b0*/  LDG.E.64 R20, [R18.64] ;
/*03c0*/  LDG.E.64 R20, [R20.64] ;
/*03d0*/  LDG.E.64 R22, [R20.64] ;
/*03e0*/  LDG.E.64 R22, [R22.64] ;
/*03f0*/  LDG.E.64 R8, [R22.64] ;
/*0400*/  IADD3 R4, R4, 0x1, RZ ;
/*0410*/  ISETP.NE.AND P1, PT, R4, 0x100, PT ;
/*0420*/  LDG.E.64 R8, [R8.64] ;
/*0430*/  @P1 BRA 0x210 ;
```

### MMA and non-MMA co-issue -- no FFMA, the interval on its own

```
kernel              co_issue_ffma00
mechanism           the tensor pipe and a fixed-latency pipe of the same sub-core both hold instructions at once, so a non-matrix instruction issued while the tensor pipe is busy costs the issue slot it takes and nothing more until those slots exceed the matrix instruction's interval
owning spec         spec-06 section 6
measured            cycles per MMA issued by one warp carrying a fixed number of FFMA with it = 8.049, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per MMA issued by one warp carrying a fixed number of FFMA with it = 8 [ada-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            65937.0000 cycles over 8192 operations and 128 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              84 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0180*/  IMAD.MOV.U32 R3, RZ, RZ, RZ ;
/*0190*/  MOV R6, R7.reuse ;
/*01a0*/  IMAD.MOV.U32 R9, RZ, RZ, R7.reuse ;
/*01b0*/  MOV R8, R7.reuse ;
/*01c0*/  IMAD.MOV.U32 R11, RZ, RZ, R7.reuse ;
/*01d0*/  MOV R10, R7.reuse ;
/*01e0*/  IMAD.MOV.U32 R13, RZ, RZ, R7.reuse ;
/*01f0*/  MOV R12, R7.reuse ;
/*0200*/  IMAD.MOV.U32 R14, RZ, RZ, R7.reuse ;
/*0210*/  MOV R15, R7.reuse ;
/*0220*/  IMAD.MOV.U32 R16, RZ, RZ, R7.reuse ;
/*0230*/  MOV R17, R7.reuse ;
/*0240*/  IMAD.MOV.U32 R18, RZ, RZ, R7.reuse ;
/*0250*/  MOV R19, R7.reuse ;
/*0260*/  IMAD.MOV.U32 R20, RZ, RZ, R7 ;
/*0270*/  MOV R21, R7 ;
/*0280*/  HMMA.1688.F16 R12, R4, R23, R12 ;
/*0290*/  IADD3 R3, R3, 0x8, RZ ;
/*02a0*/  HMMA.1688.F16 R10, R4, R23, R10 ;
/*02b0*/  ISETP.NE.AND P1, PT, R3, 0x400, PT ;
/*02c0*/  HMMA.1688.F16 R8, R4.reuse, R23.reuse, R8 ;
/*02d0*/  HMMA.1688.F16 R6, R4.reuse, R23.reuse, R6 ;
/*02e0*/  HMMA.1688.F16 R14, R4.reuse, R23.reuse, R14 ;
/*02f0*/  HMMA.1688.F16 R16, R4.reuse, R23.reuse, R16 ;
/*0300*/  HMMA.1688.F16 R18, R4.reuse, R23.reuse, R18 ;
/*0310*/  HMMA.1688.F16 R20, R4.reuse, R23.reuse, R20 ;
/*0320*/  HMMA.1688.F16 R12, R4.reuse, R23.reuse, R12 ;
/*0330*/  HMMA.1688.F16 R10, R4.reuse, R23.reuse, R10 ;
/*0340*/  HMMA.1688.F16 R8, R4.reuse, R23.reuse, R8 ;
/*0350*/  HMMA.1688.F16 R6, R4.reuse, R23.reuse, R6 ;
/*0360*/  HMMA.1688.F16 R14, R4.reuse, R23.reuse, R14 ;
/*0370*/  HMMA.1688.F16 R16, R4.reuse, R23.reuse, R16 ;
/*0380*/  HMMA.1688.F16 R18, R4.reuse, R23.reuse, R18 ;
/*0390*/  HMMA.1688.F16 R20, R4.reuse, R23.reuse, R20 ;
/*03a0*/  HMMA.1688.F16 R12, R4.reuse, R23.reuse, R12 ;
/*03b0*/  HMMA.1688.F16 R10, R4.reuse, R23.reuse, R10 ;
/*03c0*/  HMMA.1688.F16 R8, R4.reuse, R23.reuse, R8 ;
/*03d0*/  HMMA.1688.F16 R6, R4.reuse, R23.reuse, R6 ;
/*03e0*/  HMMA.1688.F16 R14, R4.reuse, R23.reuse, R14 ;
/*03f0*/  HMMA.1688.F16 R16, R4.reuse, R23.reuse, R16 ;
/*0400*/  HMMA.1688.F16 R18, R4.reuse, R23.reuse, R18 ;
/*0410*/  HMMA.1688.F16 R20, R4.reuse, R23.reuse, R20 ;
/*0420*/  HMMA.1688.F16 R12, R4.reuse, R23.reuse, R12 ;
/*0430*/  HMMA.1688.F16 R10, R4.reuse, R23.reuse, R10 ;
/*0440*/  HMMA.1688.F16 R8, R4.reuse, R23.reuse, R8 ;
/*0450*/  HMMA.1688.F16 R6, R4.reuse, R23.reuse, R6 ;
/*0460*/  HMMA.1688.F16 R14, R4.reuse, R23.reuse, R14 ;
/*0470*/  HMMA.1688.F16 R16, R4.reuse, R23.reuse, R16 ;
/*0480*/  HMMA.1688.F16 R18, R4.reuse, R23.reuse, R18 ;
/*0490*/  HMMA.1688.F16 R20, R4.reuse, R23.reuse, R20 ;
/*04a0*/  HMMA.1688.F16 R12, R4.reuse, R23.reuse, R12 ;
/*04b0*/  HMMA.1688.F16 R10, R4.reuse, R23.reuse, R10 ;
/*04c0*/  HMMA.1688.F16 R8, R4.reuse, R23.reuse, R8 ;
/*04d0*/  HMMA.1688.F16 R6, R4.reuse, R23.reuse, R6 ;
/*04e0*/  HMMA.1688.F16 R14, R4.reuse, R23.reuse, R14 ;
/*04f0*/  HMMA.1688.F16 R16, R4.reuse, R23.reuse, R16 ;
/*0500*/  HMMA.1688.F16 R18, R4.reuse, R23.reuse, R18 ;
/*0510*/  HMMA.1688.F16 R20, R4.reuse, R23.reuse, R20 ;
/*0520*/  HMMA.1688.F16 R12, R4.reuse, R23.reuse, R12 ;
/*0530*/  HMMA.1688.F16 R10, R4.reuse, R23.reuse, R10 ;
/*0540*/  HMMA.1688.F16 R8, R4.reuse, R23.reuse, R8 ;
/*0550*/  HMMA.1688.F16 R6, R4.reuse, R23.reuse, R6 ;
/*0560*/  HMMA.1688.F16 R14, R4.reuse, R23.reuse, R14 ;
/*0570*/  HMMA.1688.F16 R16, R4.reuse, R23.reuse, R16 ;
/*0580*/  HMMA.1688.F16 R18, R4.reuse, R23.reuse, R18 ;
/*0590*/  HMMA.1688.F16 R20, R4.reuse, R23.reuse, R20 ;
/*05a0*/  HMMA.1688.F16 R12, R4.reuse, R23.reuse, R12 ;
/*05b0*/  HMMA.1688.F16 R10, R4.reuse, R23.reuse, R10 ;
/*05c0*/  HMMA.1688.F16 R8, R4.reuse, R23.reuse, R8 ;
/*05d0*/  HMMA.1688.F16 R6, R4.reuse, R23.reuse, R6 ;
/*05e0*/  HMMA.1688.F16 R14, R4.reuse, R23.reuse, R14 ;
/*05f0*/  HMMA.1688.F16 R16, R4.reuse, R23.reuse, R16 ;
/*0600*/  HMMA.1688.F16 R18, R4.reuse, R23.reuse, R18 ;
/*0610*/  HMMA.1688.F16 R20, R4.reuse, R23.reuse, R20 ;
/*0620*/  HMMA.1688.F16 R12, R4.reuse, R23.reuse, R12 ;
/*0630*/  HMMA.1688.F16 R10, R4.reuse, R23.reuse, R10 ;
/*0640*/  HMMA.1688.F16 R8, R4.reuse, R23.reuse, R8 ;
/*0650*/  HMMA.1688.F16 R6, R4.reuse, R23.reuse, R6 ;
/*0660*/  HMMA.1688.F16 R14, R4.reuse, R23.reuse, R14 ;
/*0670*/  HMMA.1688.F16 R16, R4.reuse, R23.reuse, R16 ;
/*0680*/  HMMA.1688.F16 R18, R4.reuse, R23.reuse, R18 ;
/*0690*/  HMMA.1688.F16 R20, R4, R23, R20 ;
/*06a0*/  @P1 BRA 0x280 ;
/*06b0*/  NOP ;
```

### MMA and non-MMA co-issue -- 4 FFMA per MMA

```
kernel              co_issue_ffma04
mechanism           the tensor pipe and a fixed-latency pipe of the same sub-core both hold instructions at once, so a non-matrix instruction issued while the tensor pipe is busy costs the issue slot it takes and nothing more until those slots exceed the matrix instruction's interval
owning spec         spec-06 section 6
measured            cycles per MMA issued by one warp carrying a fixed number of FFMA with it = 10.432, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per MMA issued by one warp carrying a fixed number of FFMA with it = 9.27 [sass-derived]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            85462.0000 cycles over 8192 operations and 128 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              354 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*01e0*/  R2UR UR5, R37 ;
/*01f0*/  IADD3 R23, R37.reuse, 0x7, RZ ;
/*0200*/  UMOV UR4, URZ ;
/*0210*/  IADD3 R29, R37.reuse, 0x6, RZ ;
/*0220*/  IADD3 R27, R37.reuse, 0x5, RZ ;
/*0230*/  IADD3 R25, R37.reuse, 0x4, RZ ;
/*0240*/  R2UR UR8, R8 ;
/*0250*/  IADD3 R35, R37.reuse, 0x3, RZ ;
/*0260*/  IADD3 R33, R37, 0x2, RZ ;
/*0270*/  IADD3 R31, R37, 0x1, RZ ;
/*0280*/  MOV R2, R7.reuse ;
/*0290*/  R2UR UR9, R9 ;
/*02a0*/  MOV R6, R7.reuse ;
/*02b0*/  MOV R8, R7.reuse ;
/*02c0*/  MOV R11, R7.reuse ;
/*02d0*/  MOV R10, R7 ;
/*02e0*/  MOV R9, R7.reuse ;
/*02f0*/  MOV R13, R7.reuse ;
/*0300*/  MOV R12, R7.reuse ;
/*0310*/  MOV R15, R7.reuse ;
/*0320*/  MOV R14, R7.reuse ;
/*0330*/  MOV R17, R7 ;
/*0340*/  MOV R16, R7.reuse ;
/*0350*/  MOV R19, R7.reuse ;
/*0360*/  MOV R18, R7.reuse ;
/*0370*/  MOV R21, R7.reuse ;
/*0380*/  MOV R20, R7 ;
/*0390*/  FFMA R31, R31, UR5, R2.reuse ;
/*03a0*/  FFMA R33, R33, UR5, R2.reuse ;
/*03b0*/  FFMA R25, R25, UR5, R2.reuse ;
/*03c0*/  FFMA R27, R27, UR5, R2.reuse ;
/*03d0*/  FFMA R37, R37, UR5, R2.reuse ;
/*03e0*/  FFMA R29, R29, UR5, R2.reuse ;
/*03f0*/  FFMA R22, R23, UR5, R2.reuse ;
/*0400*/  FFMA R35, R35, UR5, R2.reuse ;
/*0410*/  FFMA R23, R31, UR5, R2.reuse ;
/*0420*/  FFMA R33, R33, UR5, R2.reuse ;
/*0430*/  FFMA R31, R25, UR5, R2.reuse ;
/*0440*/  FFMA R24, R27, UR5, R2.reuse ;
/*0450*/  FFMA R29, R29, UR5, R2.reuse ;
/*0460*/  FFMA R37, R37, UR5, R2.reuse ;
/*0470*/  FFMA R35, R35, UR5, R2.reuse ;
/*0480*/  FFMA R27, R22, UR5, R2.reuse ;
/*0490*/  FFMA R25, R33, UR5, R2.reuse ;
/*04a0*/  FFMA R31, R31, UR5, R2.reuse ;
/*04b0*/  FFMA R33, R24, UR5, R2.reuse ;
/*04c0*/  FFMA R29, R29, UR5, R2.reuse ;
/*04d0*/  FFMA R37, R37, UR5, R2.reuse ;
/*04e0*/  FFMA R35, R35, UR5, R2.reuse ;
/*04f0*/  FFMA R27, R27, UR5, R2.reuse ;
/*0500*/  FFMA R23, R23, UR5, R2.reuse ;
/*0510*/  FFMA R31, R31, UR5, R2.reuse ;
/*0520*/  FFMA R33, R33, UR5, R2.reuse ;
/*0530*/  FFMA R29, R29, UR5, R2.reuse ;
/*0540*/  FFMA R37, R37, UR5, R2.reuse ;
/*0550*/  FFMA R35, R35, UR5, R2.reuse ;
/*0560*/  FFMA R27, R27, UR5, R2.reuse ;
/*0570*/  FFMA R24, R25, UR5, R2.reuse ;
/*0580*/  FFMA R22, R23, UR5, R2.reuse ;
/*0590*/  FFMA R31, R31, UR5, R2.reuse ;
/*05a0*/  FFMA R33, R33, UR5, R2.reuse ;
/*05b0*/  FFMA R23, R37, UR5, R2.reuse ;
/*05c0*/  FFMA R29, R29, UR5, R2.reuse ;
/*05d0*/  FFMA R37, R24, UR5, R2.reuse ;
/*05e0*/  FFMA R35, R35, UR5, R2.reuse ;
/*05f0*/  FFMA R27, R27, UR5, R2.reuse ;
/*0600*/  FFMA R25, R22, UR5, R2.reuse ;
/*0610*/  FFMA R31, R31, UR5, R2.reuse ;
/*0620*/  FFMA R33, R33, UR5, R2.reuse ;
/*0630*/  FFMA R29, R29, UR5, R2.reuse ;
/*0640*/  FFMA R37, R37, UR5, R2.reuse ;
/*0650*/  FFMA R35, R35, UR5, R2.reuse ;
/*0660*/  FFMA R27, R27, UR5, R2.reuse ;
/*0670*/  FFMA R25, R25, UR5, R2.reuse ;
/*0680*/  FFMA R23, R23, UR5, R2.reuse ;
/*0690*/  FFMA R31, R31, UR5, R2.reuse ;
/*06a0*/  FFMA R33, R33, UR5, R2.reuse ;
/*06b0*/  FFMA R29, R29, UR5, R2.reuse ;
/*06c0*/  FFMA R37, R37, UR5, R2.reuse ;
/*06d0*/  FFMA R35, R35, UR5, R2.reuse ;
/*06e0*/  FFMA R27, R27, UR5, R2.reuse ;
/*06f0*/  FFMA R23, R23, UR5, R2.reuse ;
/*0700*/  FFMA R25, R25, UR5, R2.reuse ;
/*0710*/  FFMA R31, R31, UR5, R2.reuse ;
/*0720*/  FFMA R33, R33, UR5, R2.reuse ;
/*0730*/  FFMA R29, R29, UR5, R2.reuse ;
/*0740*/  FFMA R35, R35, UR5, R2.reuse ;
/*0750*/  FFMA R27, R27, UR5, R2.reuse ;
/*0760*/  FFMA R37, R37, UR5, R2.reuse ;
/*0770*/  FFMA R23, R23, UR5, R2.reuse ;
/*0780*/  FFMA R25, R25, UR5, R2.reuse ;
/*0790*/  FFMA R31, R31, UR5, R2.reuse ;
/*07a0*/  FFMA R33, R33, UR5, R2.reuse ;
/*07b0*/  FFMA R29, R29, UR5, R2.reuse ;
/*07c0*/  FFMA R37, R37, UR5, R2.reuse ;
/*07d0*/  FFMA R35, R35, UR5, R2.reuse ;
/*07e0*/  FFMA R22, R27, UR5, R2.reuse ;
/*07f0*/  FFMA R23, R23, UR5, R2.reuse ;
/*0800*/  FFMA R25, R25, UR5, R2.reuse ;
/*0810*/  FFMA R31, R31, UR5, R2.reuse ;
/*0820*/  FFMA R33, R33, UR5, R2.reuse ;
/*0830*/  FFMA R27, R29, UR5, R2.reuse ;
/*0840*/  FFMA R37, R37, UR5, R2.reuse ;
/*0850*/  FFMA R35, R35, UR5, R2.reuse ;
/*0860*/  FFMA R22, R22, UR5, R2.reuse ;
/*0870*/  FFMA R25, R25, UR5, R2.reuse ;
/*0880*/  FFMA R24, R23, UR5, R2.reuse ;
/*0890*/  FFMA R29, R31, UR5, R2.reuse ;
/*08a0*/  FFMA R31, R33, UR5, R2.reuse ;
/*08b0*/  FFMA R33, R27, UR5, R2.reuse ;
/*08c0*/  FFMA R23, R37, UR5, R2.reuse ;
/*08d0*/  FFMA R35, R35, UR5, R2.reuse ;
/*08e0*/  FFMA R27, R22, UR5, R2.reuse ;
/*08f0*/  HMMA.1688.F16 R20, R4.reuse, R3.reuse, R20 ;
/*0900*/  FFMA R37, R24, UR5, R2.reuse ;
/*0910*/  FFMA R22, R25, UR5, R2.reuse ;
/*0920*/  FFMA R25, R35, UR5, R2.reuse ;
/*0930*/  HMMA.1688.F16 R18, R4.reuse, R3.reuse, R18 ;
/*0940*/  FFMA R37, R37, UR5, R2.reuse ;
/*0950*/  FFMA R35, R22, UR5, R2.reuse ;
/*0960*/  FFMA R22, R23, UR5, R2.reuse ;
/*0970*/  HMMA.1688.F16 R16, R4.reuse, R3.reuse, R16 ;
/*0980*/  FFMA R29, R29, UR5, R2.reuse ;
/*0990*/  FFMA R31, R31, UR5, R2.reuse ;
/*09a0*/  FFMA R23, R37, UR5, R2.reuse ;
/*09b0*/  HMMA.1688.F16 R14, R4.reuse, R3.reuse, R14 ;
/*09c0*/  FFMA R33, R33, UR5, R2.reuse ;
/*09d0*/  FFMA R27, R27, UR5, R2.reuse ;
/*09e0*/  FFMA R37, R22, UR5, R2.reuse ;
/*09f0*/  HMMA.1688.F16 R12, R4.reuse, R3.reuse, R12 ;
/*0a00*/  FFMA R22, R25, UR5, R2.reuse ;
/*0a10*/  FFMA R29, R29, UR5, R2.reuse ;
/*0a20*/  FFMA R35, R35, UR5, R2.reuse ;
/*0a30*/  HMMA.1688.F16 R10, R4.reuse, R3.reuse, R10 ;
/*0a40*/  FFMA R24, R31, UR5, R2.reuse ;
/*0a50*/  FFMA R26, R33, UR5, R2.reuse ;
/*0a60*/  FFMA R28, R27, UR5, R2.reuse ;
/*0a70*/  HMMA.1688.F16 R8, R4.reuse, R3.reuse, R8 ;
/*0a80*/  FFMA R27, R22, UR5, R2.reuse ;
/*0a90*/  FFMA R37, R37, UR5, R2.reuse ;
/*0aa0*/  FFMA R31, R29, UR5, R2.reuse ;
/*0ab0*/  HMMA.1688.F16 R6, R4.reuse, R3.reuse, R6 ;
/*0ac0*/  FFMA R25, R35, UR5, R2.reuse ;
/*0ad0*/  FFMA R33, R24, UR5, R2.reuse ;
/*0ae0*/  FFMA R22, R23, UR5, R2.reuse ;
/*0af0*/  HMMA.1688.F16 R20, R4.reuse, R3.reuse, R20 ;
/*0b00*/  FFMA R35, R26, UR5, R2.reuse ;
/*0b10*/  FFMA R29, R27, UR5, R2.reuse ;
/*0b20*/  FFMA R23, R37, UR5, R2.reuse ;
/*0b30*/  HMMA.1688.F16 R18, R4.reuse, R3.reuse, R18 ;
/*0b40*/  FFMA R31, R31, UR5, R2.reuse ;
/*0b50*/  FFMA R33, R33, UR5, R2.reuse ;
/*0b60*/  FFMA R37, R22, UR5, R2.reuse ;
/*0b70*/  HMMA.1688.F16 R16, R4.reuse, R3.reuse, R16 ;
/*0b80*/  FFMA R35, R35, UR5, R2.reuse ;
/*0b90*/  FFMA R22, R25, UR5, R2.reuse ;
/*0ba0*/  FFMA R25, R29, UR5, R2.reuse ;
/*0bb0*/  HMMA.1688.F16 R14, R4.reuse, R3.reuse, R14 ;
/*0bc0*/  FFMA R28, R28, UR5, R2.reuse ;
/*0bd0*/  FFMA R29, R31, UR5, R2.reuse ;
/*0be0*/  FFMA R31, R33, UR5, R2.reuse ;
/*0bf0*/  HMMA.1688.F16 R12, R4.reuse, R3.reuse, R12 ;
/*0c00*/  FFMA R33, R35, UR5, R2.reuse ;
/*0c10*/  FFMA R37, R37, UR5, R2.reuse ;
/*0c20*/  FFMA R35, R22, UR5, R2.reuse ;
/*0c30*/  HMMA.1688.F16 R10, R4.reuse, R3.reuse, R10 ;
/*0c40*/  FFMA R27, R28, UR5, R2.reuse ;
/*0c50*/  FFMA R22, R23, UR5, R2.reuse ;
/*0c60*/  FFMA R23, R37, UR5, R2.reuse ;
/*0c70*/  HMMA.1688.F16 R8, R4.reuse, R3.reuse, R8 ;
/*0c80*/  FFMA R27, R27, UR5, R2.reuse ;
/*0c90*/  FFMA R37, R22, UR5, R2.reuse ;
/*0ca0*/  FFMA R22, R25, UR5, R2.reuse ;
/*0cb0*/  HMMA.1688.F16 R6, R4.reuse, R3.reuse, R6 ;
/*0cc0*/  FFMA R29, R29, UR5, R2.reuse ;
/*0cd0*/  FFMA R35, R35, UR5, R2.reuse ;
/*0ce0*/  FFMA R24, R31, UR5, R2.reuse ;
/*0cf0*/  HMMA.1688.F16 R20, R4.reuse, R3.reuse, R20 ;
/*0d00*/  FFMA R26, R33, UR5, R2.reuse ;
/*0d10*/  FFMA R28, R27, UR5, R2.reuse ;
/*0d20*/  FFMA R27, R22, UR5, R2.reuse ;
/*0d30*/  HMMA.1688.F16 R18, R4.reuse, R3.reuse, R18 ;
/*0d40*/  FFMA R37, R37, UR5, R2.reuse ;
/*0d50*/  FFMA R31, R29, UR5, R2.reuse ;
/*0d60*/  FFMA R25, R35, UR5, R2.reuse ;
/*0d70*/  HMMA.1688.F16 R16, R4.reuse, R3.reuse, R16 ;
/*0d80*/  FFMA R33, R24, UR5, R2.reuse ;
/*0d90*/  FFMA R22, R23, UR5, R2.reuse ;
/*0da0*/  FFMA R35, R26, UR5, R2.reuse ;
/*0db0*/  HMMA.1688.F16 R14, R4.reuse, R3.reuse, R14 ;
/*0dc0*/  FFMA R29, R27, UR5, R2.reuse ;
/*0dd0*/  FFMA R23, R37, UR5, R2.reuse ;
/*0de0*/  FFMA R31, R31, UR5, R2.reuse ;
/*0df0*/  HMMA.1688.F16 R12, R4.reuse, R3.reuse, R12 ;
/*0e00*/  FFMA R33, R33, UR5, R2.reuse ;
/*0e10*/  FFMA R37, R22, UR5, R2.reuse ;
/*0e20*/  FFMA R35, R35, UR5, R2.reuse ;
/*0e30*/  HMMA.1688.F16 R10, R4.reuse, R3.reuse, R10 ;
/*0e40*/  FFMA R22, R25, UR5, R2.reuse ;
/*0e50*/  FFMA R25, R29, UR5, R2.reuse ;
/*0e60*/  FFMA R28, R28, UR5, R2.reuse ;
/*0e70*/  HMMA.1688.F16 R8, R4.reuse, R3.reuse, R8 ;
/*0e80*/  FFMA R29, R31, UR5, R2.reuse ;
/*0e90*/  FFMA R31, R33, UR5, R2.reuse ;
/*0ea0*/  FFMA R33, R35, UR5, R2.reuse ;
/*0eb0*/  HMMA.1688.F16 R6, R4.reuse, R3.reuse, R6 ;
/*0ec0*/  FFMA R37, R37, UR5, R2.reuse ;
/*0ed0*/  FFMA R35, R22, UR5, R2.reuse ;
/*0ee0*/  FFMA R27, R28, UR5, R2.reuse ;
/*0ef0*/  HMMA.1688.F16 R20, R4.reuse, R3.reuse, R20 ;
/*0f00*/  FFMA R22, R23, UR5, R2.reuse ;
/*0f10*/  FFMA R23, R37, UR5, R2.reuse ;
/*0f20*/  FFMA R27, R27, UR5, R2.reuse ;
/*0f30*/  HMMA.1688.F16 R18, R4.reuse, R3.reuse, R18 ;
/*0f40*/  FFMA R37, R22, UR5, R2.reuse ;
/*0f50*/  FFMA R22, R25, UR5, R2.reuse ;
/*0f60*/  FFMA R29, R29, UR5, R2.reuse ;
/*0f70*/  HMMA.1688.F16 R16, R4.reuse, R3.reuse, R16 ;
/*0f80*/  FFMA R35, R35, UR5, R2.reuse ;
/*0f90*/  FFMA R24, R31, UR5, R2.reuse ;
/*0fa0*/  FFMA R26, R33, UR5, R2.reuse ;
/*0fb0*/  HMMA.1688.F16 R14, R4.reuse, R3.reuse, R14 ;
/*0fc0*/  FFMA R28, R27, UR5, R2.reuse ;
/*0fd0*/  FFMA R27, R22, UR5, R2.reuse ;
/*0fe0*/  FFMA R37, R37, UR5, R2.reuse ;
/*0ff0*/  HMMA.1688.F16 R12, R4.reuse, R3.reuse, R12 ;
/*1000*/  FFMA R31, R29, UR5, R2.reuse ;
/*1010*/  FFMA R25, R35, UR5, R2.reuse ;
/*1020*/  FFMA R33, R24, UR5, R2.reuse ;
/*1030*/  HMMA.1688.F16 R10, R4.reuse, R3.reuse, R10 ;
/*1040*/  FFMA R22, R23, UR5, R2.reuse ;
/*1050*/  FFMA R35, R26, UR5, R2.reuse ;
/*1060*/  FFMA R29, R27, UR5, R2.reuse ;
/*1070*/  HMMA.1688.F16 R8, R4.reuse, R3.reuse, R8 ;
/*1080*/  FFMA R23, R37, UR5, R2.reuse ;
/*1090*/  FFMA R31, R31, UR5, R2.reuse ;
/*10a0*/  FFMA R33, R33, UR5, R2.reuse ;
/*10b0*/  HMMA.1688.F16 R6, R4.reuse, R3.reuse, R6 ;
/*10c0*/  FFMA R37, R22, UR5, R2.reuse ;
/*10d0*/  FFMA R35, R35, UR5, R2.reuse ;
/*10e0*/  FFMA R22, R25, UR5, R2.reuse ;
/*10f0*/  HMMA.1688.F16 R20, R4.reuse, R3.reuse, R20 ;
/*1100*/  FFMA R25, R29, UR5, R2.reuse ;
/*1110*/  FFMA R28, R28, UR5, R2.reuse ;
/*1120*/  FFMA R29, R31, UR5, R2.reuse ;
/*1130*/  HMMA.1688.F16 R18, R4.reuse, R3.reuse, R18 ;
/*1140*/  FFMA R31, R33, UR5, R2.reuse ;
/*1150*/  FFMA R33, R35, UR5, R2.reuse ;
/*1160*/  FFMA R37, R37, UR5, R2.reuse ;
/*1170*/  HMMA.1688.F16 R16, R4.reuse, R3.reuse, R16 ;
/*1180*/  FFMA R35, R22, UR5, R2.reuse ;
/*1190*/  FFMA R27, R28, UR5, R2.reuse ;
/*11a0*/  FFMA R22, R23, UR5, R2.reuse ;
/*11b0*/  HMMA.1688.F16 R14, R4.reuse, R3.reuse, R14 ;
/*11c0*/  FFMA R23, R37, UR5, R2.reuse ;
/*11d0*/  FFMA R27, R27, UR5, R2.reuse ;
/*11e0*/  FFMA R37, R22, UR5, R2.reuse ;
/*11f0*/  HMMA.1688.F16 R12, R4.reuse, R3.reuse, R12 ;
/*1200*/  FFMA R22, R25, UR5, R2.reuse ;
/*1210*/  FFMA R29, R29, UR5, R2.reuse ;
/*1220*/  FFMA R35, R35, UR5, R2.reuse ;
/*1230*/  HMMA.1688.F16 R10, R4.reuse, R3.reuse, R10 ;
/*1240*/  FFMA R24, R31, UR5, R2.reuse ;
/*1250*/  FFMA R26, R33, UR5, R2.reuse ;
/*1260*/  FFMA R28, R27, UR5, R2.reuse ;
/*1270*/  HMMA.1688.F16 R8, R4.reuse, R3.reuse, R8 ;
/*1280*/  FFMA R27, R22, UR5, R2.reuse ;
/*1290*/  FFMA R37, R37, UR5, R2.reuse ;
/*12a0*/  FFMA R31, R29, UR5, R2.reuse ;
/*12b0*/  HMMA.1688.F16 R6, R4.reuse, R3.reuse, R6 ;
/*12c0*/  FFMA R25, R35, UR5, R2.reuse ;
/*12d0*/  FFMA R33, R24, UR5, R2.reuse ;
/*12e0*/  FFMA R22, R23, UR5, R2.reuse ;
/*12f0*/  HMMA.1688.F16 R20, R4.reuse, R3.reuse, R20 ;
/*1300*/  FFMA R35, R26, UR5, R2.reuse ;
/*1310*/  FFMA R29, R27, UR5, R2.reuse ;
/*1320*/  FFMA R23, R37, UR5, R2.reuse ;
/*1330*/  HMMA.1688.F16 R18, R4.reuse, R3.reuse, R18 ;
/*1340*/  FFMA R31, R31, UR5, R2.reuse ;
/*1350*/  FFMA R33, R33, UR5, R2.reuse ;
/*1360*/  FFMA R37, R22, UR5, R2.reuse ;
/*1370*/  HMMA.1688.F16 R16, R4.reuse, R3.reuse, R16 ;
/*1380*/  FFMA R28, R28, UR5, R2.reuse ;
/*1390*/  FFMA R35, R35, UR5, R2.reuse ;
/*13a0*/  FFMA R22, R25, UR5, R2.reuse ;
/*13b0*/  HMMA.1688.F16 R14, R4.reuse, R3.reuse, R14 ;
/*13c0*/  FFMA R25, R29, UR5, R2.reuse ;
/*13d0*/  FFMA R29, R31, UR5, R2.reuse ;
/*13e0*/  UIADD3 UR4, UR4, 0x8, URZ ;
/*13f0*/  HMMA.1688.F16 R12, R4.reuse, R3.reuse, R12 ;
/*1400*/  FFMA R31, R33, UR5, R2.reuse ;
/*1410*/  FFMA R27, R28, UR5, R2.reuse ;
/*1420*/  FFMA R33, R35, UR5, R2.reuse ;
/*1430*/  HMMA.1688.F16 R10, R4.reuse, R3.reuse, R10 ;
/*1440*/  FFMA R37, R37, UR5, R2.reuse ;
/*1450*/  FFMA R35, R22, UR5, R2.reuse ;
/*1460*/  FFMA R22, R23, UR5, R2.reuse ;
/*1470*/  HMMA.1688.F16 R8, R4.reuse, R3.reuse, R8 ;
/*1480*/  UISETP.NE.AND UP0, UPT, UR4, 0x400, UPT ;
/*1490*/  FFMA R27, R27, UR5, R2.reuse ;
/*14a0*/  FFMA R23, R37, UR5, R2.reuse ;
/*14b0*/  HMMA.1688.F16 R6, R4.reuse, R3.reuse, R6 ;
/*14c0*/  FFMA R35, R35, UR5, R2.reuse ;
/*14d0*/  FFMA R37, R22, UR5, R2.reuse ;
/*14e0*/  FFMA R29, R29, UR5, R2.reuse ;
/*14f0*/  HMMA.1688.F16 R20, R4.reuse, R3.reuse, R20 ;
/*1500*/  FFMA R22, R25, UR5, R2.reuse ;
/*1510*/  FFMA R24, R33, UR5, R2.reuse ;
/*1520*/  FFMA R31, R31, UR5, R2.reuse ;
/*1530*/  HMMA.1688.F16 R18, R4.reuse, R3.reuse, R18 ;
/*1540*/  FFMA R26, R27, UR5, R2.reuse ;
/*1550*/  PLOP3.LUT P1, PT, PT, PT, UP0, 0x80, 0x0 ;
/*1560*/  FFMA R25, R35, UR5, R2.reuse ;
/*1570*/  HMMA.1688.F16 R16, R4.reuse, R3.reuse, R16 ;
/*1580*/  FFMA R29, R29, UR5, R2.reuse ;
/*1590*/  FFMA R33, R37, UR5, R2.reuse ;
/*15a0*/  FFMA R27, R22, UR5, R2.reuse ;
/*15b0*/  HMMA.1688.F16 R14, R4.reuse, R3.reuse, R14 ;
/*15c0*/  FFMA R35, R24, UR5, R2.reuse ;
/*15d0*/  FFMA R31, R31, UR5, R2.reuse ;
/*15e0*/  FFMA R37, R26, UR5, R2.reuse ;
/*15f0*/  HMMA.1688.F16 R12, R4.reuse, R3.reuse, R12 ;
/*1600*/  FFMA R22, R23, UR5, R2.reuse ;
/*1610*/  FFMA R29, R29, UR5, R2.reuse ;
/*1620*/  FFMA R27, R27, UR5, R2.reuse ;
/*1630*/  HMMA.1688.F16 R10, R4.reuse, R3.reuse, R10 ;
/*1640*/  FFMA R23, R35, UR5, R2.reuse ;
/*1650*/  FFMA R31, R31, UR5, R2.reuse ;
/*1660*/  FFMA R37, R37, UR5, R2.reuse ;
/*1670*/  HMMA.1688.F16 R8, R4.reuse, R3.reuse, R8 ;
/*1680*/  FFMA R33, R33, UR5, R2.reuse ;
/*1690*/  FFMA R22, R22, UR5, R2.reuse ;
/*16a0*/  FFMA R24, R25, UR5, R2.reuse ;
/*16b0*/  HMMA.1688.F16 R6, R4.reuse, R3.reuse, R6 ;
/*16c0*/  FFMA R25, R29, UR5, R2.reuse ;
/*16d0*/  FFMA R35, R27, UR5, R2.reuse ;
/*16e0*/  FFMA R29, R23, UR5, R2.reuse ;
/*16f0*/  FFMA R27, R31, UR5, R2.reuse ;
/*1700*/  FFMA R23, R37, UR5, R2.reuse ;
/*1710*/  HMMA.1688.F16 R20, R4.reuse, R3.reuse, R20 ;
/*1720*/  FFMA R37, R22, UR5, R2.reuse ;
/*1730*/  FFMA R31, R24, UR5, R2.reuse ;
/*1740*/  FFMA R33, R33, UR5, R2 ;
/*1750*/  HMMA.1688.F16 R18, R4.reuse, R3.reuse, R18 ;
/*1760*/  HMMA.1688.F16 R16, R4.reuse, R3.reuse, R16 ;
/*1770*/  HMMA.1688.F16 R14, R4.reuse, R3.reuse, R14 ;
/*1780*/  HMMA.1688.F16 R12, R4.reuse, R3.reuse, R12 ;
/*1790*/  HMMA.1688.F16 R10, R4.reuse, R3.reuse, R10 ;
/*17a0*/  HMMA.1688.F16 R8, R4.reuse, R3.reuse, R8 ;
/*17b0*/  HMMA.1688.F16 R6, R4, R3, R6 ;
/*17c0*/  @!P1 CALL.REL.NOINC 0x17e0 ;
/*17d0*/  BRA 0x390 ;
/*17e0*/  NOP ;
/*17f0*/  ULDC.64 UR12, c[0x0][0x118] ;
```

### MMA and non-MMA co-issue -- 8 FFMA per MMA

```
kernel              co_issue_ffma08
mechanism           the tensor pipe and a fixed-latency pipe of the same sub-core both hold instructions at once, so a non-matrix instruction issued while the tensor pipe is busy costs the issue slot it takes and nothing more until those slots exceed the matrix instruction's interval
owning spec         spec-06 section 6
measured            cycles per MMA issued by one warp carrying a fixed number of FFMA with it = 14.432, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per MMA issued by one warp carrying a fixed number of FFMA with it = 13 [sass-derived]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            118230.0000 cycles over 8192 operations and 128 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              610 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*01e0*/  R2UR UR5, R37 ;
/*01f0*/  IADD3 R23, R37.reuse, 0x7, RZ ;
/*0200*/  UMOV UR4, URZ ;
/*0210*/  IADD3 R29, R37.reuse, 0x6, RZ ;
/*0220*/  IADD3 R27, R37.reuse, 0x5, RZ ;
/*0230*/  IADD3 R25, R37.reuse, 0x4, RZ ;
/*0240*/  R2UR UR8, R8 ;
/*0250*/  IADD3 R35, R37.reuse, 0x3, RZ ;
/*0260*/  IADD3 R33, R37, 0x2, RZ ;
/*0270*/  IADD3 R31, R37, 0x1, RZ ;
/*0280*/  MOV R2, R7.reuse ;
/*0290*/  R2UR UR9, R9 ;
/*02a0*/  MOV R6, R7.reuse ;
/*02b0*/  MOV R8, R7.reuse ;
/*02c0*/  MOV R11, R7.reuse ;
/*02d0*/  MOV R10, R7 ;
/*02e0*/  MOV R9, R7.reuse ;
/*02f0*/  MOV R13, R7.reuse ;
/*0300*/  MOV R12, R7.reuse ;
/*0310*/  MOV R15, R7.reuse ;
/*0320*/  MOV R14, R7.reuse ;
/*0330*/  MOV R17, R7 ;
/*0340*/  MOV R16, R7.reuse ;
/*0350*/  MOV R19, R7.reuse ;
/*0360*/  MOV R18, R7.reuse ;
/*0370*/  MOV R21, R7.reuse ;
/*0380*/  MOV R20, R7 ;
/*0390*/  FFMA R31, R31, UR5, R2.reuse ;
/*03a0*/  FFMA R35, R35, UR5, R2.reuse ;
/*03b0*/  FFMA R33, R33, UR5, R2.reuse ;
/*03c0*/  FFMA R25, R25, UR5, R2.reuse ;
/*03d0*/  FFMA R27, R27, UR5, R2.reuse ;
/*03e0*/  FFMA R29, R29, UR5, R2.reuse ;
/*03f0*/  FFMA R22, R23, UR5, R2.reuse ;
/*0400*/  FFMA R23, R31, UR5, R2.reuse ;
/*0410*/  FFMA R35, R35, UR5, R2.reuse ;
/*0420*/  FFMA R37, R37, UR5, R2.reuse ;
/*0430*/  FFMA R33, R33, UR5, R2.reuse ;
/*0440*/  FFMA R31, R25, UR5, R2.reuse ;
/*0450*/  FFMA R24, R27, UR5, R2.reuse ;
/*0460*/  FFMA R29, R29, UR5, R2.reuse ;
/*0470*/  FFMA R27, R22, UR5, R2.reuse ;
/*0480*/  FFMA R35, R35, UR5, R2.reuse ;
/*0490*/  FFMA R37, R37, UR5, R2.reuse ;
/*04a0*/  FFMA R25, R33, UR5, R2.reuse ;
/*04b0*/  FFMA R31, R31, UR5, R2.reuse ;
/*04c0*/  FFMA R23, R23, UR5, R2.reuse ;
/*04d0*/  FFMA R33, R24, UR5, R2.reuse ;
/*04e0*/  FFMA R29, R29, UR5, R2.reuse ;
/*04f0*/  FFMA R27, R27, UR5, R2.reuse ;
/*0500*/  FFMA R35, R35, UR5, R2.reuse ;
/*0510*/  FFMA R37, R37, UR5, R2.reuse ;
/*0520*/  FFMA R31, R31, UR5, R2.reuse ;
/*0530*/  FFMA R23, R23, UR5, R2.reuse ;
/*0540*/  FFMA R33, R33, UR5, R2.reuse ;
/*0550*/  FFMA R25, R25, UR5, R2.reuse ;
/*0560*/  FFMA R29, R29, UR5, R2.reuse ;
/*0570*/  FFMA R27, R27, UR5, R2.reuse ;
/*0580*/  FFMA R35, R35, UR5, R2.reuse ;
/*0590*/  FFMA R37, R37, UR5, R2.reuse ;
/*05a0*/  FFMA R31, R31, UR5, R2.reuse ;
/*05b0*/  FFMA R23, R23, UR5, R2.reuse ;
/*05c0*/  FFMA R33, R33, UR5, R2.reuse ;
/*05d0*/  FFMA R25, R25, UR5, R2.reuse ;
/*05e0*/  FFMA R29, R29, UR5, R2.reuse ;
/*05f0*/  FFMA R27, R27, UR5, R2.reuse ;
/*0600*/  FFMA R35, R35, UR5, R2.reuse ;
/*0610*/  FFMA R37, R37, UR5, R2.reuse ;
/*0620*/  FFMA R23, R23, UR5, R2.reuse ;
/*0630*/  FFMA R31, R31, UR5, R2.reuse ;
/*0640*/  FFMA R33, R33, UR5, R2.reuse ;
/*0650*/  FFMA R25, R25, UR5, R2.reuse ;
/*0660*/  FFMA R29, R29, UR5, R2.reuse ;
/*0670*/  FFMA R27, R27, UR5, R2.reuse ;
/*0680*/  FFMA R35, R35, UR5, R2.reuse ;
/*0690*/  FFMA R37, R37, UR5, R2.reuse ;
/*06a0*/  FFMA R23, R23, UR5, R2.reuse ;
/*06b0*/  FFMA R31, R31, UR5, R2.reuse ;
/*06c0*/  FFMA R25, R25, UR5, R2.reuse ;
/*06d0*/  FFMA R33, R33, UR5, R2.reuse ;
/*06e0*/  FFMA R29, R29, UR5, R2.reuse ;
/*06f0*/  FFMA R27, R27, UR5, R2.reuse ;
/*0700*/  FFMA R35, R35, UR5, R2.reuse ;
/*0710*/  FFMA R37, R37, UR5, R2.reuse ;
/*0720*/  FFMA R23, R23, UR5, R2.reuse ;
/*0730*/  FFMA R31, R31, UR5, R2.reuse ;
/*0740*/  FFMA R25, R25, UR5, R2.reuse ;
/*0750*/  FFMA R33, R33, UR5, R2.reuse ;
/*0760*/  FFMA R29, R29, UR5, R2.reuse ;
/*0770*/  FFMA R27, R27, UR5, R2.reuse ;
/*0780*/  FFMA R35, R35, UR5, R2.reuse ;
/*0790*/  FFMA R37, R37, UR5, R2.reuse ;
/*07a0*/  FFMA R23, R23, UR5, R2.reuse ;
/*07b0*/  FFMA R31, R31, UR5, R2.reuse ;
/*07c0*/  FFMA R25, R25, UR5, R2.reuse ;
/*07d0*/  FFMA R33, R33, UR5, R2.reuse ;
/*07e0*/  FFMA R29, R29, UR5, R2.reuse ;
/*07f0*/  FFMA R27, R27, UR5, R2.reuse ;
/*0800*/  FFMA R35, R35, UR5, R2.reuse ;
/*0810*/  FFMA R37, R37, UR5, R2.reuse ;
/*0820*/  FFMA R23, R23, UR5, R2.reuse ;
/*0830*/  FFMA R31, R31, UR5, R2.reuse ;
/*0840*/  FFMA R25, R25, UR5, R2.reuse ;
/*0850*/  FFMA R33, R33, UR5, R2.reuse ;
/*0860*/  FFMA R29, R29, UR5, R2.reuse ;
/*0870*/  FFMA R27, R27, UR5, R2.reuse ;
/*0880*/  FFMA R35, R35, UR5, R2.reuse ;
/*0890*/  FFMA R37, R37, UR5, R2.reuse ;
/*08a0*/  FFMA R31, R31, UR5, R2.reuse ;
/*08b0*/  FFMA R22, R23, UR5, R2.reuse ;
/*08c0*/  FFMA R25, R25, UR5, R2.reuse ;
/*08d0*/  FFMA R33, R33, UR5, R2.reuse ;
/*08e0*/  FFMA R29, R29, UR5, R2.reuse ;
/*08f0*/  FFMA R27, R27, UR5, R2.reuse ;
/*0900*/  FFMA R23, R35, UR5, R2.reuse ;
/*0910*/  FFMA R37, R37, UR5, R2.reuse ;
/*0920*/  FFMA R31, R31, UR5, R2.reuse ;
/*0930*/  FFMA R35, R22, UR5, R2.reuse ;
/*0940*/  FFMA R33, R33, UR5, R2.reuse ;
/*0950*/  FFMA R22, R25, UR5, R2.reuse ;
/*0960*/  FFMA R29, R29, UR5, R2.reuse ;
/*0970*/  FFMA R27, R27, UR5, R2.reuse ;
/*0980*/  FFMA R37, R37, UR5, R2.reuse ;
/*0990*/  FFMA R25, R31, UR5, R2.reuse ;
/*09a0*/  FFMA R33, R33, UR5, R2.reuse ;
/*09b0*/  FFMA R31, R22, UR5, R2.reuse ;
/*09c0*/  FFMA R29, R29, UR5, R2.reuse ;
/*09d0*/  FFMA R22, R23, UR5, R2.reuse ;
/*09e0*/  FFMA R27, R27, UR5, R2.reuse ;
/*09f0*/  FFMA R37, R37, UR5, R2.reuse ;
/*0a00*/  FFMA R35, R35, UR5, R2.reuse ;
/*0a10*/  FFMA R23, R33, UR5, R2.reuse ;
/*0a20*/  FFMA R29, R29, UR5, R2.reuse ;
/*0a30*/  FFMA R33, R22, UR5, R2.reuse ;
/*0a40*/  FFMA R27, R27, UR5, R2.reuse ;
/*0a50*/  FFMA R22, R25, UR5, R2.reuse ;
/*0a60*/  FFMA R37, R37, UR5, R2.reuse ;
/*0a70*/  FFMA R35, R35, UR5, R2.reuse ;
/*0a80*/  FFMA R31, R31, UR5, R2.reuse ;
/*0a90*/  FFMA R25, R29, UR5, R2.reuse ;
/*0aa0*/  FFMA R27, R27, UR5, R2.reuse ;
/*0ab0*/  FFMA R29, R22, UR5, R2.reuse ;
/*0ac0*/  FFMA R37, R37, UR5, R2.reuse ;
/*0ad0*/  FFMA R22, R23, UR5, R2.reuse ;
/*0ae0*/  FFMA R35, R35, UR5, R2.reuse ;
/*0af0*/  FFMA R31, R31, UR5, R2.reuse ;
/*0b00*/  FFMA R33, R33, UR5, R2.reuse ;
/*0b10*/  FFMA R23, R27, UR5, R2.reuse ;
/*0b20*/  FFMA R37, R37, UR5, R2.reuse ;
/*0b30*/  FFMA R27, R22, UR5, R2.reuse ;
/*0b40*/  FFMA R35, R35, UR5, R2.reuse ;
/*0b50*/  FFMA R22, R25, UR5, R2.reuse ;
/*0b60*/  FFMA R31, R31, UR5, R2.reuse ;
/*0b70*/  FFMA R33, R33, UR5, R2.reuse ;
/*0b80*/  FFMA R29, R29, UR5, R2.reuse ;
/*0b90*/  FFMA R25, R37, UR5, R2.reuse ;
/*0ba0*/  FFMA R35, R35, UR5, R2.reuse ;
/*0bb0*/  FFMA R37, R22, UR5, R2.reuse ;
/*0bc0*/  FFMA R31, R31, UR5, R2.reuse ;
/*0bd0*/  FFMA R22, R23, UR5, R2.reuse ;
/*0be0*/  FFMA R33, R33, UR5, R2.reuse ;
/*0bf0*/  FFMA R29, R29, UR5, R2.reuse ;
/*0c00*/  FFMA R27, R27, UR5, R2.reuse ;
/*0c10*/  FFMA R23, R35, UR5, R2.reuse ;
/*0c20*/  FFMA R31, R31, UR5, R2.reuse ;
/*0c30*/  FFMA R35, R22, UR5, R2.reuse ;
/*0c40*/  FFMA R33, R33, UR5, R2.reuse ;
/*0c50*/  FFMA R22, R25, UR5, R2.reuse ;
/*0c60*/  FFMA R29, R29, UR5, R2.reuse ;
/*0c70*/  FFMA R27, R27, UR5, R2.reuse ;
/*0c80*/  FFMA R37, R37, UR5, R2.reuse ;
/*0c90*/  FFMA R25, R31, UR5, R2.reuse ;
/*0ca0*/  FFMA R33, R33, UR5, R2.reuse ;
/*0cb0*/  FFMA R31, R22, UR5, R2.reuse ;
/*0cc0*/  FFMA R29, R29, UR5, R2.reuse ;
/*0cd0*/  FFMA R22, R23, UR5, R2.reuse ;
/*0ce0*/  FFMA R27, R27, UR5, R2.reuse ;
/*0cf0*/  FFMA R37, R37, UR5, R2.reuse ;
/*0d00*/  FFMA R35, R35, UR5, R2.reuse ;
/*0d10*/  FFMA R23, R33, UR5, R2.reuse ;
/*0d20*/  FFMA R29, R29, UR5, R2.reuse ;
/*0d30*/  FFMA R33, R22, UR5, R2.reuse ;
/*0d40*/  FFMA R27, R27, UR5, R2.reuse ;
/*0d50*/  FFMA R22, R25, UR5, R2.reuse ;
/*0d60*/  FFMA R37, R37, UR5, R2.reuse ;
/*0d70*/  FFMA R35, R35, UR5, R2.reuse ;
/*0d80*/  FFMA R31, R31, UR5, R2.reuse ;
/*0d90*/  FFMA R25, R29, UR5, R2.reuse ;
/*0da0*/  FFMA R27, R27, UR5, R2.reuse ;
/*0db0*/  FFMA R29, R22, UR5, R2.reuse ;
/*0dc0*/  FFMA R37, R37, UR5, R2.reuse ;
/*0dd0*/  FFMA R22, R23, UR5, R2.reuse ;
/*0de0*/  FFMA R35, R35, UR5, R2.reuse ;
/*0df0*/  FFMA R31, R31, UR5, R2.reuse ;
/*0e00*/  FFMA R33, R33, UR5, R2.reuse ;
/*0e10*/  FFMA R23, R27, UR5, R2.reuse ;
/*0e20*/  FFMA R37, R37, UR5, R2.reuse ;
/*0e30*/  FFMA R27, R22, UR5, R2.reuse ;
/*0e40*/  FFMA R35, R35, UR5, R2.reuse ;
/*0e50*/  FFMA R22, R25, UR5, R2.reuse ;
/*0e60*/  FFMA R31, R31, UR5, R2.reuse ;
/*0e70*/  FFMA R33, R33, UR5, R2.reuse ;
/*0e80*/  FFMA R29, R29, UR5, R2.reuse ;
/*0e90*/  FFMA R25, R37, UR5, R2.reuse ;
/*0ea0*/  FFMA R35, R35, UR5, R2.reuse ;
/*0eb0*/  FFMA R37, R22, UR5, R2.reuse ;
/*0ec0*/  FFMA R31, R31, UR5, R2.reuse ;
/*0ed0*/  FFMA R22, R23, UR5, R2.reuse ;
/*0ee0*/  FFMA R33, R33, UR5, R2.reuse ;
/*0ef0*/  FFMA R29, R29, UR5, R2.reuse ;
/*0f00*/  FFMA R27, R27, UR5, R2.reuse ;
/*0f10*/  FFMA R23, R35, UR5, R2.reuse ;
/*0f20*/  FFMA R31, R31, UR5, R2.reuse ;
/*0f30*/  FFMA R35, R22, UR5, R2.reuse ;
/*0f40*/  FFMA R33, R33, UR5, R2.reuse ;
/*0f50*/  FFMA R22, R25, UR5, R2.reuse ;
/*0f60*/  FFMA R29, R29, UR5, R2.reuse ;
/*0f70*/  FFMA R27, R27, UR5, R2.reuse ;
/*0f80*/  FFMA R37, R37, UR5, R2.reuse ;
/*0f90*/  FFMA R25, R31, UR5, R2.reuse ;
/*0fa0*/  FFMA R33, R33, UR5, R2.reuse ;
/*0fb0*/  FFMA R31, R22, UR5, R2.reuse ;
/*0fc0*/  FFMA R29, R29, UR5, R2.reuse ;
/*0fd0*/  FFMA R22, R23, UR5, R2.reuse ;
/*0fe0*/  FFMA R27, R27, UR5, R2.reuse ;
/*0ff0*/  FFMA R37, R37, UR5, R2.reuse ;
/*1000*/  FFMA R35, R35, UR5, R2.reuse ;
/*1010*/  FFMA R23, R33, UR5, R2.reuse ;
/*1020*/  FFMA R29, R29, UR5, R2.reuse ;
/*1030*/  FFMA R33, R22, UR5, R2.reuse ;
/*1040*/  FFMA R27, R27, UR5, R2.reuse ;
/*1050*/  FFMA R22, R25, UR5, R2.reuse ;
/*1060*/  FFMA R37, R37, UR5, R2.reuse ;
/*1070*/  FFMA R35, R35, UR5, R2.reuse ;
/*1080*/  FFMA R31, R31, UR5, R2.reuse ;
/*1090*/  FFMA R25, R29, UR5, R2.reuse ;
/*10a0*/  FFMA R27, R27, UR5, R2.reuse ;
/*10b0*/  FFMA R29, R22, UR5, R2.reuse ;
/*10c0*/  FFMA R37, R37, UR5, R2.reuse ;
/*10d0*/  FFMA R22, R23, UR5, R2.reuse ;
/*10e0*/  FFMA R35, R35, UR5, R2.reuse ;
/*10f0*/  FFMA R31, R31, UR5, R2.reuse ;
/*1100*/  FFMA R33, R33, UR5, R2.reuse ;
/*1110*/  FFMA R23, R27, UR5, R2.reuse ;
/*1120*/  FFMA R37, R37, UR5, R2.reuse ;
/*1130*/  FFMA R27, R22, UR5, R2.reuse ;
/*1140*/  FFMA R35, R35, UR5, R2.reuse ;
/*1150*/  FFMA R22, R25, UR5, R2.reuse ;
/*1160*/  FFMA R31, R31, UR5, R2.reuse ;
/*1170*/  FFMA R33, R33, UR5, R2.reuse ;
/*1180*/  FFMA R29, R29, UR5, R2.reuse ;
/*1190*/  FFMA R25, R37, UR5, R2.reuse ;
/*11a0*/  FFMA R35, R35, UR5, R2.reuse ;
/*11b0*/  FFMA R37, R22, UR5, R2.reuse ;
/*11c0*/  FFMA R31, R31, UR5, R2.reuse ;
/*11d0*/  FFMA R22, R23, UR5, R2.reuse ;
/*11e0*/  FFMA R33, R33, UR5, R2.reuse ;
/*11f0*/  FFMA R29, R29, UR5, R2.reuse ;
/*1200*/  FFMA R27, R27, UR5, R2.reuse ;
/*1210*/  FFMA R23, R35, UR5, R2.reuse ;
/*1220*/  FFMA R31, R31, UR5, R2.reuse ;
/*1230*/  FFMA R35, R22, UR5, R2.reuse ;
/*1240*/  FFMA R33, R33, UR5, R2.reuse ;
/*1250*/  FFMA R22, R25, UR5, R2.reuse ;
/*1260*/  FFMA R29, R29, UR5, R2.reuse ;
/*1270*/  FFMA R27, R27, UR5, R2.reuse ;
/*1280*/  FFMA R37, R37, UR5, R2.reuse ;
/*1290*/  FFMA R25, R31, UR5, R2.reuse ;
/*12a0*/  FFMA R33, R33, UR5, R2.reuse ;
/*12b0*/  FFMA R31, R22, UR5, R2.reuse ;
/*12c0*/  FFMA R29, R29, UR5, R2.reuse ;
/*12d0*/  FFMA R22, R23, UR5, R2.reuse ;
/*12e0*/  FFMA R27, R27, UR5, R2.reuse ;
/*12f0*/  FFMA R37, R37, UR5, R2.reuse ;
/*1300*/  FFMA R35, R35, UR5, R2.reuse ;
/*1310*/  FFMA R23, R33, UR5, R2.reuse ;
/*1320*/  FFMA R29, R29, UR5, R2.reuse ;
/*1330*/  FFMA R33, R22, UR5, R2.reuse ;
/*1340*/  FFMA R27, R27, UR5, R2.reuse ;
/*1350*/  FFMA R22, R25, UR5, R2.reuse ;
/*1360*/  FFMA R37, R37, UR5, R2.reuse ;
/*1370*/  FFMA R35, R35, UR5, R2.reuse ;
/*1380*/  FFMA R31, R31, UR5, R2.reuse ;
/*1390*/  FFMA R25, R29, UR5, R2.reuse ;
/*13a0*/  FFMA R27, R27, UR5, R2.reuse ;
/*13b0*/  FFMA R29, R22, UR5, R2.reuse ;
/*13c0*/  FFMA R37, R37, UR5, R2.reuse ;
/*13d0*/  FFMA R22, R23, UR5, R2.reuse ;
/*13e0*/  FFMA R35, R35, UR5, R2.reuse ;
/*13f0*/  FFMA R31, R31, UR5, R2.reuse ;
/*1400*/  FFMA R33, R33, UR5, R2.reuse ;
/*1410*/  FFMA R23, R27, UR5, R2.reuse ;
/*1420*/  FFMA R37, R37, UR5, R2.reuse ;
/*1430*/  FFMA R27, R22, UR5, R2.reuse ;
/*1440*/  FFMA R35, R35, UR5, R2.reuse ;
/*1450*/  FFMA R22, R25, UR5, R2.reuse ;
/*1460*/  FFMA R31, R31, UR5, R2.reuse ;
/*1470*/  FFMA R33, R33, UR5, R2.reuse ;
/*1480*/  FFMA R29, R29, UR5, R2.reuse ;
/*1490*/  FFMA R25, R37, UR5, R2.reuse ;
/*14a0*/  FFMA R35, R35, UR5, R2.reuse ;
/*14b0*/  FFMA R37, R22, UR5, R2.reuse ;
/*14c0*/  FFMA R31, R31, UR5, R2.reuse ;
/*14d0*/  FFMA R22, R23, UR5, R2.reuse ;
/*14e0*/  FFMA R33, R33, UR5, R2.reuse ;
/*14f0*/  FFMA R29, R29, UR5, R2.reuse ;
/*1500*/  FFMA R27, R27, UR5, R2.reuse ;
/*1510*/  FFMA R23, R35, UR5, R2.reuse ;
/*1520*/  FFMA R31, R31, UR5, R2.reuse ;
/*1530*/  FFMA R35, R22, UR5, R2.reuse ;
/*1540*/  FFMA R33, R33, UR5, R2.reuse ;
/*1550*/  FFMA R22, R25, UR5, R2.reuse ;
/*1560*/  FFMA R29, R29, UR5, R2.reuse ;
/*1570*/  FFMA R27, R27, UR5, R2.reuse ;
/*1580*/  FFMA R37, R37, UR5, R2.reuse ;
/*1590*/  FFMA R25, R31, UR5, R2.reuse ;
/*15a0*/  FFMA R33, R33, UR5, R2.reuse ;
/*15b0*/  FFMA R31, R22, UR5, R2.reuse ;
/*15c0*/  FFMA R29, R29, UR5, R2.reuse ;
/*15d0*/  FFMA R22, R23, UR5, R2.reuse ;
/*15e0*/  FFMA R27, R27, UR5, R2.reuse ;
/*15f0*/  FFMA R37, R37, UR5, R2.reuse ;
/*1600*/  FFMA R35, R35, UR5, R2.reuse ;
/*1610*/  FFMA R23, R33, UR5, R2.reuse ;
/*1620*/  FFMA R29, R29, UR5, R2.reuse ;
/*1630*/  FFMA R33, R22, UR5, R2.reuse ;
/*1640*/  FFMA R27, R27, UR5, R2.reuse ;
/*1650*/  FFMA R22, R25, UR5, R2.reuse ;
/*1660*/  FFMA R37, R37, UR5, R2.reuse ;
/*1670*/  FFMA R35, R35, UR5, R2.reuse ;
/*1680*/  FFMA R31, R31, UR5, R2.reuse ;
/*1690*/  FFMA R25, R29, UR5, R2.reuse ;
/*16a0*/  FFMA R27, R27, UR5, R2.reuse ;
/*16b0*/  FFMA R29, R22, UR5, R2.reuse ;
/*16c0*/  FFMA R37, R37, UR5, R2.reuse ;
/*16d0*/  FFMA R22, R23, UR5, R2.reuse ;
/*16e0*/  FFMA R35, R35, UR5, R2.reuse ;
/*16f0*/  FFMA R31, R31, UR5, R2.reuse ;
/*1700*/  FFMA R33, R33, UR5, R2.reuse ;
/*1710*/  FFMA R23, R27, UR5, R2.reuse ;
/*1720*/  FFMA R37, R37, UR5, R2.reuse ;
/*1730*/  FFMA R27, R22, UR5, R2.reuse ;
/*1740*/  FFMA R35, R35, UR5, R2.reuse ;
/*1750*/  FFMA R22, R25, UR5, R2.reuse ;
/*1760*/  FFMA R31, R31, UR5, R2.reuse ;
/*1770*/  FFMA R33, R33, UR5, R2.reuse ;
/*1780*/  FFMA R29, R29, UR5, R2.reuse ;
/*1790*/  FFMA R25, R37, UR5, R2.reuse ;
/*17a0*/  FFMA R35, R35, UR5, R2.reuse ;
/*17b0*/  FFMA R37, R22, UR5, R2.reuse ;
/*17c0*/  HMMA.1688.F16 R20, R4.reuse, R3.reuse, R20 ;
/*17d0*/  FFMA R31, R31, UR5, R2.reuse ;
/*17e0*/  FFMA R22, R23, UR5, R2.reuse ;
/*17f0*/  FFMA R33, R33, UR5, R2.reuse ;
/*1800*/  HMMA.1688.F16 R18, R4.reuse, R3.reuse, R18 ;
/*1810*/  FFMA R29, R29, UR5, R2.reuse ;
/*1820*/  FFMA R27, R27, UR5, R2.reuse ;
/*1830*/  FFMA R23, R35, UR5, R2.reuse ;
/*1840*/  HMMA.1688.F16 R16, R4.reuse, R3.reuse, R16 ;
/*1850*/  FFMA R31, R31, UR5, R2.reuse ;
/*1860*/  FFMA R35, R22, UR5, R2.reuse ;
/*1870*/  FFMA R33, R33, UR5, R2.reuse ;
/*1880*/  HMMA.1688.F16 R14, R4.reuse, R3.reuse, R14 ;
/*1890*/  FFMA R22, R25, UR5, R2.reuse ;
/*18a0*/  FFMA R29, R29, UR5, R2.reuse ;
/*18b0*/  FFMA R27, R27, UR5, R2.reuse ;
/*18c0*/  HMMA.1688.F16 R12, R4.reuse, R3.reuse, R12 ;
/*18d0*/  FFMA R37, R37, UR5, R2.reuse ;
/*18e0*/  FFMA R25, R31, UR5, R2.reuse ;
/*18f0*/  FFMA R33, R33, UR5, R2.reuse ;
/*1900*/  HMMA.1688.F16 R10, R4.reuse, R3.reuse, R10 ;
/*1910*/  FFMA R31, R22, UR5, R2.reuse ;
/*1920*/  FFMA R29, R29, UR5, R2.reuse ;
/*1930*/  FFMA R22, R23, UR5, R2.reuse ;
/*1940*/  HMMA.1688.F16 R8, R4.reuse, R3.reuse, R8 ;
/*1950*/  FFMA R27, R27, UR5, R2.reuse ;
/*1960*/  FFMA R37, R37, UR5, R2.reuse ;
/*1970*/  FFMA R35, R35, UR5, R2.reuse ;
/*1980*/  HMMA.1688.F16 R6, R4.reuse, R3.reuse, R6 ;
/*1990*/  FFMA R23, R33, UR5, R2.reuse ;
/*19a0*/  FFMA R29, R29, UR5, R2.reuse ;
/*19b0*/  FFMA R33, R22, UR5, R2.reuse ;
/*19c0*/  FFMA R27, R27, UR5, R2.reuse ;
/*19d0*/  FFMA R22, R25, UR5, R2.reuse ;
/*19e0*/  HMMA.1688.F16 R20, R4.reuse, R3.reuse, R20 ;
/*19f0*/  FFMA R37, R37, UR5, R2.reuse ;
/*1a00*/  FFMA R35, R35, UR5, R2.reuse ;
/*1a10*/  FFMA R31, R31, UR5, R2.reuse ;
/*1a20*/  HMMA.1688.F16 R18, R4.reuse, R3.reuse, R18 ;
/*1a30*/  FFMA R25, R29, UR5, R2.reuse ;
/*1a40*/  FFMA R27, R27, UR5, R2.reuse ;
/*1a50*/  FFMA R29, R22, UR5, R2.reuse ;
/*1a60*/  HMMA.1688.F16 R16, R4.reuse, R3.reuse, R16 ;
/*1a70*/  FFMA R37, R37, UR5, R2.reuse ;
/*1a80*/  FFMA R22, R23, UR5, R2.reuse ;
/*1a90*/  FFMA R35, R35, UR5, R2.reuse ;
/*1aa0*/  HMMA.1688.F16 R14, R4.reuse, R3.reuse, R14 ;
/*1ab0*/  FFMA R31, R31, UR5, R2.reuse ;
/*1ac0*/  FFMA R33, R33, UR5, R2.reuse ;
/*1ad0*/  FFMA R23, R27, UR5, R2.reuse ;
/*1ae0*/  HMMA.1688.F16 R12, R4.reuse, R3.reuse, R12 ;
/*1af0*/  FFMA R37, R37, UR5, R2.reuse ;
/*1b00*/  FFMA R27, R22, UR5, R2.reuse ;
/*1b10*/  FFMA R35, R35, UR5, R2.reuse ;
/*1b20*/  HMMA.1688.F16 R10, R4.reuse, R3.reuse, R10 ;
/*1b30*/  FFMA R22, R25, UR5, R2.reuse ;
/*1b40*/  FFMA R31, R31, UR5, R2.reuse ;
/*1b50*/  FFMA R33, R33, UR5, R2.reuse ;
/*1b60*/  HMMA.1688.F16 R8, R4.reuse, R3.reuse, R8 ;
/*1b70*/  FFMA R29, R29, UR5, R2.reuse ;
/*1b80*/  FFMA R25, R37, UR5, R2.reuse ;
/*1b90*/  FFMA R35, R35, UR5, R2.reuse ;
/*1ba0*/  HMMA.1688.F16 R6, R4.reuse, R3.reuse, R6 ;
/*1bb0*/  FFMA R37, R22, UR5, R2.reuse ;
/*1bc0*/  FFMA R31, R31, UR5, R2.reuse ;
/*1bd0*/  FFMA R22, R23, UR5, R2.reuse ;
/*1be0*/  FFMA R33, R33, UR5, R2.reuse ;
/*1bf0*/  HMMA.1688.F16 R20, R4.reuse, R3.reuse, R20 ;
/*1c00*/  FFMA R29, R29, UR5, R2.reuse ;
/*1c10*/  FFMA R27, R27, UR5, R2.reuse ;
/*1c20*/  FFMA R23, R35, UR5, R2.reuse ;
/*1c30*/  HMMA.1688.F16 R18, R4.reuse, R3.reuse, R18 ;
/*1c40*/  FFMA R31, R31, UR5, R2.reuse ;
/*1c50*/  FFMA R35, R22, UR5, R2.reuse ;
/*1c60*/  FFMA R33, R33, UR5, R2.reuse ;
/*1c70*/  HMMA.1688.F16 R16, R4.reuse, R3.reuse, R16 ;
/*1c80*/  FFMA R22, R25, UR5, R2.reuse ;
/*1c90*/  FFMA R29, R29, UR5, R2.reuse ;
/*1ca0*/  FFMA R27, R27, UR5, R2.reuse ;
/*1cb0*/  HMMA.1688.F16 R14, R4.reuse, R3.reuse, R14 ;
/*1cc0*/  FFMA R37, R37, UR5, R2.reuse ;
/*1cd0*/  FFMA R25, R31, UR5, R2.reuse ;
/*1ce0*/  FFMA R33, R33, UR5, R2.reuse ;
/*1cf0*/  HMMA.1688.F16 R12, R4.reuse, R3.reuse, R12 ;
/*1d00*/  FFMA R31, R22, UR5, R2.reuse ;
/*1d10*/  FFMA R29, R29, UR5, R2.reuse ;
/*1d20*/  FFMA R22, R23, UR5, R2.reuse ;
/*1d30*/  HMMA.1688.F16 R10, R4.reuse, R3.reuse, R10 ;
/*1d40*/  FFMA R27, R27, UR5, R2.reuse ;
/*1d50*/  FFMA R37, R37, UR5, R2.reuse ;
/*1d60*/  FFMA R35, R35, UR5, R2.reuse ;
/*1d70*/  HMMA.1688.F16 R8, R4.reuse, R3.reuse, R8 ;
/*1d80*/  FFMA R23, R33, UR5, R2.reuse ;
/*1d90*/  FFMA R29, R29, UR5, R2.reuse ;
/*1da0*/  FFMA R33, R22, UR5, R2.reuse ;
/*1db0*/  HMMA.1688.F16 R6, R4.reuse, R3.reuse, R6 ;
/*1dc0*/  FFMA R27, R27, UR5, R2.reuse ;
/*1dd0*/  FFMA R22, R25, UR5, R2.reuse ;
/*1de0*/  FFMA R37, R37, UR5, R2.reuse ;
/*1df0*/  FFMA R35, R35, UR5, R2.reuse ;
/*1e00*/  HMMA.1688.F16 R20, R4.reuse, R3.reuse, R20 ;
/*1e10*/  FFMA R31, R31, UR5, R2.reuse ;
/*1e20*/  FFMA R25, R29, UR5, R2.reuse ;
/*1e30*/  FFMA R27, R27, UR5, R2.reuse ;
/*1e40*/  HMMA.1688.F16 R18, R4.reuse, R3.reuse, R18 ;
/*1e50*/  FFMA R29, R22, UR5, R2.reuse ;
/*1e60*/  FFMA R37, R37, UR5, R2.reuse ;
/*1e70*/  FFMA R22, R23, UR5, R2.reuse ;
/*1e80*/  HMMA.1688.F16 R16, R4.reuse, R3.reuse, R16 ;
/*1e90*/  FFMA R35, R35, UR5, R2.reuse ;
/*1ea0*/  FFMA R31, R31, UR5, R2.reuse ;
/*1eb0*/  FFMA R33, R33, UR5, R2.reuse ;
/*1ec0*/  HMMA.1688.F16 R14, R4.reuse, R3.reuse, R14 ;
/*1ed0*/  FFMA R23, R27, UR5, R2.reuse ;
/*1ee0*/  FFMA R37, R37, UR5, R2.reuse ;
/*1ef0*/  FFMA R27, R22, UR5, R2.reuse ;
/*1f00*/  HMMA.1688.F16 R12, R4.reuse, R3.reuse, R12 ;
/*1f10*/  FFMA R35, R35, UR5, R2.reuse ;
/*1f20*/  FFMA R22, R25, UR5, R2.reuse ;
/*1f30*/  FFMA R31, R31, UR5, R2.reuse ;
/*1f40*/  HMMA.1688.F16 R10, R4.reuse, R3.reuse, R10 ;
/*1f50*/  FFMA R33, R33, UR5, R2.reuse ;
/*1f60*/  FFMA R29, R29, UR5, R2.reuse ;
/*1f70*/  FFMA R25, R37, UR5, R2.reuse ;
/*1f80*/  HMMA.1688.F16 R8, R4.reuse, R3.reuse, R8 ;
/*1f90*/  FFMA R35, R35, UR5, R2.reuse ;
/*1fa0*/  FFMA R37, R22, UR5, R2.reuse ;
/*1fb0*/  FFMA R31, R31, UR5, R2.reuse ;
/*1fc0*/  HMMA.1688.F16 R6, R4.reuse, R3.reuse, R6 ;
/*1fd0*/  FFMA R22, R23, UR5, R2.reuse ;
/*1fe0*/  FFMA R33, R33, UR5, R2.reuse ;
/*1ff0*/  FFMA R29, R29, UR5, R2.reuse ;
/*2000*/  FFMA R27, R27, UR5, R2.reuse ;
/*2010*/  FFMA R23, R35, UR5, R2.reuse ;
/*2020*/  HMMA.1688.F16 R20, R4.reuse, R3.reuse, R20 ;
/*2030*/  FFMA R31, R31, UR5, R2.reuse ;
/*2040*/  FFMA R35, R22, UR5, R2.reuse ;
/*2050*/  FFMA R33, R33, UR5, R2.reuse ;
/*2060*/  HMMA.1688.F16 R18, R4.reuse, R3.reuse, R18 ;
/*2070*/  FFMA R22, R25, UR5, R2.reuse ;
/*2080*/  FFMA R29, R29, UR5, R2.reuse ;
/*2090*/  FFMA R27, R27, UR5, R2.reuse ;
/*20a0*/  HMMA.1688.F16 R16, R4.reuse, R3.reuse, R16 ;
/*20b0*/  FFMA R37, R37, UR5, R2.reuse ;
/*20c0*/  FFMA R25, R31, UR5, R2.reuse ;
/*20d0*/  FFMA R33, R33, UR5, R2.reuse ;
/*20e0*/  HMMA.1688.F16 R14, R4.reuse, R3.reuse, R14 ;
/*20f0*/  FFMA R31, R22, UR5, R2.reuse ;
/*2100*/  FFMA R29, R29, UR5, R2.reuse ;
/*2110*/  FFMA R22, R23, UR5, R2.reuse ;
/*2120*/  HMMA.1688.F16 R12, R4.reuse, R3.reuse, R12 ;
/*2130*/  FFMA R27, R27, UR5, R2.reuse ;
/*2140*/  FFMA R37, R37, UR5, R2.reuse ;
/*2150*/  FFMA R35, R35, UR5, R2.reuse ;
/*2160*/  HMMA.1688.F16 R10, R4.reuse, R3.reuse, R10 ;
/*2170*/  FFMA R23, R33, UR5, R2.reuse ;
/*2180*/  FFMA R29, R29, UR5, R2.reuse ;
/*2190*/  FFMA R33, R22, UR5, R2.reuse ;
/*21a0*/  HMMA.1688.F16 R8, R4.reuse, R3.reuse, R8 ;
/*21b0*/  FFMA R27, R27, UR5, R2.reuse ;
/*21c0*/  FFMA R22, R25, UR5, R2.reuse ;
/*21d0*/  FFMA R37, R37, UR5, R2.reuse ;
/*21e0*/  HMMA.1688.F16 R6, R4.reuse, R3.reuse, R6 ;
/*21f0*/  FFMA R35, R35, UR5, R2.reuse ;
/*2200*/  FFMA R31, R31, UR5, R2.reuse ;
/*2210*/  FFMA R25, R29, UR5, R2.reuse ;
/*2220*/  FFMA R27, R27, UR5, R2.reuse ;
/*2230*/  FFMA R29, R22, UR5, R2.reuse ;
/*2240*/  HMMA.1688.F16 R20, R4.reuse, R3.reuse, R20 ;
/*2250*/  FFMA R37, R37, UR5, R2.reuse ;
/*2260*/  FFMA R22, R23, UR5, R2.reuse ;
/*2270*/  FFMA R35, R35, UR5, R2.reuse ;
/*2280*/  HMMA.1688.F16 R18, R4.reuse, R3.reuse, R18 ;
/*2290*/  FFMA R31, R31, UR5, R2.reuse ;
/*22a0*/  FFMA R33, R33, UR5, R2.reuse ;
/*22b0*/  FFMA R23, R27, UR5, R2.reuse ;
/*22c0*/  HMMA.1688.F16 R16, R4.reuse, R3.reuse, R16 ;
/*22d0*/  FFMA R37, R37, UR5, R2.reuse ;
/*22e0*/  FFMA R27, R22, UR5, R2.reuse ;
/*22f0*/  FFMA R35, R35, UR5, R2.reuse ;
/*2300*/  HMMA.1688.F16 R14, R4.reuse, R3.reuse, R14 ;
/*2310*/  FFMA R22, R25, UR5, R2.reuse ;
/*2320*/  FFMA R31, R31, UR5, R2.reuse ;
/*2330*/  FFMA R33, R33, UR5, R2.reuse ;
/*2340*/  HMMA.1688.F16 R12, R4.reuse, R3.reuse, R12 ;
/*2350*/  FFMA R29, R29, UR5, R2.reuse ;
/*2360*/  FFMA R25, R37, UR5, R2.reuse ;
/*2370*/  FFMA R35, R35, UR5, R2.reuse ;
/*2380*/  HMMA.1688.F16 R10, R4.reuse, R3.reuse, R10 ;
/*2390*/  FFMA R37, R22, UR5, R2.reuse ;
/*23a0*/  UIADD3 UR4, UR4, 0x8, URZ ;
/*23b0*/  FFMA R31, R31, UR5, R2.reuse ;
/*23c0*/  HMMA.1688.F16 R8, R4.reuse, R3.reuse, R8 ;
/*23d0*/  FFMA R22, R23, UR5, R2.reuse ;
/*23e0*/  FFMA R33, R33, UR5, R2.reuse ;
/*23f0*/  FFMA R27, R27, UR5, R2.reuse ;
/*2400*/  HMMA.1688.F16 R6, R4.reuse, R3.reuse, R6 ;
/*2410*/  FFMA R29, R29, UR5, R2.reuse ;
/*2420*/  FFMA R23, R35, UR5, R2.reuse ;
/*2430*/  UISETP.NE.AND UP0, UPT, UR4, 0x400, UPT ;
/*2440*/  FFMA R31, R31, UR5, R2.reuse ;
/*2450*/  FFMA R35, R22, UR5, R2.reuse ;
/*2460*/  FFMA R33, R33, UR5, R2.reuse ;
/*2470*/  FFMA R27, R27, UR5, R2.reuse ;
/*2480*/  FFMA R22, R25, UR5, R2.reuse ;
/*2490*/  HMMA.1688.F16 R20, R4.reuse, R3.reuse, R20 ;
/*24a0*/  FFMA R29, R29, UR5, R2.reuse ;
/*24b0*/  FFMA R37, R37, UR5, R2.reuse ;
/*24c0*/  FFMA R25, R31, UR5, R2.reuse ;
/*24d0*/  HMMA.1688.F16 R18, R4.reuse, R3.reuse, R18 ;
/*24e0*/  FFMA R33, R33, UR5, R2.reuse ;
/*24f0*/  FFMA R27, R27, UR5, R2.reuse ;
/*2500*/  FFMA R35, R35, UR5, R2.reuse ;
/*2510*/  HMMA.1688.F16 R16, R4.reuse, R3.reuse, R16 ;
/*2520*/  FFMA R31, R22, UR5, R2.reuse ;
/*2530*/  PLOP3.LUT P1, PT, PT, PT, UP0, 0x80, 0x0 ;
/*2540*/  FFMA R29, R29, UR5, R2.reuse ;
/*2550*/  HMMA.1688.F16 R14, R4.reuse, R3.reuse, R14 ;
/*2560*/  FFMA R37, R37, UR5, R2.reuse ;
/*2570*/  FFMA R22, R23, UR5, R2.reuse ;
/*2580*/  FFMA R23, R33, UR5, R2.reuse ;
/*2590*/  HMMA.1688.F16 R12, R4.reuse, R3.reuse, R12 ;
/*25a0*/  FFMA R27, R27, UR5, R2.reuse ;
/*25b0*/  FFMA R35, R35, UR5, R2.reuse ;
/*25c0*/  FFMA R29, R29, UR5, R2.reuse ;
/*25d0*/  HMMA.1688.F16 R10, R4.reuse, R3.reuse, R10 ;
/*25e0*/  FFMA R37, R37, UR5, R2.reuse ;
/*25f0*/  FFMA R31, R31, UR5, R2.reuse ;
/*2600*/  FFMA R33, R22, UR5, R2.reuse ;
/*2610*/  HMMA.1688.F16 R8, R4.reuse, R3.reuse, R8 ;
/*2620*/  FFMA R25, R25, UR5, R2.reuse ;
/*2630*/  FFMA R27, R27, UR5, R2.reuse ;
/*2640*/  FFMA R35, R35, UR5, R2.reuse ;
/*2650*/  HMMA.1688.F16 R6, R4.reuse, R3.reuse, R6 ;
/*2660*/  FFMA R29, R29, UR5, R2.reuse ;
/*2670*/  FFMA R37, R37, UR5, R2.reuse ;
/*2680*/  FFMA R22, R31, UR5, R2.reuse ;
/*2690*/  FFMA R24, R33, UR5, R2.reuse ;
/*26a0*/  FFMA R25, R25, UR5, R2.reuse ;
/*26b0*/  FFMA R26, R23, UR5, R2.reuse ;
/*26c0*/  FFMA R23, R27, UR5, R2.reuse ;
/*26d0*/  FFMA R31, R35, UR5, R2.reuse ;
/*26e0*/  HMMA.1688.F16 R20, R4.reuse, R3.reuse, R20 ;
/*26f0*/  FFMA R37, R37, UR5, R2.reuse ;
/*2700*/  FFMA R33, R22, UR5, R2.reuse ;
/*2710*/  FFMA R35, R24, UR5, R2.reuse ;
/*2720*/  HMMA.1688.F16 R18, R4.reuse, R3.reuse, R18 ;
/*2730*/  FFMA R25, R25, UR5, R2.reuse ;
/*2740*/  FFMA R27, R26, UR5, R2.reuse ;
/*2750*/  FFMA R29, R29, UR5, R2 ;
/*2760*/  HMMA.1688.F16 R16, R4.reuse, R3.reuse, R16 ;
/*2770*/  HMMA.1688.F16 R14, R4.reuse, R3.reuse, R14 ;
/*2780*/  HMMA.1688.F16 R12, R4.reuse, R3.reuse, R12 ;
/*2790*/  HMMA.1688.F16 R10, R4.reuse, R3.reuse, R10 ;
/*27a0*/  HMMA.1688.F16 R8, R4.reuse, R3.reuse, R8 ;
/*27b0*/  HMMA.1688.F16 R6, R4, R3, R6 ;
/*27c0*/  @!P1 CALL.REL.NOINC 0x27e0 ;
/*27d0*/  BRA 0x390 ;
/*27e0*/  NOP ;
/*27f0*/  ULDC.64 UR12, c[0x0][0x118] ;
```

### coalescing -- stride 1 word, one line per access

```
kernel              coalescing_line01
mechanism           one warp-level global access is split into one request per line it touches, so the cost of a load is the number of distinct lines its 32 lanes address once that number exceeds the sub-core's own issue period
owning spec         spec-05 section 3
measured            cycles per global load issued by one warp = 5.840, bound spread 0.0006 over 15 repetitions [ada-measured]
expected            cycles per global load issued by one warp = 4 [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0006
interval            47840.5000 cycles over 8192 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              78 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0170*/  CS2R R14, SRZ ;
/*0180*/  CS2R R18, SRZ ;
/*0190*/  CS2R R16, SRZ ;
/*01a0*/  CS2R R20, SRZ ;
/*01b0*/  CS2R R22, SRZ ;
/*01c0*/  CS2R R24, SRZ ;
/*01d0*/  CS2R R26, SRZ ;
/*01e0*/  CS2R R28, SRZ ;
/*01f0*/  CS2R R30, SRZ ;
/*0200*/  CS2R R32, SRZ ;
/*0210*/  CS2R R34, SRZ ;
/*0220*/  CS2R R36, SRZ ;
/*0230*/  CS2R R38, SRZ ;
/*0240*/  CS2R R40, SRZ ;
/*0250*/  CS2R R42, SRZ ;
/*0260*/  CS2R R44, SRZ ;
/*0270*/  MOV R47, RZ ;
/*0280*/  CS2R R8, SRZ ;
/*0290*/  MOV R49, RZ ;
/*02a0*/  CS2R R10, SRZ ;
/*02b0*/  MOV R6, RZ ;
/*02c0*/  CS2R R12, SRZ ;
/*02d0*/  IADD3 R15, R15, 0x1, RZ ;
/*02e0*/  FFMA R47, R49, R47, R14 ;
/*02f0*/  FFMA R43, R45, R43, R12 ;
/*0300*/  FFMA R39, R41, R39, R10 ;
/*0310*/  ISETP.NE.AND P1, PT, R15, 0x100, PT ;
/*0320*/  FFMA R34, R36, R34, R9 ;
/*0330*/  FFMA R13, R44, R42, R13 ;
/*0340*/  FFMA R11, R40, R38, R11 ;
/*0350*/  FFMA R8, R37, R35, R8 ;
/*0360*/  FFMA R6, R33, R32, R6 ;
/*0370*/  LOP3.LUT R4, R4, R7, RZ, 0x3c, !PT ;
/*0380*/  ULDC.64 UR4, c[0x0][0x118] ;
/*0390*/  FFMA R14, R30, R31, R47 ;
/*03a0*/  FFMA R13, R28, R29, R13 ;
/*03b0*/  FFMA R12, R26, R27, R43 ;
/*03c0*/  FFMA R11, R24, R25, R11 ;
/*03d0*/  FFMA R10, R22, R23, R39 ;
/*03e0*/  FFMA R9, R21, R16, R34 ;
/*03f0*/  FFMA R8, R19, R20, R8 ;
/*0400*/  FFMA R6, R17, R18, R6 ;
/*0410*/  LDG.E R49, [R4.64] ;
/*0420*/  LDG.E R47, [R4.64+0x80] ;
/*0430*/  LDG.E R44, [R4.64+0x100] ;
/*0440*/  LDG.E R42, [R4.64+0x180] ;
/*0450*/  LDG.E R45, [R4.64+0x200] ;
/*0460*/  LDG.E R43, [R4.64+0x280] ;
/*0470*/  LDG.E R40, [R4.64+0x300] ;
/*0480*/  LDG.E R38, [R4.64+0x380] ;
/*0490*/  LDG.E R41, [R4.64+0x400] ;
/*04a0*/  LDG.E R39, [R4.64+0x480] ;
/*04b0*/  LDG.E R36, [R4.64+0x500] ;
/*04c0*/  LDG.E R34, [R4.64+0x580] ;
/*04d0*/  LDG.E R37, [R4.64+0x600] ;
/*04e0*/  LDG.E R35, [R4.64+0x680] ;
/*04f0*/  LDG.E R33, [R4.64+0x700] ;
/*0500*/  LDG.E R32, [R4.64+0x780] ;
/*0510*/  LDG.E R30, [R4.64+0x800] ;
/*0520*/  LDG.E R31, [R4.64+0x880] ;
/*0530*/  LDG.E R28, [R4.64+0x900] ;
/*0540*/  LDG.E R29, [R4.64+0x980] ;
/*0550*/  LDG.E R26, [R4.64+0xa00] ;
/*0560*/  LDG.E R27, [R4.64+0xa80] ;
/*0570*/  LDG.E R24, [R4.64+0xb00] ;
/*0580*/  LDG.E R25, [R4.64+0xb80] ;
/*0590*/  LDG.E R22, [R4.64+0xc00] ;
/*05a0*/  LDG.E R23, [R4.64+0xc80] ;
/*05b0*/  LDG.E R21, [R4.64+0xd00] ;
/*05c0*/  LDG.E R16, [R4.64+0xd80] ;
/*05d0*/  LDG.E R19, [R4.64+0xe00] ;
/*05e0*/  LDG.E R20, [R4.64+0xe80] ;
/*05f0*/  LDG.E R17, [R4.64+0xf00] ;
/*0600*/  LDG.E R18, [R4.64+0xf80] ;
/*0610*/  @P1 BRA 0x2d0 ;
/*0620*/  S2R R16, SR_TID.X ;
/*0630*/  ULDC.64 UR6, c[0x0][0x118] ;
/*0640*/  LOP3.LUT R15, R16, 0x1f, RZ, 0xc0, !PT ;
```

### coalescing -- stride 8 words, eight lines per access

```
kernel              coalescing_line08
mechanism           one warp-level global access is split into one request per line it touches, so the cost of a load is the number of distinct lines its 32 lanes address once that number exceeds the sub-core's own issue period
owning spec         spec-05 section 3
measured            cycles per global load issued by one warp = 17.918, bound spread 0.0009 over 15 repetitions [ada-measured]
expected            cycles per global load issued by one warp = 16 [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0009
interval            146782.0000 cycles over 8192 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              78 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0180*/  CS2R R14, SRZ ;
/*0190*/  CS2R R18, SRZ ;
/*01a0*/  CS2R R16, SRZ ;
/*01b0*/  CS2R R20, SRZ ;
/*01c0*/  CS2R R22, SRZ ;
/*01d0*/  CS2R R24, SRZ ;
/*01e0*/  CS2R R26, SRZ ;
/*01f0*/  CS2R R28, SRZ ;
/*0200*/  CS2R R30, SRZ ;
/*0210*/  CS2R R32, SRZ ;
/*0220*/  CS2R R34, SRZ ;
/*0230*/  CS2R R36, SRZ ;
/*0240*/  CS2R R38, SRZ ;
/*0250*/  CS2R R40, SRZ ;
/*0260*/  CS2R R42, SRZ ;
/*0270*/  CS2R R44, SRZ ;
/*0280*/  MOV R47, RZ ;
/*0290*/  CS2R R8, SRZ ;
/*02a0*/  MOV R49, RZ ;
/*02b0*/  CS2R R10, SRZ ;
/*02c0*/  MOV R6, RZ ;
/*02d0*/  CS2R R12, SRZ ;
/*02e0*/  IADD3 R15, R15, 0x1, RZ ;
/*02f0*/  FFMA R47, R49, R47, R14 ;
/*0300*/  FFMA R43, R45, R43, R12 ;
/*0310*/  FFMA R39, R41, R39, R10 ;
/*0320*/  ISETP.NE.AND P1, PT, R15, 0x100, PT ;
/*0330*/  FFMA R34, R36, R34, R9 ;
/*0340*/  FFMA R13, R44, R42, R13 ;
/*0350*/  FFMA R11, R40, R38, R11 ;
/*0360*/  FFMA R8, R37, R35, R8 ;
/*0370*/  FFMA R6, R33, R32, R6 ;
/*0380*/  LOP3.LUT R4, R4, R7, RZ, 0x3c, !PT ;
/*0390*/  ULDC.64 UR4, c[0x0][0x118] ;
/*03a0*/  FFMA R14, R30, R31, R47 ;
/*03b0*/  FFMA R13, R28, R29, R13 ;
/*03c0*/  FFMA R12, R26, R27, R43 ;
/*03d0*/  FFMA R11, R24, R25, R11 ;
/*03e0*/  FFMA R10, R22, R23, R39 ;
/*03f0*/  FFMA R9, R21, R16, R34 ;
/*0400*/  FFMA R8, R19, R20, R8 ;
/*0410*/  FFMA R6, R17, R18, R6 ;
/*0420*/  LDG.E R49, [R4.64] ;
/*0430*/  LDG.E R47, [R4.64+0x80] ;
/*0440*/  LDG.E R44, [R4.64+0x100] ;
/*0450*/  LDG.E R42, [R4.64+0x180] ;
/*0460*/  LDG.E R45, [R4.64+0x200] ;
/*0470*/  LDG.E R43, [R4.64+0x280] ;
/*0480*/  LDG.E R40, [R4.64+0x300] ;
/*0490*/  LDG.E R38, [R4.64+0x380] ;
/*04a0*/  LDG.E R41, [R4.64+0x400] ;
/*04b0*/  LDG.E R39, [R4.64+0x480] ;
/*04c0*/  LDG.E R36, [R4.64+0x500] ;
/*04d0*/  LDG.E R34, [R4.64+0x580] ;
/*04e0*/  LDG.E R37, [R4.64+0x600] ;
/*04f0*/  LDG.E R35, [R4.64+0x680] ;
/*0500*/  LDG.E R33, [R4.64+0x700] ;
/*0510*/  LDG.E R32, [R4.64+0x780] ;
/*0520*/  LDG.E R30, [R4.64+0x800] ;
/*0530*/  LDG.E R31, [R4.64+0x880] ;
/*0540*/  LDG.E R28, [R4.64+0x900] ;
/*0550*/  LDG.E R29, [R4.64+0x980] ;
/*0560*/  LDG.E R26, [R4.64+0xa00] ;
/*0570*/  LDG.E R27, [R4.64+0xa80] ;
/*0580*/  LDG.E R24, [R4.64+0xb00] ;
/*0590*/  LDG.E R25, [R4.64+0xb80] ;
/*05a0*/  LDG.E R22, [R4.64+0xc00] ;
/*05b0*/  LDG.E R23, [R4.64+0xc80] ;
/*05c0*/  LDG.E R21, [R4.64+0xd00] ;
/*05d0*/  LDG.E R16, [R4.64+0xd80] ;
/*05e0*/  LDG.E R19, [R4.64+0xe00] ;
/*05f0*/  LDG.E R20, [R4.64+0xe80] ;
/*0600*/  LDG.E R17, [R4.64+0xf00] ;
/*0610*/  LDG.E R18, [R4.64+0xf80] ;
/*0620*/  @P1 BRA 0x2e0 ;
/*0630*/  S2R R16, SR_TID.X ;
/*0640*/  ULDC.64 UR6, c[0x0][0x118] ;
/*0650*/  LOP3.LUT R15, R16, 0x1f, RZ, 0xc0, !PT ;
```

### coalescing -- stride 32 words, one line per lane

```
kernel              coalescing_line32
mechanism           one warp-level global access is split into one request per line it touches, so the cost of a load is the number of distinct lines its 32 lanes address once that number exceeds the sub-core's own issue period
owning spec         spec-05 section 3
measured            cycles per global load issued by one warp = 66.094, bound spread 0.0038 over 15 repetitions [ada-measured]
expected            cycles per global load issued by one warp = 64 [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0038
interval            541441.5000 cycles over 8192 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              78 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0180*/  CS2R R14, SRZ ;
/*0190*/  CS2R R18, SRZ ;
/*01a0*/  CS2R R16, SRZ ;
/*01b0*/  CS2R R20, SRZ ;
/*01c0*/  CS2R R22, SRZ ;
/*01d0*/  CS2R R24, SRZ ;
/*01e0*/  CS2R R26, SRZ ;
/*01f0*/  CS2R R28, SRZ ;
/*0200*/  CS2R R30, SRZ ;
/*0210*/  CS2R R32, SRZ ;
/*0220*/  CS2R R34, SRZ ;
/*0230*/  CS2R R36, SRZ ;
/*0240*/  CS2R R38, SRZ ;
/*0250*/  CS2R R40, SRZ ;
/*0260*/  CS2R R42, SRZ ;
/*0270*/  CS2R R44, SRZ ;
/*0280*/  MOV R47, RZ ;
/*0290*/  CS2R R8, SRZ ;
/*02a0*/  MOV R49, RZ ;
/*02b0*/  CS2R R10, SRZ ;
/*02c0*/  MOV R6, RZ ;
/*02d0*/  CS2R R12, SRZ ;
/*02e0*/  IADD3 R15, R15, 0x1, RZ ;
/*02f0*/  FFMA R47, R49, R47, R14 ;
/*0300*/  FFMA R43, R45, R43, R12 ;
/*0310*/  FFMA R39, R41, R39, R10 ;
/*0320*/  ISETP.NE.AND P1, PT, R15, 0x100, PT ;
/*0330*/  FFMA R34, R36, R34, R9 ;
/*0340*/  FFMA R13, R44, R42, R13 ;
/*0350*/  FFMA R11, R40, R38, R11 ;
/*0360*/  FFMA R8, R37, R35, R8 ;
/*0370*/  FFMA R6, R33, R32, R6 ;
/*0380*/  LOP3.LUT R4, R4, R7, RZ, 0x3c, !PT ;
/*0390*/  ULDC.64 UR4, c[0x0][0x118] ;
/*03a0*/  FFMA R14, R30, R31, R47 ;
/*03b0*/  FFMA R13, R28, R29, R13 ;
/*03c0*/  FFMA R12, R26, R27, R43 ;
/*03d0*/  FFMA R11, R24, R25, R11 ;
/*03e0*/  FFMA R10, R22, R23, R39 ;
/*03f0*/  FFMA R9, R21, R16, R34 ;
/*0400*/  FFMA R8, R19, R20, R8 ;
/*0410*/  FFMA R6, R17, R18, R6 ;
/*0420*/  LDG.E R49, [R4.64] ;
/*0430*/  LDG.E R47, [R4.64+0x80] ;
/*0440*/  LDG.E R44, [R4.64+0x100] ;
/*0450*/  LDG.E R42, [R4.64+0x180] ;
/*0460*/  LDG.E R45, [R4.64+0x200] ;
/*0470*/  LDG.E R43, [R4.64+0x280] ;
/*0480*/  LDG.E R40, [R4.64+0x300] ;
/*0490*/  LDG.E R38, [R4.64+0x380] ;
/*04a0*/  LDG.E R41, [R4.64+0x400] ;
/*04b0*/  LDG.E R39, [R4.64+0x480] ;
/*04c0*/  LDG.E R36, [R4.64+0x500] ;
/*04d0*/  LDG.E R34, [R4.64+0x580] ;
/*04e0*/  LDG.E R37, [R4.64+0x600] ;
/*04f0*/  LDG.E R35, [R4.64+0x680] ;
/*0500*/  LDG.E R33, [R4.64+0x700] ;
/*0510*/  LDG.E R32, [R4.64+0x780] ;
/*0520*/  LDG.E R30, [R4.64+0x800] ;
/*0530*/  LDG.E R31, [R4.64+0x880] ;
/*0540*/  LDG.E R28, [R4.64+0x900] ;
/*0550*/  LDG.E R29, [R4.64+0x980] ;
/*0560*/  LDG.E R26, [R4.64+0xa00] ;
/*0570*/  LDG.E R27, [R4.64+0xa80] ;
/*0580*/  LDG.E R24, [R4.64+0xb00] ;
/*0590*/  LDG.E R25, [R4.64+0xb80] ;
/*05a0*/  LDG.E R22, [R4.64+0xc00] ;
/*05b0*/  LDG.E R23, [R4.64+0xc80] ;
/*05c0*/  LDG.E R21, [R4.64+0xd00] ;
/*05d0*/  LDG.E R16, [R4.64+0xd80] ;
/*05e0*/  LDG.E R19, [R4.64+0xe00] ;
/*05f0*/  LDG.E R20, [R4.64+0xe80] ;
/*0600*/  LDG.E R17, [R4.64+0xf00] ;
/*0610*/  LDG.E R18, [R4.64+0xf80] ;
/*0620*/  @P1 BRA 0x2e0 ;
/*0630*/  S2R R16, SR_TID.X ;
/*0640*/  ULDC.64 UR6, c[0x0][0x118] ;
/*0650*/  LOP3.LUT R15, R16, 0x1f, RZ, 0xc0, !PT ;
```

### the two constant L0 caches -- 32 lines warmed through LDC, read as immediate operands

```
kernel              constant_l0_ldc_warm
mechanism           the cache that serves a constant operand carried inside a fixed-latency instruction is not the cache an LDC fills, so a line warmed through LDC and then referenced as an immediate operand misses
owning spec         spec-05 section 7
measured            cycles per immediate constant reference by one warp = 68.531, bound spread 0.0938 over 15 repetitions [ada-measured]
expected            cycles per immediate constant reference by one warp = 83 [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0938
interval            2193.0000 cycles over 32 operations and 1 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              32 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0890*/  IADD3 R8, R8, c[0x3][0x0], RZ ;
/*08a0*/  IADD3 R8, R8, c[0x3][0x40], RZ ;
/*08b0*/  IADD3 R8, R8, c[0x3][0x80], RZ ;
/*08c0*/  IADD3 R8, R8, c[0x3][0xc0], RZ ;
/*08d0*/  IADD3 R8, R8, c[0x3][0x100], RZ ;
/*08e0*/  IADD3 R8, R8, c[0x3][0x140], RZ ;
/*08f0*/  IADD3 R8, R8, c[0x3][0x180], RZ ;
/*0900*/  IADD3 R8, R8, c[0x3][0x1c0], RZ ;
/*0910*/  IADD3 R8, R8, c[0x3][0x200], RZ ;
/*0920*/  IADD3 R8, R8, c[0x3][0x240], RZ ;
/*0930*/  IADD3 R8, R8, c[0x3][0x280], RZ ;
/*0940*/  IADD3 R8, R8, c[0x3][0x2c0], RZ ;
/*0950*/  IADD3 R8, R8, c[0x3][0x300], RZ ;
/*0960*/  IADD3 R8, R8, c[0x3][0x340], RZ ;
/*0970*/  IADD3 R8, R8, c[0x3][0x380], RZ ;
/*0980*/  IADD3 R8, R8, c[0x3][0x3c0], RZ ;
/*0990*/  IADD3 R8, R8, c[0x3][0x400], RZ ;
/*09a0*/  IADD3 R8, R8, c[0x3][0x440], RZ ;
/*09b0*/  IADD3 R8, R8, c[0x3][0x480], RZ ;
/*09c0*/  IADD3 R8, R8, c[0x3][0x4c0], RZ ;
/*09d0*/  IADD3 R8, R8, c[0x3][0x500], RZ ;
/*09e0*/  IADD3 R8, R8, c[0x3][0x540], RZ ;
/*09f0*/  IADD3 R8, R8, c[0x3][0x580], RZ ;
/*0a00*/  IADD3 R8, R8, c[0x3][0x5c0], RZ ;
/*0a10*/  IADD3 R8, R8, c[0x3][0x600], RZ ;
/*0a20*/  IADD3 R8, R8, c[0x3][0x640], RZ ;
/*0a30*/  IADD3 R8, R8, c[0x3][0x680], RZ ;
/*0a40*/  IADD3 R8, R8, c[0x3][0x6c0], RZ ;
/*0a50*/  IADD3 R8, R8, c[0x3][0x700], RZ ;
/*0a60*/  IADD3 R8, R8, c[0x3][0x740], RZ ;
/*0a70*/  IADD3 R8, R8, c[0x3][0x780], RZ ;
/*0a80*/  IADD3 R8, R8, c[0x3][0x7c0], RZ ;
```

### the two constant L0 caches -- the same 32 lines warmed as immediate operands

```
kernel              constant_l0_imm_warm
mechanism           the cache that serves a constant operand carried inside a fixed-latency instruction is not the cache an LDC fills, so a line warmed through LDC and then referenced as an immediate operand misses
owning spec         spec-05 section 7
measured            cycles per immediate constant reference by one warp = 16.000, bound spread 0.0469 over 15 repetitions [ada-measured]
expected            cycles per immediate constant reference by one warp = 4 [ada-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0469
interval            512.0000 cycles over 32 operations and 1 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              32 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*03a0*/  IADD3 R8, R8, c[0x3][0x0], RZ ;
/*03b0*/  IADD3 R8, R8, c[0x3][0x40], RZ ;
/*03c0*/  IADD3 R8, R8, c[0x3][0x80], RZ ;
/*03d0*/  IADD3 R8, R8, c[0x3][0xc0], RZ ;
/*03e0*/  IADD3 R8, R8, c[0x3][0x100], RZ ;
/*03f0*/  IADD3 R8, R8, c[0x3][0x140], RZ ;
/*0400*/  IADD3 R8, R8, c[0x3][0x180], RZ ;
/*0410*/  IADD3 R8, R8, c[0x3][0x1c0], RZ ;
/*0420*/  IADD3 R8, R8, c[0x3][0x200], RZ ;
/*0430*/  IADD3 R8, R8, c[0x3][0x240], RZ ;
/*0440*/  IADD3 R8, R8, c[0x3][0x280], RZ ;
/*0450*/  IADD3 R8, R8, c[0x3][0x2c0], RZ ;
/*0460*/  IADD3 R8, R8, c[0x3][0x300], RZ ;
/*0470*/  IADD3 R8, R8, c[0x3][0x340], RZ ;
/*0480*/  IADD3 R8, R8, c[0x3][0x380], RZ ;
/*0490*/  IADD3 R8, R8, c[0x3][0x3c0], RZ ;
/*04a0*/  IADD3 R8, R8, c[0x3][0x400], RZ ;
/*04b0*/  IADD3 R8, R8, c[0x3][0x440], RZ ;
/*04c0*/  IADD3 R8, R8, c[0x3][0x480], RZ ;
/*04d0*/  IADD3 R8, R8, c[0x3][0x4c0], RZ ;
/*04e0*/  IADD3 R8, R8, c[0x3][0x500], RZ ;
/*04f0*/  IADD3 R8, R8, c[0x3][0x540], RZ ;
/*0500*/  IADD3 R8, R8, c[0x3][0x580], RZ ;
/*0510*/  IADD3 R8, R8, c[0x3][0x5c0], RZ ;
/*0520*/  IADD3 R8, R8, c[0x3][0x600], RZ ;
/*0530*/  IADD3 R8, R8, c[0x3][0x640], RZ ;
/*0540*/  IADD3 R8, R8, c[0x3][0x680], RZ ;
/*0550*/  IADD3 R8, R8, c[0x3][0x6c0], RZ ;
/*0560*/  IADD3 R8, R8, c[0x3][0x700], RZ ;
/*0570*/  IADD3 R8, R8, c[0x3][0x740], RZ ;
/*0580*/  IADD3 R8, R8, c[0x3][0x780], RZ ;
/*0590*/  IADD3 R8, R8, c[0x3][0x7c0], RZ ;
```

### the two constant L0 caches -- 32 references over two lines, warmed as immediate operands

```
kernel              constant_l0_near
mechanism           the cache that serves a constant operand carried inside a fixed-latency instruction is not the cache an LDC fills, so a line warmed through LDC and then referenced as an immediate operand misses
owning spec         spec-05 section 7
measured            cycles per immediate constant reference by one warp = 4.000, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per immediate constant reference by one warp = 4 [ada-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            128.0000 cycles over 32 operations and 1 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              32 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*03a0*/  IADD3 R8, R8, c[0x3][0x0], RZ ;
/*03b0*/  IADD3 R8, R8, c[0x3][0x4], RZ ;
/*03c0*/  IADD3 R8, R8, c[0x3][0x8], RZ ;
/*03d0*/  IADD3 R8, R8, c[0x3][0xc], RZ ;
/*03e0*/  IADD3 R8, R8, c[0x3][0x10], RZ ;
/*03f0*/  IADD3 R8, R8, c[0x3][0x14], RZ ;
/*0400*/  IADD3 R8, R8, c[0x3][0x18], RZ ;
/*0410*/  IADD3 R8, R8, c[0x3][0x1c], RZ ;
/*0420*/  IADD3 R8, R8, c[0x3][0x20], RZ ;
/*0430*/  IADD3 R8, R8, c[0x3][0x24], RZ ;
/*0440*/  IADD3 R8, R8, c[0x3][0x28], RZ ;
/*0450*/  IADD3 R8, R8, c[0x3][0x2c], RZ ;
/*0460*/  IADD3 R8, R8, c[0x3][0x30], RZ ;
/*0470*/  IADD3 R8, R8, c[0x3][0x34], RZ ;
/*0480*/  IADD3 R8, R8, c[0x3][0x38], RZ ;
/*0490*/  IADD3 R8, R8, c[0x3][0x3c], RZ ;
/*04a0*/  IADD3 R8, R8, c[0x3][0x40], RZ ;
/*04b0*/  IADD3 R8, R8, c[0x3][0x44], RZ ;
/*04c0*/  IADD3 R8, R8, c[0x3][0x48], RZ ;
/*04d0*/  IADD3 R8, R8, c[0x3][0x4c], RZ ;
/*04e0*/  IADD3 R8, R8, c[0x3][0x50], RZ ;
/*04f0*/  IADD3 R8, R8, c[0x3][0x54], RZ ;
/*0500*/  IADD3 R8, R8, c[0x3][0x58], RZ ;
/*0510*/  IADD3 R8, R8, c[0x3][0x5c], RZ ;
/*0520*/  IADD3 R8, R8, c[0x3][0x60], RZ ;
/*0530*/  IADD3 R8, R8, c[0x3][0x64], RZ ;
/*0540*/  IADD3 R8, R8, c[0x3][0x68], RZ ;
/*0550*/  IADD3 R8, R8, c[0x3][0x6c], RZ ;
/*0560*/  IADD3 R8, R8, c[0x3][0x70], RZ ;
/*0570*/  IADD3 R8, R8, c[0x3][0x74], RZ ;
/*0580*/  IADD3 R8, R8, c[0x3][0x78], RZ ;
/*0590*/  IADD3 R8, R8, c[0x3][0x7c], RZ ;
```

### the capacity of the two constant caches -- 16 lines, inside the declared L0

```
kernel              constant_set_inside
mechanism           a constant reference costs the referencing instruction's latency when the line is in the L0 the immediate path reads, one miss penalty when it is only in the L1 constant cache, and both penalties when it is in neither
owning spec         spec-05 section 7
measured            cycles per immediate constant reference by one warp = 4.305, bound spread 0.0053 over 15 repetitions [ada-measured]
expected            cycles per immediate constant reference by one warp = 4 [ada-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0053
interval            26451.0000 cycles over 6144 operations and 64 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              100 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0140*/  IMAD.MOV.U32 R6, RZ, RZ, RZ ;
/*0150*/  IADD3 R5, R5, c[0x3][0x0], RZ ;
/*0160*/  IADD3 R6, R6, 0x1, RZ ;
/*0170*/  LOP3.LUT R5, R5, c[0x3][0x40], RZ, 0x3c, !PT ;
/*0180*/  ISETP.NE.AND P1, PT, R6, 0x40, PT ;
/*0190*/  IADD3 R5, R5, c[0x3][0x80], RZ ;
/*01a0*/  LOP3.LUT R5, R5, c[0x3][0xc0], RZ, 0x3c, !PT ;
/*01b0*/  IADD3 R5, R5, c[0x3][0x100], RZ ;
/*01c0*/  LOP3.LUT R5, R5, c[0x3][0x140], RZ, 0x3c, !PT ;
/*01d0*/  IADD3 R5, R5, c[0x3][0x180], RZ ;
/*01e0*/  LOP3.LUT R5, R5, c[0x3][0x1c0], RZ, 0x3c, !PT ;
/*01f0*/  IADD3 R5, R5, c[0x3][0x200], RZ ;
/*0200*/  LOP3.LUT R5, R5, c[0x3][0x240], RZ, 0x3c, !PT ;
/*0210*/  IADD3 R5, R5, c[0x3][0x280], RZ ;
/*0220*/  LOP3.LUT R5, R5, c[0x3][0x2c0], RZ, 0x3c, !PT ;
/*0230*/  IADD3 R5, R5, c[0x3][0x300], RZ ;
/*0240*/  LOP3.LUT R5, R5, c[0x3][0x340], RZ, 0x3c, !PT ;
/*0250*/  IADD3 R5, R5, c[0x3][0x380], RZ ;
/*0260*/  LOP3.LUT R5, R5, c[0x3][0x3c0], RZ, 0x3c, !PT ;
/*0270*/  LOP3.LUT R5, R5, c[0x3][0x4], RZ, 0x3c, !PT ;
/*0280*/  IADD3 R5, R5, c[0x3][0x44], RZ ;
/*0290*/  LOP3.LUT R5, R5, c[0x3][0x84], RZ, 0x3c, !PT ;
/*02a0*/  IADD3 R5, R5, c[0x3][0xc4], RZ ;
/*02b0*/  LOP3.LUT R5, R5, c[0x3][0x104], RZ, 0x3c, !PT ;
/*02c0*/  IADD3 R5, R5, c[0x3][0x144], RZ ;
/*02d0*/  LOP3.LUT R5, R5, c[0x3][0x184], RZ, 0x3c, !PT ;
/*02e0*/  IADD3 R5, R5, c[0x3][0x1c4], RZ ;
/*02f0*/  LOP3.LUT R5, R5, c[0x3][0x204], RZ, 0x3c, !PT ;
/*0300*/  IADD3 R5, R5, c[0x3][0x244], RZ ;
/*0310*/  LOP3.LUT R5, R5, c[0x3][0x284], RZ, 0x3c, !PT ;
/*0320*/  IADD3 R5, R5, c[0x3][0x2c4], RZ ;
/*0330*/  LOP3.LUT R5, R5, c[0x3][0x304], RZ, 0x3c, !PT ;
/*0340*/  IADD3 R5, R5, c[0x3][0x344], RZ ;
/*0350*/  LOP3.LUT R5, R5, c[0x3][0x384], RZ, 0x3c, !PT ;
/*0360*/  IADD3 R5, R5, c[0x3][0x3c4], RZ ;
/*0370*/  IADD3 R5, R5, c[0x3][0x8], RZ ;
/*0380*/  LOP3.LUT R5, R5, c[0x3][0x48], RZ, 0x3c, !PT ;
/*0390*/  IADD3 R5, R5, c[0x3][0x88], RZ ;
/*03a0*/  LOP3.LUT R5, R5, c[0x3][0xc8], RZ, 0x3c, !PT ;
/*03b0*/  IADD3 R5, R5, c[0x3][0x108], RZ ;
/*03c0*/  LOP3.LUT R5, R5, c[0x3][0x148], RZ, 0x3c, !PT ;
/*03d0*/  IADD3 R5, R5, c[0x3][0x188], RZ ;
/*03e0*/  LOP3.LUT R5, R5, c[0x3][0x1c8], RZ, 0x3c, !PT ;
/*03f0*/  IADD3 R5, R5, c[0x3][0x208], RZ ;
/*0400*/  LOP3.LUT R5, R5, c[0x3][0x248], RZ, 0x3c, !PT ;
/*0410*/  IADD3 R5, R5, c[0x3][0x288], RZ ;
/*0420*/  LOP3.LUT R5, R5, c[0x3][0x2c8], RZ, 0x3c, !PT ;
/*0430*/  IADD3 R5, R5, c[0x3][0x308], RZ ;
/*0440*/  LOP3.LUT R5, R5, c[0x3][0x348], RZ, 0x3c, !PT ;
/*0450*/  IADD3 R5, R5, c[0x3][0x388], RZ ;
/*0460*/  LOP3.LUT R5, R5, c[0x3][0x3c8], RZ, 0x3c, !PT ;
/*0470*/  LOP3.LUT R5, R5, c[0x3][0xc], RZ, 0x3c, !PT ;
/*0480*/  IADD3 R5, R5, c[0x3][0x4c], RZ ;
/*0490*/  LOP3.LUT R5, R5, c[0x3][0x8c], RZ, 0x3c, !PT ;
/*04a0*/  IADD3 R5, R5, c[0x3][0xcc], RZ ;
/*04b0*/  LOP3.LUT R5, R5, c[0x3][0x10c], RZ, 0x3c, !PT ;
/*04c0*/  IADD3 R5, R5, c[0x3][0x14c], RZ ;
/*04d0*/  LOP3.LUT R5, R5, c[0x3][0x18c], RZ, 0x3c, !PT ;
/*04e0*/  IADD3 R5, R5, c[0x3][0x1cc], RZ ;
/*04f0*/  LOP3.LUT R5, R5, c[0x3][0x20c], RZ, 0x3c, !PT ;
/*0500*/  IADD3 R5, R5, c[0x3][0x24c], RZ ;
/*0510*/  LOP3.LUT R5, R5, c[0x3][0x28c], RZ, 0x3c, !PT ;
/*0520*/  IADD3 R5, R5, c[0x3][0x2cc], RZ ;
/*0530*/  LOP3.LUT R5, R5, c[0x3][0x30c], RZ, 0x3c, !PT ;
/*0540*/  IADD3 R5, R5, c[0x3][0x34c], RZ ;
/*0550*/  LOP3.LUT R5, R5, c[0x3][0x38c], RZ, 0x3c, !PT ;
/*0560*/  IADD3 R5, R5, c[0x3][0x3cc], RZ ;
/*0570*/  IADD3 R5, R5, c[0x3][0x10], RZ ;
/*0580*/  LOP3.LUT R5, R5, c[0x3][0x50], RZ, 0x3c, !PT ;
/*0590*/  IADD3 R5, R5, c[0x3][0x90], RZ ;
/*05a0*/  LOP3.LUT R5, R5, c[0x3][0xd0], RZ, 0x3c, !PT ;
/*05b0*/  IADD3 R5, R5, c[0x3][0x110], RZ ;
/*05c0*/  LOP3.LUT R5, R5, c[0x3][0x150], RZ, 0x3c, !PT ;
/*05d0*/  IADD3 R5, R5, c[0x3][0x190], RZ ;
/*05e0*/  LOP3.LUT R5, R5, c[0x3][0x1d0], RZ, 0x3c, !PT ;
/*05f0*/  IADD3 R5, R5, c[0x3][0x210], RZ ;
/*0600*/  LOP3.LUT R5, R5, c[0x3][0x250], RZ, 0x3c, !PT ;
/*0610*/  IADD3 R5, R5, c[0x3][0x290], RZ ;
/*0620*/  LOP3.LUT R5, R5, c[0x3][0x2d0], RZ, 0x3c, !PT ;
/*0630*/  IADD3 R5, R5, c[0x3][0x310], RZ ;
/*0640*/  LOP3.LUT R5, R5, c[0x3][0x350], RZ, 0x3c, !PT ;
/*0650*/  IADD3 R5, R5, c[0x3][0x390], RZ ;
/*0660*/  LOP3.LUT R5, R5, c[0x3][0x3d0], RZ, 0x3c, !PT ;
/*0670*/  LOP3.LUT R5, R5, c[0x3][0x14], RZ, 0x3c, !PT ;
/*0680*/  IADD3 R5, R5, c[0x3][0x54], RZ ;
/*0690*/  LOP3.LUT R5, R5, c[0x3][0x94], RZ, 0x3c, !PT ;
/*06a0*/  IADD3 R5, R5, c[0x3][0xd4], RZ ;
/*06b0*/  LOP3.LUT R5, R5, c[0x3][0x114], RZ, 0x3c, !PT ;
/*06c0*/  IADD3 R5, R5, c[0x3][0x154], RZ ;
/*06d0*/  LOP3.LUT R5, R5, c[0x3][0x194], RZ, 0x3c, !PT ;
/*06e0*/  IADD3 R5, R5, c[0x3][0x1d4], RZ ;
/*06f0*/  LOP3.LUT R5, R5, c[0x3][0x214], RZ, 0x3c, !PT ;
/*0700*/  IADD3 R5, R5, c[0x3][0x254], RZ ;
/*0710*/  LOP3.LUT R5, R5, c[0x3][0x294], RZ, 0x3c, !PT ;
/*0720*/  IADD3 R5, R5, c[0x3][0x2d4], RZ ;
/*0730*/  LOP3.LUT R5, R5, c[0x3][0x314], RZ, 0x3c, !PT ;
/*0740*/  IADD3 R5, R5, c[0x3][0x354], RZ ;
/*0750*/  LOP3.LUT R5, R5, c[0x3][0x394], RZ, 0x3c, !PT ;
/*0760*/  IADD3 R5, R5, c[0x3][0x3d4], RZ ;
/*0770*/  @P1 BRA 0x150 ;
```

### the capacity of the two constant caches -- 24 lines, still inside the declared L0

```
kernel              constant_set_edge24
mechanism           a constant reference costs the referencing instruction's latency when the line is in the L0 the immediate path reads, one miss penalty when it is only in the L1 constant cache, and both penalties when it is in neither
owning spec         spec-05 section 7
measured            cycles per immediate constant reference by one warp = 4.424, bound spread 0.0033 over 15 repetitions [ada-measured]
expected            cycles per immediate constant reference by one warp = 4 [ada-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0033
interval            27183.5000 cycles over 6144 operations and 64 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              100 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0140*/  IMAD.MOV.U32 R6, RZ, RZ, RZ ;
/*0150*/  IADD3 R5, R5, c[0x3][0x0], RZ ;
/*0160*/  IADD3 R6, R6, 0x1, RZ ;
/*0170*/  LOP3.LUT R5, R5, c[0x3][0x40], RZ, 0x3c, !PT ;
/*0180*/  ISETP.NE.AND P1, PT, R6, 0x40, PT ;
/*0190*/  IADD3 R5, R5, c[0x3][0x80], RZ ;
/*01a0*/  LOP3.LUT R5, R5, c[0x3][0xc0], RZ, 0x3c, !PT ;
/*01b0*/  IADD3 R5, R5, c[0x3][0x100], RZ ;
/*01c0*/  LOP3.LUT R5, R5, c[0x3][0x140], RZ, 0x3c, !PT ;
/*01d0*/  IADD3 R5, R5, c[0x3][0x180], RZ ;
/*01e0*/  LOP3.LUT R5, R5, c[0x3][0x1c0], RZ, 0x3c, !PT ;
/*01f0*/  IADD3 R5, R5, c[0x3][0x200], RZ ;
/*0200*/  LOP3.LUT R5, R5, c[0x3][0x240], RZ, 0x3c, !PT ;
/*0210*/  IADD3 R5, R5, c[0x3][0x280], RZ ;
/*0220*/  LOP3.LUT R5, R5, c[0x3][0x2c0], RZ, 0x3c, !PT ;
/*0230*/  IADD3 R5, R5, c[0x3][0x300], RZ ;
/*0240*/  LOP3.LUT R5, R5, c[0x3][0x340], RZ, 0x3c, !PT ;
/*0250*/  IADD3 R5, R5, c[0x3][0x380], RZ ;
/*0260*/  LOP3.LUT R5, R5, c[0x3][0x3c0], RZ, 0x3c, !PT ;
/*0270*/  IADD3 R5, R5, c[0x3][0x400], RZ ;
/*0280*/  LOP3.LUT R5, R5, c[0x3][0x440], RZ, 0x3c, !PT ;
/*0290*/  IADD3 R5, R5, c[0x3][0x480], RZ ;
/*02a0*/  LOP3.LUT R5, R5, c[0x3][0x4c0], RZ, 0x3c, !PT ;
/*02b0*/  IADD3 R5, R5, c[0x3][0x500], RZ ;
/*02c0*/  LOP3.LUT R5, R5, c[0x3][0x540], RZ, 0x3c, !PT ;
/*02d0*/  IADD3 R5, R5, c[0x3][0x580], RZ ;
/*02e0*/  LOP3.LUT R5, R5, c[0x3][0x5c0], RZ, 0x3c, !PT ;
/*02f0*/  LOP3.LUT R5, R5, c[0x3][0x4], RZ, 0x3c, !PT ;
/*0300*/  IADD3 R5, R5, c[0x3][0x44], RZ ;
/*0310*/  LOP3.LUT R5, R5, c[0x3][0x84], RZ, 0x3c, !PT ;
/*0320*/  IADD3 R5, R5, c[0x3][0xc4], RZ ;
/*0330*/  LOP3.LUT R5, R5, c[0x3][0x104], RZ, 0x3c, !PT ;
/*0340*/  IADD3 R5, R5, c[0x3][0x144], RZ ;
/*0350*/  LOP3.LUT R5, R5, c[0x3][0x184], RZ, 0x3c, !PT ;
/*0360*/  IADD3 R5, R5, c[0x3][0x1c4], RZ ;
/*0370*/  LOP3.LUT R5, R5, c[0x3][0x204], RZ, 0x3c, !PT ;
/*0380*/  IADD3 R5, R5, c[0x3][0x244], RZ ;
/*0390*/  LOP3.LUT R5, R5, c[0x3][0x284], RZ, 0x3c, !PT ;
/*03a0*/  IADD3 R5, R5, c[0x3][0x2c4], RZ ;
/*03b0*/  LOP3.LUT R5, R5, c[0x3][0x304], RZ, 0x3c, !PT ;
/*03c0*/  IADD3 R5, R5, c[0x3][0x344], RZ ;
/*03d0*/  LOP3.LUT R5, R5, c[0x3][0x384], RZ, 0x3c, !PT ;
/*03e0*/  IADD3 R5, R5, c[0x3][0x3c4], RZ ;
/*03f0*/  LOP3.LUT R5, R5, c[0x3][0x404], RZ, 0x3c, !PT ;
/*0400*/  IADD3 R5, R5, c[0x3][0x444], RZ ;
/*0410*/  LOP3.LUT R5, R5, c[0x3][0x484], RZ, 0x3c, !PT ;
/*0420*/  IADD3 R5, R5, c[0x3][0x4c4], RZ ;
/*0430*/  LOP3.LUT R5, R5, c[0x3][0x504], RZ, 0x3c, !PT ;
/*0440*/  IADD3 R5, R5, c[0x3][0x544], RZ ;
/*0450*/  LOP3.LUT R5, R5, c[0x3][0x584], RZ, 0x3c, !PT ;
/*0460*/  IADD3 R5, R5, c[0x3][0x5c4], RZ ;
/*0470*/  IADD3 R5, R5, c[0x3][0x8], RZ ;
/*0480*/  LOP3.LUT R5, R5, c[0x3][0x48], RZ, 0x3c, !PT ;
/*0490*/  IADD3 R5, R5, c[0x3][0x88], RZ ;
/*04a0*/  LOP3.LUT R5, R5, c[0x3][0xc8], RZ, 0x3c, !PT ;
/*04b0*/  IADD3 R5, R5, c[0x3][0x108], RZ ;
/*04c0*/  LOP3.LUT R5, R5, c[0x3][0x148], RZ, 0x3c, !PT ;
/*04d0*/  IADD3 R5, R5, c[0x3][0x188], RZ ;
/*04e0*/  LOP3.LUT R5, R5, c[0x3][0x1c8], RZ, 0x3c, !PT ;
/*04f0*/  IADD3 R5, R5, c[0x3][0x208], RZ ;
/*0500*/  LOP3.LUT R5, R5, c[0x3][0x248], RZ, 0x3c, !PT ;
/*0510*/  IADD3 R5, R5, c[0x3][0x288], RZ ;
/*0520*/  LOP3.LUT R5, R5, c[0x3][0x2c8], RZ, 0x3c, !PT ;
/*0530*/  IADD3 R5, R5, c[0x3][0x308], RZ ;
/*0540*/  LOP3.LUT R5, R5, c[0x3][0x348], RZ, 0x3c, !PT ;
/*0550*/  IADD3 R5, R5, c[0x3][0x388], RZ ;
/*0560*/  LOP3.LUT R5, R5, c[0x3][0x3c8], RZ, 0x3c, !PT ;
/*0570*/  IADD3 R5, R5, c[0x3][0x408], RZ ;
/*0580*/  LOP3.LUT R5, R5, c[0x3][0x448], RZ, 0x3c, !PT ;
/*0590*/  IADD3 R5, R5, c[0x3][0x488], RZ ;
/*05a0*/  LOP3.LUT R5, R5, c[0x3][0x4c8], RZ, 0x3c, !PT ;
/*05b0*/  IADD3 R5, R5, c[0x3][0x508], RZ ;
/*05c0*/  LOP3.LUT R5, R5, c[0x3][0x548], RZ, 0x3c, !PT ;
/*05d0*/  IADD3 R5, R5, c[0x3][0x588], RZ ;
/*05e0*/  LOP3.LUT R5, R5, c[0x3][0x5c8], RZ, 0x3c, !PT ;
/*05f0*/  LOP3.LUT R5, R5, c[0x3][0xc], RZ, 0x3c, !PT ;
/*0600*/  IADD3 R5, R5, c[0x3][0x4c], RZ ;
/*0610*/  LOP3.LUT R5, R5, c[0x3][0x8c], RZ, 0x3c, !PT ;
/*0620*/  IADD3 R5, R5, c[0x3][0xcc], RZ ;
/*0630*/  LOP3.LUT R5, R5, c[0x3][0x10c], RZ, 0x3c, !PT ;
/*0640*/  IADD3 R5, R5, c[0x3][0x14c], RZ ;
/*0650*/  LOP3.LUT R5, R5, c[0x3][0x18c], RZ, 0x3c, !PT ;
/*0660*/  IADD3 R5, R5, c[0x3][0x1cc], RZ ;
/*0670*/  LOP3.LUT R5, R5, c[0x3][0x20c], RZ, 0x3c, !PT ;
/*0680*/  IADD3 R5, R5, c[0x3][0x24c], RZ ;
/*0690*/  LOP3.LUT R5, R5, c[0x3][0x28c], RZ, 0x3c, !PT ;
/*06a0*/  IADD3 R5, R5, c[0x3][0x2cc], RZ ;
/*06b0*/  LOP3.LUT R5, R5, c[0x3][0x30c], RZ, 0x3c, !PT ;
/*06c0*/  IADD3 R5, R5, c[0x3][0x34c], RZ ;
/*06d0*/  LOP3.LUT R5, R5, c[0x3][0x38c], RZ, 0x3c, !PT ;
/*06e0*/  IADD3 R5, R5, c[0x3][0x3cc], RZ ;
/*06f0*/  LOP3.LUT R5, R5, c[0x3][0x40c], RZ, 0x3c, !PT ;
/*0700*/  IADD3 R5, R5, c[0x3][0x44c], RZ ;
/*0710*/  LOP3.LUT R5, R5, c[0x3][0x48c], RZ, 0x3c, !PT ;
/*0720*/  IADD3 R5, R5, c[0x3][0x4cc], RZ ;
/*0730*/  LOP3.LUT R5, R5, c[0x3][0x50c], RZ, 0x3c, !PT ;
/*0740*/  IADD3 R5, R5, c[0x3][0x54c], RZ ;
/*0750*/  LOP3.LUT R5, R5, c[0x3][0x58c], RZ, 0x3c, !PT ;
/*0760*/  IADD3 R5, R5, c[0x3][0x5cc], RZ ;
/*0770*/  @P1 BRA 0x150 ;
```

### the capacity of the two constant caches -- 32 lines, exactly the declared L0

```
kernel              constant_set_edge32
mechanism           a constant reference costs the referencing instruction's latency when the line is in the L0 the immediate path reads, one miss penalty when it is only in the L1 constant cache, and both penalties when it is in neither
owning spec         spec-05 section 7
measured            cycles per immediate constant reference by one warp = 4.545, bound spread 0.0021 over 15 repetitions [ada-measured]
expected            cycles per immediate constant reference by one warp = 4 [ada-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0021
interval            27925.0000 cycles over 6144 operations and 64 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              100 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0140*/  IMAD.MOV.U32 R6, RZ, RZ, RZ ;
/*0150*/  IADD3 R5, R5, c[0x3][0x0], RZ ;
/*0160*/  IADD3 R6, R6, 0x1, RZ ;
/*0170*/  LOP3.LUT R5, R5, c[0x3][0x40], RZ, 0x3c, !PT ;
/*0180*/  ISETP.NE.AND P1, PT, R6, 0x40, PT ;
/*0190*/  IADD3 R5, R5, c[0x3][0x80], RZ ;
/*01a0*/  LOP3.LUT R5, R5, c[0x3][0xc0], RZ, 0x3c, !PT ;
/*01b0*/  IADD3 R5, R5, c[0x3][0x100], RZ ;
/*01c0*/  LOP3.LUT R5, R5, c[0x3][0x140], RZ, 0x3c, !PT ;
/*01d0*/  IADD3 R5, R5, c[0x3][0x180], RZ ;
/*01e0*/  LOP3.LUT R5, R5, c[0x3][0x1c0], RZ, 0x3c, !PT ;
/*01f0*/  IADD3 R5, R5, c[0x3][0x200], RZ ;
/*0200*/  LOP3.LUT R5, R5, c[0x3][0x240], RZ, 0x3c, !PT ;
/*0210*/  IADD3 R5, R5, c[0x3][0x280], RZ ;
/*0220*/  LOP3.LUT R5, R5, c[0x3][0x2c0], RZ, 0x3c, !PT ;
/*0230*/  IADD3 R5, R5, c[0x3][0x300], RZ ;
/*0240*/  LOP3.LUT R5, R5, c[0x3][0x340], RZ, 0x3c, !PT ;
/*0250*/  IADD3 R5, R5, c[0x3][0x380], RZ ;
/*0260*/  LOP3.LUT R5, R5, c[0x3][0x3c0], RZ, 0x3c, !PT ;
/*0270*/  IADD3 R5, R5, c[0x3][0x400], RZ ;
/*0280*/  LOP3.LUT R5, R5, c[0x3][0x440], RZ, 0x3c, !PT ;
/*0290*/  IADD3 R5, R5, c[0x3][0x480], RZ ;
/*02a0*/  LOP3.LUT R5, R5, c[0x3][0x4c0], RZ, 0x3c, !PT ;
/*02b0*/  IADD3 R5, R5, c[0x3][0x500], RZ ;
/*02c0*/  LOP3.LUT R5, R5, c[0x3][0x540], RZ, 0x3c, !PT ;
/*02d0*/  IADD3 R5, R5, c[0x3][0x580], RZ ;
/*02e0*/  LOP3.LUT R5, R5, c[0x3][0x5c0], RZ, 0x3c, !PT ;
/*02f0*/  IADD3 R5, R5, c[0x3][0x600], RZ ;
/*0300*/  LOP3.LUT R5, R5, c[0x3][0x640], RZ, 0x3c, !PT ;
/*0310*/  IADD3 R5, R5, c[0x3][0x680], RZ ;
/*0320*/  LOP3.LUT R5, R5, c[0x3][0x6c0], RZ, 0x3c, !PT ;
/*0330*/  IADD3 R5, R5, c[0x3][0x700], RZ ;
/*0340*/  LOP3.LUT R5, R5, c[0x3][0x740], RZ, 0x3c, !PT ;
/*0350*/  IADD3 R5, R5, c[0x3][0x780], RZ ;
/*0360*/  LOP3.LUT R5, R5, c[0x3][0x7c0], RZ, 0x3c, !PT ;
/*0370*/  LOP3.LUT R5, R5, c[0x3][0x4], RZ, 0x3c, !PT ;
/*0380*/  IADD3 R5, R5, c[0x3][0x44], RZ ;
/*0390*/  LOP3.LUT R5, R5, c[0x3][0x84], RZ, 0x3c, !PT ;
/*03a0*/  IADD3 R5, R5, c[0x3][0xc4], RZ ;
/*03b0*/  LOP3.LUT R5, R5, c[0x3][0x104], RZ, 0x3c, !PT ;
/*03c0*/  IADD3 R5, R5, c[0x3][0x144], RZ ;
/*03d0*/  LOP3.LUT R5, R5, c[0x3][0x184], RZ, 0x3c, !PT ;
/*03e0*/  IADD3 R5, R5, c[0x3][0x1c4], RZ ;
/*03f0*/  LOP3.LUT R5, R5, c[0x3][0x204], RZ, 0x3c, !PT ;
/*0400*/  IADD3 R5, R5, c[0x3][0x244], RZ ;
/*0410*/  LOP3.LUT R5, R5, c[0x3][0x284], RZ, 0x3c, !PT ;
/*0420*/  IADD3 R5, R5, c[0x3][0x2c4], RZ ;
/*0430*/  LOP3.LUT R5, R5, c[0x3][0x304], RZ, 0x3c, !PT ;
/*0440*/  IADD3 R5, R5, c[0x3][0x344], RZ ;
/*0450*/  LOP3.LUT R5, R5, c[0x3][0x384], RZ, 0x3c, !PT ;
/*0460*/  IADD3 R5, R5, c[0x3][0x3c4], RZ ;
/*0470*/  LOP3.LUT R5, R5, c[0x3][0x404], RZ, 0x3c, !PT ;
/*0480*/  IADD3 R5, R5, c[0x3][0x444], RZ ;
/*0490*/  LOP3.LUT R5, R5, c[0x3][0x484], RZ, 0x3c, !PT ;
/*04a0*/  IADD3 R5, R5, c[0x3][0x4c4], RZ ;
/*04b0*/  LOP3.LUT R5, R5, c[0x3][0x504], RZ, 0x3c, !PT ;
/*04c0*/  IADD3 R5, R5, c[0x3][0x544], RZ ;
/*04d0*/  LOP3.LUT R5, R5, c[0x3][0x584], RZ, 0x3c, !PT ;
/*04e0*/  IADD3 R5, R5, c[0x3][0x5c4], RZ ;
/*04f0*/  LOP3.LUT R5, R5, c[0x3][0x604], RZ, 0x3c, !PT ;
/*0500*/  IADD3 R5, R5, c[0x3][0x644], RZ ;
/*0510*/  LOP3.LUT R5, R5, c[0x3][0x684], RZ, 0x3c, !PT ;
/*0520*/  IADD3 R5, R5, c[0x3][0x6c4], RZ ;
/*0530*/  LOP3.LUT R5, R5, c[0x3][0x704], RZ, 0x3c, !PT ;
/*0540*/  IADD3 R5, R5, c[0x3][0x744], RZ ;
/*0550*/  LOP3.LUT R5, R5, c[0x3][0x784], RZ, 0x3c, !PT ;
/*0560*/  IADD3 R5, R5, c[0x3][0x7c4], RZ ;
/*0570*/  IADD3 R5, R5, c[0x3][0x8], RZ ;
/*0580*/  LOP3.LUT R5, R5, c[0x3][0x48], RZ, 0x3c, !PT ;
/*0590*/  IADD3 R5, R5, c[0x3][0x88], RZ ;
/*05a0*/  LOP3.LUT R5, R5, c[0x3][0xc8], RZ, 0x3c, !PT ;
/*05b0*/  IADD3 R5, R5, c[0x3][0x108], RZ ;
/*05c0*/  LOP3.LUT R5, R5, c[0x3][0x148], RZ, 0x3c, !PT ;
/*05d0*/  IADD3 R5, R5, c[0x3][0x188], RZ ;
/*05e0*/  LOP3.LUT R5, R5, c[0x3][0x1c8], RZ, 0x3c, !PT ;
/*05f0*/  IADD3 R5, R5, c[0x3][0x208], RZ ;
/*0600*/  LOP3.LUT R5, R5, c[0x3][0x248], RZ, 0x3c, !PT ;
/*0610*/  IADD3 R5, R5, c[0x3][0x288], RZ ;
/*0620*/  LOP3.LUT R5, R5, c[0x3][0x2c8], RZ, 0x3c, !PT ;
/*0630*/  IADD3 R5, R5, c[0x3][0x308], RZ ;
/*0640*/  LOP3.LUT R5, R5, c[0x3][0x348], RZ, 0x3c, !PT ;
/*0650*/  IADD3 R5, R5, c[0x3][0x388], RZ ;
/*0660*/  LOP3.LUT R5, R5, c[0x3][0x3c8], RZ, 0x3c, !PT ;
/*0670*/  IADD3 R5, R5, c[0x3][0x408], RZ ;
/*0680*/  LOP3.LUT R5, R5, c[0x3][0x448], RZ, 0x3c, !PT ;
/*0690*/  IADD3 R5, R5, c[0x3][0x488], RZ ;
/*06a0*/  LOP3.LUT R5, R5, c[0x3][0x4c8], RZ, 0x3c, !PT ;
/*06b0*/  IADD3 R5, R5, c[0x3][0x508], RZ ;
/*06c0*/  LOP3.LUT R5, R5, c[0x3][0x548], RZ, 0x3c, !PT ;
/*06d0*/  IADD3 R5, R5, c[0x3][0x588], RZ ;
/*06e0*/  LOP3.LUT R5, R5, c[0x3][0x5c8], RZ, 0x3c, !PT ;
/*06f0*/  IADD3 R5, R5, c[0x3][0x608], RZ ;
/*0700*/  LOP3.LUT R5, R5, c[0x3][0x648], RZ, 0x3c, !PT ;
/*0710*/  IADD3 R5, R5, c[0x3][0x688], RZ ;
/*0720*/  LOP3.LUT R5, R5, c[0x3][0x6c8], RZ, 0x3c, !PT ;
/*0730*/  IADD3 R5, R5, c[0x3][0x708], RZ ;
/*0740*/  LOP3.LUT R5, R5, c[0x3][0x748], RZ, 0x3c, !PT ;
/*0750*/  IADD3 R5, R5, c[0x3][0x788], RZ ;
/*0760*/  LOP3.LUT R5, R5, c[0x3][0x7c8], RZ, 0x3c, !PT ;
/*0770*/  @P1 BRA 0x150 ;
```

### the capacity of the two constant caches -- 96 lines, past the declared L0 and inside the declared L1

```
kernel              constant_set_between
mechanism           a constant reference costs the referencing instruction's latency when the line is in the L0 the immediate path reads, one miss penalty when it is only in the L1 constant cache, and both penalties when it is in neither
owning spec         spec-05 section 7
measured            cycles per immediate constant reference by one warp = 68.903, bound spread 0.0148 over 15 repetitions [ada-measured]
expected            cycles per immediate constant reference by one warp = 83 [assumed]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0148
interval            423340.0000 cycles over 6144 operations and 64 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              100 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0140*/  IMAD.MOV.U32 R6, RZ, RZ, RZ ;
/*0150*/  IADD3 R5, R5, c[0x3][0x0], RZ ;
/*0160*/  IADD3 R6, R6, 0x1, RZ ;
/*0170*/  LOP3.LUT R5, R5, c[0x3][0x40], RZ, 0x3c, !PT ;
/*0180*/  ISETP.NE.AND P1, PT, R6, 0x40, PT ;
/*0190*/  IADD3 R5, R5, c[0x3][0x80], RZ ;
/*01a0*/  LOP3.LUT R5, R5, c[0x3][0xc0], RZ, 0x3c, !PT ;
/*01b0*/  IADD3 R5, R5, c[0x3][0x100], RZ ;
/*01c0*/  LOP3.LUT R5, R5, c[0x3][0x140], RZ, 0x3c, !PT ;
/*01d0*/  IADD3 R5, R5, c[0x3][0x180], RZ ;
/*01e0*/  LOP3.LUT R5, R5, c[0x3][0x1c0], RZ, 0x3c, !PT ;
/*01f0*/  IADD3 R5, R5, c[0x3][0x200], RZ ;
/*0200*/  LOP3.LUT R5, R5, c[0x3][0x240], RZ, 0x3c, !PT ;
/*0210*/  IADD3 R5, R5, c[0x3][0x280], RZ ;
/*0220*/  LOP3.LUT R5, R5, c[0x3][0x2c0], RZ, 0x3c, !PT ;
/*0230*/  IADD3 R5, R5, c[0x3][0x300], RZ ;
/*0240*/  LOP3.LUT R5, R5, c[0x3][0x340], RZ, 0x3c, !PT ;
/*0250*/  IADD3 R5, R5, c[0x3][0x380], RZ ;
/*0260*/  LOP3.LUT R5, R5, c[0x3][0x3c0], RZ, 0x3c, !PT ;
/*0270*/  IADD3 R5, R5, c[0x3][0x400], RZ ;
/*0280*/  LOP3.LUT R5, R5, c[0x3][0x440], RZ, 0x3c, !PT ;
/*0290*/  IADD3 R5, R5, c[0x3][0x480], RZ ;
/*02a0*/  LOP3.LUT R5, R5, c[0x3][0x4c0], RZ, 0x3c, !PT ;
/*02b0*/  IADD3 R5, R5, c[0x3][0x500], RZ ;
/*02c0*/  LOP3.LUT R5, R5, c[0x3][0x540], RZ, 0x3c, !PT ;
/*02d0*/  IADD3 R5, R5, c[0x3][0x580], RZ ;
/*02e0*/  LOP3.LUT R5, R5, c[0x3][0x5c0], RZ, 0x3c, !PT ;
/*02f0*/  IADD3 R5, R5, c[0x3][0x600], RZ ;
/*0300*/  LOP3.LUT R5, R5, c[0x3][0x640], RZ, 0x3c, !PT ;
/*0310*/  IADD3 R5, R5, c[0x3][0x680], RZ ;
/*0320*/  LOP3.LUT R5, R5, c[0x3][0x6c0], RZ, 0x3c, !PT ;
/*0330*/  IADD3 R5, R5, c[0x3][0x700], RZ ;
/*0340*/  LOP3.LUT R5, R5, c[0x3][0x740], RZ, 0x3c, !PT ;
/*0350*/  IADD3 R5, R5, c[0x3][0x780], RZ ;
/*0360*/  LOP3.LUT R5, R5, c[0x3][0x7c0], RZ, 0x3c, !PT ;
/*0370*/  IADD3 R5, R5, c[0x3][0x800], RZ ;
/*0380*/  LOP3.LUT R5, R5, c[0x3][0x840], RZ, 0x3c, !PT ;
/*0390*/  IADD3 R5, R5, c[0x3][0x880], RZ ;
/*03a0*/  LOP3.LUT R5, R5, c[0x3][0x8c0], RZ, 0x3c, !PT ;
/*03b0*/  IADD3 R5, R5, c[0x3][0x900], RZ ;
/*03c0*/  LOP3.LUT R5, R5, c[0x3][0x940], RZ, 0x3c, !PT ;
/*03d0*/  IADD3 R5, R5, c[0x3][0x980], RZ ;
/*03e0*/  LOP3.LUT R5, R5, c[0x3][0x9c0], RZ, 0x3c, !PT ;
/*03f0*/  IADD3 R5, R5, c[0x3][0xa00], RZ ;
/*0400*/  LOP3.LUT R5, R5, c[0x3][0xa40], RZ, 0x3c, !PT ;
/*0410*/  IADD3 R5, R5, c[0x3][0xa80], RZ ;
/*0420*/  LOP3.LUT R5, R5, c[0x3][0xac0], RZ, 0x3c, !PT ;
/*0430*/  IADD3 R5, R5, c[0x3][0xb00], RZ ;
/*0440*/  LOP3.LUT R5, R5, c[0x3][0xb40], RZ, 0x3c, !PT ;
/*0450*/  IADD3 R5, R5, c[0x3][0xb80], RZ ;
/*0460*/  LOP3.LUT R5, R5, c[0x3][0xbc0], RZ, 0x3c, !PT ;
/*0470*/  IADD3 R5, R5, c[0x3][0xc00], RZ ;
/*0480*/  LOP3.LUT R5, R5, c[0x3][0xc40], RZ, 0x3c, !PT ;
/*0490*/  IADD3 R5, R5, c[0x3][0xc80], RZ ;
/*04a0*/  LOP3.LUT R5, R5, c[0x3][0xcc0], RZ, 0x3c, !PT ;
/*04b0*/  IADD3 R5, R5, c[0x3][0xd00], RZ ;
/*04c0*/  LOP3.LUT R5, R5, c[0x3][0xd40], RZ, 0x3c, !PT ;
/*04d0*/  IADD3 R5, R5, c[0x3][0xd80], RZ ;
/*04e0*/  LOP3.LUT R5, R5, c[0x3][0xdc0], RZ, 0x3c, !PT ;
/*04f0*/  IADD3 R5, R5, c[0x3][0xe00], RZ ;
/*0500*/  LOP3.LUT R5, R5, c[0x3][0xe40], RZ, 0x3c, !PT ;
/*0510*/  IADD3 R5, R5, c[0x3][0xe80], RZ ;
/*0520*/  LOP3.LUT R5, R5, c[0x3][0xec0], RZ, 0x3c, !PT ;
/*0530*/  IADD3 R5, R5, c[0x3][0xf00], RZ ;
/*0540*/  LOP3.LUT R5, R5, c[0x3][0xf40], RZ, 0x3c, !PT ;
/*0550*/  IADD3 R5, R5, c[0x3][0xf80], RZ ;
/*0560*/  LOP3.LUT R5, R5, c[0x3][0xfc0], RZ, 0x3c, !PT ;
/*0570*/  IADD3 R5, R5, c[0x3][0x1000], RZ ;
/*0580*/  LOP3.LUT R5, R5, c[0x3][0x1040], RZ, 0x3c, !PT ;
/*0590*/  IADD3 R5, R5, c[0x3][0x1080], RZ ;
/*05a0*/  LOP3.LUT R5, R5, c[0x3][0x10c0], RZ, 0x3c, !PT ;
/*05b0*/  IADD3 R5, R5, c[0x3][0x1100], RZ ;
/*05c0*/  LOP3.LUT R5, R5, c[0x3][0x1140], RZ, 0x3c, !PT ;
/*05d0*/  IADD3 R5, R5, c[0x3][0x1180], RZ ;
/*05e0*/  LOP3.LUT R5, R5, c[0x3][0x11c0], RZ, 0x3c, !PT ;
/*05f0*/  IADD3 R5, R5, c[0x3][0x1200], RZ ;
/*0600*/  LOP3.LUT R5, R5, c[0x3][0x1240], RZ, 0x3c, !PT ;
/*0610*/  IADD3 R5, R5, c[0x3][0x1280], RZ ;
/*0620*/  LOP3.LUT R5, R5, c[0x3][0x12c0], RZ, 0x3c, !PT ;
/*0630*/  IADD3 R5, R5, c[0x3][0x1300], RZ ;
/*0640*/  LOP3.LUT R5, R5, c[0x3][0x1340], RZ, 0x3c, !PT ;
/*0650*/  IADD3 R5, R5, c[0x3][0x1380], RZ ;
/*0660*/  LOP3.LUT R5, R5, c[0x3][0x13c0], RZ, 0x3c, !PT ;
/*0670*/  IADD3 R5, R5, c[0x3][0x1400], RZ ;
/*0680*/  LOP3.LUT R5, R5, c[0x3][0x1440], RZ, 0x3c, !PT ;
/*0690*/  IADD3 R5, R5, c[0x3][0x1480], RZ ;
/*06a0*/  LOP3.LUT R5, R5, c[0x3][0x14c0], RZ, 0x3c, !PT ;
/*06b0*/  IADD3 R5, R5, c[0x3][0x1500], RZ ;
/*06c0*/  LOP3.LUT R5, R5, c[0x3][0x1540], RZ, 0x3c, !PT ;
/*06d0*/  IADD3 R5, R5, c[0x3][0x1580], RZ ;
/*06e0*/  LOP3.LUT R5, R5, c[0x3][0x15c0], RZ, 0x3c, !PT ;
/*06f0*/  IADD3 R5, R5, c[0x3][0x1600], RZ ;
/*0700*/  LOP3.LUT R5, R5, c[0x3][0x1640], RZ, 0x3c, !PT ;
/*0710*/  IADD3 R5, R5, c[0x3][0x1680], RZ ;
/*0720*/  LOP3.LUT R5, R5, c[0x3][0x16c0], RZ, 0x3c, !PT ;
/*0730*/  IADD3 R5, R5, c[0x3][0x1700], RZ ;
/*0740*/  LOP3.LUT R5, R5, c[0x3][0x1740], RZ, 0x3c, !PT ;
/*0750*/  IADD3 R5, R5, c[0x3][0x1780], RZ ;
/*0760*/  LOP3.LUT R5, R5, c[0x3][0x17c0], RZ, 0x3c, !PT ;
/*0770*/  @P1 BRA 0x150 ;
```

### the capacity of the two constant caches -- 256 lines, past both declared capacities

```
kernel              constant_set_outside
mechanism           a constant reference costs the referencing instruction's latency when the line is in the L0 the immediate path reads, one miss penalty when it is only in the L1 constant cache, and both penalties when it is in neither
owning spec         spec-05 section 7
measured            cycles per immediate constant reference by one warp = 68.937, bound spread 0.0392 over 15 repetitions [ada-measured]
expected            cycles per immediate constant reference by one warp = 204 [assumed]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0392
interval            1129471.5000 cycles over 16384 operations and 64 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              261 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0140*/  IMAD.MOV.U32 R6, RZ, RZ, RZ ;
/*0150*/  IADD3 R5, R5, c[0x3][0x0], RZ ;
/*0160*/  IADD3 R6, R6, 0x1, RZ ;
/*0170*/  LOP3.LUT R5, R5, c[0x3][0x40], RZ, 0x3c, !PT ;
/*0180*/  ISETP.NE.AND P1, PT, R6, 0x40, PT ;
/*0190*/  IADD3 R5, R5, c[0x3][0x80], RZ ;
/*01a0*/  LOP3.LUT R5, R5, c[0x3][0xc0], RZ, 0x3c, !PT ;
/*01b0*/  IADD3 R5, R5, c[0x3][0x100], RZ ;
/*01c0*/  LOP3.LUT R5, R5, c[0x3][0x140], RZ, 0x3c, !PT ;
/*01d0*/  IADD3 R5, R5, c[0x3][0x180], RZ ;
/*01e0*/  LOP3.LUT R5, R5, c[0x3][0x1c0], RZ, 0x3c, !PT ;
/*01f0*/  IADD3 R5, R5, c[0x3][0x200], RZ ;
/*0200*/  LOP3.LUT R5, R5, c[0x3][0x240], RZ, 0x3c, !PT ;
/*0210*/  IADD3 R5, R5, c[0x3][0x280], RZ ;
/*0220*/  LOP3.LUT R5, R5, c[0x3][0x2c0], RZ, 0x3c, !PT ;
/*0230*/  IADD3 R5, R5, c[0x3][0x300], RZ ;
/*0240*/  LOP3.LUT R5, R5, c[0x3][0x340], RZ, 0x3c, !PT ;
/*0250*/  IADD3 R5, R5, c[0x3][0x380], RZ ;
/*0260*/  LOP3.LUT R5, R5, c[0x3][0x3c0], RZ, 0x3c, !PT ;
/*0270*/  IADD3 R5, R5, c[0x3][0x400], RZ ;
/*0280*/  LOP3.LUT R5, R5, c[0x3][0x440], RZ, 0x3c, !PT ;
/*0290*/  IADD3 R5, R5, c[0x3][0x480], RZ ;
/*02a0*/  LOP3.LUT R5, R5, c[0x3][0x4c0], RZ, 0x3c, !PT ;
/*02b0*/  IADD3 R5, R5, c[0x3][0x500], RZ ;
/*02c0*/  LOP3.LUT R5, R5, c[0x3][0x540], RZ, 0x3c, !PT ;
/*02d0*/  IADD3 R5, R5, c[0x3][0x580], RZ ;
/*02e0*/  LOP3.LUT R5, R5, c[0x3][0x5c0], RZ, 0x3c, !PT ;
/*02f0*/  IADD3 R5, R5, c[0x3][0x600], RZ ;
/*0300*/  LOP3.LUT R5, R5, c[0x3][0x640], RZ, 0x3c, !PT ;
/*0310*/  IADD3 R5, R5, c[0x3][0x680], RZ ;
/*0320*/  LOP3.LUT R5, R5, c[0x3][0x6c0], RZ, 0x3c, !PT ;
/*0330*/  IADD3 R5, R5, c[0x3][0x700], RZ ;
/*0340*/  LOP3.LUT R5, R5, c[0x3][0x740], RZ, 0x3c, !PT ;
/*0350*/  IADD3 R5, R5, c[0x3][0x780], RZ ;
/*0360*/  LOP3.LUT R5, R5, c[0x3][0x7c0], RZ, 0x3c, !PT ;
/*0370*/  IADD3 R5, R5, c[0x3][0x800], RZ ;
/*0380*/  LOP3.LUT R5, R5, c[0x3][0x840], RZ, 0x3c, !PT ;
/*0390*/  IADD3 R5, R5, c[0x3][0x880], RZ ;
/*03a0*/  LOP3.LUT R5, R5, c[0x3][0x8c0], RZ, 0x3c, !PT ;
/*03b0*/  IADD3 R5, R5, c[0x3][0x900], RZ ;
/*03c0*/  LOP3.LUT R5, R5, c[0x3][0x940], RZ, 0x3c, !PT ;
/*03d0*/  IADD3 R5, R5, c[0x3][0x980], RZ ;
/*03e0*/  LOP3.LUT R5, R5, c[0x3][0x9c0], RZ, 0x3c, !PT ;
/*03f0*/  IADD3 R5, R5, c[0x3][0xa00], RZ ;
/*0400*/  LOP3.LUT R5, R5, c[0x3][0xa40], RZ, 0x3c, !PT ;
/*0410*/  IADD3 R5, R5, c[0x3][0xa80], RZ ;
/*0420*/  LOP3.LUT R5, R5, c[0x3][0xac0], RZ, 0x3c, !PT ;
/*0430*/  IADD3 R5, R5, c[0x3][0xb00], RZ ;
/*0440*/  LOP3.LUT R5, R5, c[0x3][0xb40], RZ, 0x3c, !PT ;
/*0450*/  IADD3 R5, R5, c[0x3][0xb80], RZ ;
/*0460*/  LOP3.LUT R5, R5, c[0x3][0xbc0], RZ, 0x3c, !PT ;
/*0470*/  IADD3 R5, R5, c[0x3][0xc00], RZ ;
/*0480*/  LOP3.LUT R5, R5, c[0x3][0xc40], RZ, 0x3c, !PT ;
/*0490*/  IADD3 R5, R5, c[0x3][0xc80], RZ ;
/*04a0*/  LOP3.LUT R5, R5, c[0x3][0xcc0], RZ, 0x3c, !PT ;
/*04b0*/  IADD3 R5, R5, c[0x3][0xd00], RZ ;
/*04c0*/  LOP3.LUT R5, R5, c[0x3][0xd40], RZ, 0x3c, !PT ;
/*04d0*/  IADD3 R5, R5, c[0x3][0xd80], RZ ;
/*04e0*/  LOP3.LUT R5, R5, c[0x3][0xdc0], RZ, 0x3c, !PT ;
/*04f0*/  IADD3 R5, R5, c[0x3][0xe00], RZ ;
/*0500*/  LOP3.LUT R5, R5, c[0x3][0xe40], RZ, 0x3c, !PT ;
/*0510*/  IADD3 R5, R5, c[0x3][0xe80], RZ ;
/*0520*/  LOP3.LUT R5, R5, c[0x3][0xec0], RZ, 0x3c, !PT ;
/*0530*/  IADD3 R5, R5, c[0x3][0xf00], RZ ;
/*0540*/  LOP3.LUT R5, R5, c[0x3][0xf40], RZ, 0x3c, !PT ;
/*0550*/  IADD3 R5, R5, c[0x3][0xf80], RZ ;
/*0560*/  LOP3.LUT R5, R5, c[0x3][0xfc0], RZ, 0x3c, !PT ;
/*0570*/  IADD3 R5, R5, c[0x3][0x1000], RZ ;
/*0580*/  LOP3.LUT R5, R5, c[0x3][0x1040], RZ, 0x3c, !PT ;
/*0590*/  IADD3 R5, R5, c[0x3][0x1080], RZ ;
/*05a0*/  LOP3.LUT R5, R5, c[0x3][0x10c0], RZ, 0x3c, !PT ;
/*05b0*/  IADD3 R5, R5, c[0x3][0x1100], RZ ;
/*05c0*/  LOP3.LUT R5, R5, c[0x3][0x1140], RZ, 0x3c, !PT ;
/*05d0*/  IADD3 R5, R5, c[0x3][0x1180], RZ ;
/*05e0*/  LOP3.LUT R5, R5, c[0x3][0x11c0], RZ, 0x3c, !PT ;
/*05f0*/  IADD3 R5, R5, c[0x3][0x1200], RZ ;
/*0600*/  LOP3.LUT R5, R5, c[0x3][0x1240], RZ, 0x3c, !PT ;
/*0610*/  IADD3 R5, R5, c[0x3][0x1280], RZ ;
/*0620*/  LOP3.LUT R5, R5, c[0x3][0x12c0], RZ, 0x3c, !PT ;
/*0630*/  IADD3 R5, R5, c[0x3][0x1300], RZ ;
/*0640*/  LOP3.LUT R5, R5, c[0x3][0x1340], RZ, 0x3c, !PT ;
/*0650*/  IADD3 R5, R5, c[0x3][0x1380], RZ ;
/*0660*/  LOP3.LUT R5, R5, c[0x3][0x13c0], RZ, 0x3c, !PT ;
/*0670*/  IADD3 R5, R5, c[0x3][0x1400], RZ ;
/*0680*/  LOP3.LUT R5, R5, c[0x3][0x1440], RZ, 0x3c, !PT ;
/*0690*/  IADD3 R5, R5, c[0x3][0x1480], RZ ;
/*06a0*/  LOP3.LUT R5, R5, c[0x3][0x14c0], RZ, 0x3c, !PT ;
/*06b0*/  IADD3 R5, R5, c[0x3][0x1500], RZ ;
/*06c0*/  LOP3.LUT R5, R5, c[0x3][0x1540], RZ, 0x3c, !PT ;
/*06d0*/  IADD3 R5, R5, c[0x3][0x1580], RZ ;
/*06e0*/  LOP3.LUT R5, R5, c[0x3][0x15c0], RZ, 0x3c, !PT ;
/*06f0*/  IADD3 R5, R5, c[0x3][0x1600], RZ ;
/*0700*/  LOP3.LUT R5, R5, c[0x3][0x1640], RZ, 0x3c, !PT ;
/*0710*/  IADD3 R5, R5, c[0x3][0x1680], RZ ;
/*0720*/  LOP3.LUT R5, R5, c[0x3][0x16c0], RZ, 0x3c, !PT ;
/*0730*/  IADD3 R5, R5, c[0x3][0x1700], RZ ;
/*0740*/  LOP3.LUT R5, R5, c[0x3][0x1740], RZ, 0x3c, !PT ;
/*0750*/  IADD3 R5, R5, c[0x3][0x1780], RZ ;
/*0760*/  LOP3.LUT R5, R5, c[0x3][0x17c0], RZ, 0x3c, !PT ;
/*0770*/  IADD3 R5, R5, c[0x3][0x1800], RZ ;
/*0780*/  LOP3.LUT R5, R5, c[0x3][0x1840], RZ, 0x3c, !PT ;
/*0790*/  IADD3 R5, R5, c[0x3][0x1880], RZ ;
/*07a0*/  LOP3.LUT R5, R5, c[0x3][0x18c0], RZ, 0x3c, !PT ;
/*07b0*/  IADD3 R5, R5, c[0x3][0x1900], RZ ;
/*07c0*/  LOP3.LUT R5, R5, c[0x3][0x1940], RZ, 0x3c, !PT ;
/*07d0*/  IADD3 R5, R5, c[0x3][0x1980], RZ ;
/*07e0*/  LOP3.LUT R5, R5, c[0x3][0x19c0], RZ, 0x3c, !PT ;
/*07f0*/  IADD3 R5, R5, c[0x3][0x1a00], RZ ;
/*0800*/  LOP3.LUT R5, R5, c[0x3][0x1a40], RZ, 0x3c, !PT ;
/*0810*/  IADD3 R5, R5, c[0x3][0x1a80], RZ ;
/*0820*/  LOP3.LUT R5, R5, c[0x3][0x1ac0], RZ, 0x3c, !PT ;
/*0830*/  IADD3 R5, R5, c[0x3][0x1b00], RZ ;
/*0840*/  LOP3.LUT R5, R5, c[0x3][0x1b40], RZ, 0x3c, !PT ;
/*0850*/  IADD3 R5, R5, c[0x3][0x1b80], RZ ;
/*0860*/  LOP3.LUT R5, R5, c[0x3][0x1bc0], RZ, 0x3c, !PT ;
/*0870*/  IADD3 R5, R5, c[0x3][0x1c00], RZ ;
/*0880*/  LOP3.LUT R5, R5, c[0x3][0x1c40], RZ, 0x3c, !PT ;
/*0890*/  IADD3 R5, R5, c[0x3][0x1c80], RZ ;
/*08a0*/  LOP3.LUT R5, R5, c[0x3][0x1cc0], RZ, 0x3c, !PT ;
/*08b0*/  IADD3 R5, R5, c[0x3][0x1d00], RZ ;
/*08c0*/  LOP3.LUT R5, R5, c[0x3][0x1d40], RZ, 0x3c, !PT ;
/*08d0*/  IADD3 R5, R5, c[0x3][0x1d80], RZ ;
/*08e0*/  LOP3.LUT R5, R5, c[0x3][0x1dc0], RZ, 0x3c, !PT ;
/*08f0*/  IADD3 R5, R5, c[0x3][0x1e00], RZ ;
/*0900*/  LOP3.LUT R5, R5, c[0x3][0x1e40], RZ, 0x3c, !PT ;
/*0910*/  IADD3 R5, R5, c[0x3][0x1e80], RZ ;
/*0920*/  LOP3.LUT R5, R5, c[0x3][0x1ec0], RZ, 0x3c, !PT ;
/*0930*/  IADD3 R5, R5, c[0x3][0x1f00], RZ ;
/*0940*/  LOP3.LUT R5, R5, c[0x3][0x1f40], RZ, 0x3c, !PT ;
/*0950*/  IADD3 R5, R5, c[0x3][0x1f80], RZ ;
/*0960*/  LOP3.LUT R5, R5, c[0x3][0x1fc0], RZ, 0x3c, !PT ;
/*0970*/  IADD3 R5, R5, c[0x3][0x2000], RZ ;
/*0980*/  LOP3.LUT R5, R5, c[0x3][0x2040], RZ, 0x3c, !PT ;
/*0990*/  IADD3 R5, R5, c[0x3][0x2080], RZ ;
/*09a0*/  LOP3.LUT R5, R5, c[0x3][0x20c0], RZ, 0x3c, !PT ;
/*09b0*/  IADD3 R5, R5, c[0x3][0x2100], RZ ;
/*09c0*/  LOP3.LUT R5, R5, c[0x3][0x2140], RZ, 0x3c, !PT ;
/*09d0*/  IADD3 R5, R5, c[0x3][0x2180], RZ ;
/*09e0*/  LOP3.LUT R5, R5, c[0x3][0x21c0], RZ, 0x3c, !PT ;
/*09f0*/  IADD3 R5, R5, c[0x3][0x2200], RZ ;
/*0a00*/  LOP3.LUT R5, R5, c[0x3][0x2240], RZ, 0x3c, !PT ;
/*0a10*/  IADD3 R5, R5, c[0x3][0x2280], RZ ;
/*0a20*/  LOP3.LUT R5, R5, c[0x3][0x22c0], RZ, 0x3c, !PT ;
/*0a30*/  IADD3 R5, R5, c[0x3][0x2300], RZ ;
/*0a40*/  LOP3.LUT R5, R5, c[0x3][0x2340], RZ, 0x3c, !PT ;
/*0a50*/  IADD3 R5, R5, c[0x3][0x2380], RZ ;
/*0a60*/  LOP3.LUT R5, R5, c[0x3][0x23c0], RZ, 0x3c, !PT ;
/*0a70*/  IADD3 R5, R5, c[0x3][0x2400], RZ ;
/*0a80*/  LOP3.LUT R5, R5, c[0x3][0x2440], RZ, 0x3c, !PT ;
/*0a90*/  IADD3 R5, R5, c[0x3][0x2480], RZ ;
/*0aa0*/  LOP3.LUT R5, R5, c[0x3][0x24c0], RZ, 0x3c, !PT ;
/*0ab0*/  IADD3 R5, R5, c[0x3][0x2500], RZ ;
/*0ac0*/  LOP3.LUT R5, R5, c[0x3][0x2540], RZ, 0x3c, !PT ;
/*0ad0*/  IADD3 R5, R5, c[0x3][0x2580], RZ ;
/*0ae0*/  LOP3.LUT R5, R5, c[0x3][0x25c0], RZ, 0x3c, !PT ;
/*0af0*/  IADD3 R5, R5, c[0x3][0x2600], RZ ;
/*0b00*/  LOP3.LUT R5, R5, c[0x3][0x2640], RZ, 0x3c, !PT ;
/*0b10*/  IADD3 R5, R5, c[0x3][0x2680], RZ ;
/*0b20*/  LOP3.LUT R5, R5, c[0x3][0x26c0], RZ, 0x3c, !PT ;
/*0b30*/  IADD3 R5, R5, c[0x3][0x2700], RZ ;
/*0b40*/  LOP3.LUT R5, R5, c[0x3][0x2740], RZ, 0x3c, !PT ;
/*0b50*/  IADD3 R5, R5, c[0x3][0x2780], RZ ;
/*0b60*/  LOP3.LUT R5, R5, c[0x3][0x27c0], RZ, 0x3c, !PT ;
/*0b70*/  IADD3 R5, R5, c[0x3][0x2800], RZ ;
/*0b80*/  LOP3.LUT R5, R5, c[0x3][0x2840], RZ, 0x3c, !PT ;
/*0b90*/  IADD3 R5, R5, c[0x3][0x2880], RZ ;
/*0ba0*/  LOP3.LUT R5, R5, c[0x3][0x28c0], RZ, 0x3c, !PT ;
/*0bb0*/  IADD3 R5, R5, c[0x3][0x2900], RZ ;
/*0bc0*/  LOP3.LUT R5, R5, c[0x3][0x2940], RZ, 0x3c, !PT ;
/*0bd0*/  IADD3 R5, R5, c[0x3][0x2980], RZ ;
/*0be0*/  LOP3.LUT R5, R5, c[0x3][0x29c0], RZ, 0x3c, !PT ;
/*0bf0*/  IADD3 R5, R5, c[0x3][0x2a00], RZ ;
/*0c00*/  LOP3.LUT R5, R5, c[0x3][0x2a40], RZ, 0x3c, !PT ;
/*0c10*/  IADD3 R5, R5, c[0x3][0x2a80], RZ ;
/*0c20*/  LOP3.LUT R5, R5, c[0x3][0x2ac0], RZ, 0x3c, !PT ;
/*0c30*/  IADD3 R5, R5, c[0x3][0x2b00], RZ ;
/*0c40*/  LOP3.LUT R5, R5, c[0x3][0x2b40], RZ, 0x3c, !PT ;
/*0c50*/  IADD3 R5, R5, c[0x3][0x2b80], RZ ;
/*0c60*/  LOP3.LUT R5, R5, c[0x3][0x2bc0], RZ, 0x3c, !PT ;
/*0c70*/  IADD3 R5, R5, c[0x3][0x2c00], RZ ;
/*0c80*/  LOP3.LUT R5, R5, c[0x3][0x2c40], RZ, 0x3c, !PT ;
/*0c90*/  IADD3 R5, R5, c[0x3][0x2c80], RZ ;
/*0ca0*/  LOP3.LUT R5, R5, c[0x3][0x2cc0], RZ, 0x3c, !PT ;
/*0cb0*/  IADD3 R5, R5, c[0x3][0x2d00], RZ ;
/*0cc0*/  LOP3.LUT R5, R5, c[0x3][0x2d40], RZ, 0x3c, !PT ;
/*0cd0*/  IADD3 R5, R5, c[0x3][0x2d80], RZ ;
/*0ce0*/  LOP3.LUT R5, R5, c[0x3][0x2dc0], RZ, 0x3c, !PT ;
/*0cf0*/  IADD3 R5, R5, c[0x3][0x2e00], RZ ;
/*0d00*/  LOP3.LUT R5, R5, c[0x3][0x2e40], RZ, 0x3c, !PT ;
/*0d10*/  IADD3 R5, R5, c[0x3][0x2e80], RZ ;
/*0d20*/  LOP3.LUT R5, R5, c[0x3][0x2ec0], RZ, 0x3c, !PT ;
/*0d30*/  IADD3 R5, R5, c[0x3][0x2f00], RZ ;
/*0d40*/  LOP3.LUT R5, R5, c[0x3][0x2f40], RZ, 0x3c, !PT ;
/*0d50*/  IADD3 R5, R5, c[0x3][0x2f80], RZ ;
/*0d60*/  LOP3.LUT R5, R5, c[0x3][0x2fc0], RZ, 0x3c, !PT ;
/*0d70*/  IADD3 R5, R5, c[0x3][0x3000], RZ ;
/*0d80*/  LOP3.LUT R5, R5, c[0x3][0x3040], RZ, 0x3c, !PT ;
/*0d90*/  IADD3 R5, R5, c[0x3][0x3080], RZ ;
/*0da0*/  LOP3.LUT R5, R5, c[0x3][0x30c0], RZ, 0x3c, !PT ;
/*0db0*/  IADD3 R5, R5, c[0x3][0x3100], RZ ;
/*0dc0*/  LOP3.LUT R5, R5, c[0x3][0x3140], RZ, 0x3c, !PT ;
/*0dd0*/  IADD3 R5, R5, c[0x3][0x3180], RZ ;
/*0de0*/  LOP3.LUT R5, R5, c[0x3][0x31c0], RZ, 0x3c, !PT ;
/*0df0*/  IADD3 R5, R5, c[0x3][0x3200], RZ ;
/*0e00*/  LOP3.LUT R5, R5, c[0x3][0x3240], RZ, 0x3c, !PT ;
/*0e10*/  IADD3 R5, R5, c[0x3][0x3280], RZ ;
/*0e20*/  LOP3.LUT R5, R5, c[0x3][0x32c0], RZ, 0x3c, !PT ;
/*0e30*/  IADD3 R5, R5, c[0x3][0x3300], RZ ;
/*0e40*/  LOP3.LUT R5, R5, c[0x3][0x3340], RZ, 0x3c, !PT ;
/*0e50*/  IADD3 R5, R5, c[0x3][0x3380], RZ ;
/*0e60*/  LOP3.LUT R5, R5, c[0x3][0x33c0], RZ, 0x3c, !PT ;
/*0e70*/  IADD3 R5, R5, c[0x3][0x3400], RZ ;
/*0e80*/  LOP3.LUT R5, R5, c[0x3][0x3440], RZ, 0x3c, !PT ;
/*0e90*/  IADD3 R5, R5, c[0x3][0x3480], RZ ;
/*0ea0*/  LOP3.LUT R5, R5, c[0x3][0x34c0], RZ, 0x3c, !PT ;
/*0eb0*/  IADD3 R5, R5, c[0x3][0x3500], RZ ;
/*0ec0*/  LOP3.LUT R5, R5, c[0x3][0x3540], RZ, 0x3c, !PT ;
/*0ed0*/  IADD3 R5, R5, c[0x3][0x3580], RZ ;
/*0ee0*/  LOP3.LUT R5, R5, c[0x3][0x35c0], RZ, 0x3c, !PT ;
/*0ef0*/  IADD3 R5, R5, c[0x3][0x3600], RZ ;
/*0f00*/  LOP3.LUT R5, R5, c[0x3][0x3640], RZ, 0x3c, !PT ;
/*0f10*/  IADD3 R5, R5, c[0x3][0x3680], RZ ;
/*0f20*/  LOP3.LUT R5, R5, c[0x3][0x36c0], RZ, 0x3c, !PT ;
/*0f30*/  IADD3 R5, R5, c[0x3][0x3700], RZ ;
/*0f40*/  LOP3.LUT R5, R5, c[0x3][0x3740], RZ, 0x3c, !PT ;
/*0f50*/  IADD3 R5, R5, c[0x3][0x3780], RZ ;
/*0f60*/  LOP3.LUT R5, R5, c[0x3][0x37c0], RZ, 0x3c, !PT ;
/*0f70*/  IADD3 R5, R5, c[0x3][0x3800], RZ ;
/*0f80*/  LOP3.LUT R5, R5, c[0x3][0x3840], RZ, 0x3c, !PT ;
/*0f90*/  IADD3 R5, R5, c[0x3][0x3880], RZ ;
/*0fa0*/  LOP3.LUT R5, R5, c[0x3][0x38c0], RZ, 0x3c, !PT ;
/*0fb0*/  IADD3 R5, R5, c[0x3][0x3900], RZ ;
/*0fc0*/  LOP3.LUT R5, R5, c[0x3][0x3940], RZ, 0x3c, !PT ;
/*0fd0*/  IADD3 R5, R5, c[0x3][0x3980], RZ ;
/*0fe0*/  LOP3.LUT R5, R5, c[0x3][0x39c0], RZ, 0x3c, !PT ;
/*0ff0*/  IADD3 R5, R5, c[0x3][0x3a00], RZ ;
/*1000*/  LOP3.LUT R5, R5, c[0x3][0x3a40], RZ, 0x3c, !PT ;
/*1010*/  IADD3 R5, R5, c[0x3][0x3a80], RZ ;
/*1020*/  LOP3.LUT R5, R5, c[0x3][0x3ac0], RZ, 0x3c, !PT ;
/*1030*/  IADD3 R5, R5, c[0x3][0x3b00], RZ ;
/*1040*/  LOP3.LUT R5, R5, c[0x3][0x3b40], RZ, 0x3c, !PT ;
/*1050*/  IADD3 R5, R5, c[0x3][0x3b80], RZ ;
/*1060*/  LOP3.LUT R5, R5, c[0x3][0x3bc0], RZ, 0x3c, !PT ;
/*1070*/  IADD3 R5, R5, c[0x3][0x3c00], RZ ;
/*1080*/  LOP3.LUT R5, R5, c[0x3][0x3c40], RZ, 0x3c, !PT ;
/*1090*/  IADD3 R5, R5, c[0x3][0x3c80], RZ ;
/*10a0*/  LOP3.LUT R5, R5, c[0x3][0x3cc0], RZ, 0x3c, !PT ;
/*10b0*/  IADD3 R5, R5, c[0x3][0x3d00], RZ ;
/*10c0*/  LOP3.LUT R5, R5, c[0x3][0x3d40], RZ, 0x3c, !PT ;
/*10d0*/  IADD3 R5, R5, c[0x3][0x3d80], RZ ;
/*10e0*/  LOP3.LUT R5, R5, c[0x3][0x3dc0], RZ, 0x3c, !PT ;
/*10f0*/  IADD3 R5, R5, c[0x3][0x3e00], RZ ;
/*1100*/  LOP3.LUT R5, R5, c[0x3][0x3e40], RZ, 0x3c, !PT ;
/*1110*/  IADD3 R5, R5, c[0x3][0x3e80], RZ ;
/*1120*/  LOP3.LUT R5, R5, c[0x3][0x3ec0], RZ, 0x3c, !PT ;
/*1130*/  IADD3 R5, R5, c[0x3][0x3f00], RZ ;
/*1140*/  LOP3.LUT R5, R5, c[0x3][0x3f40], RZ, 0x3c, !PT ;
/*1150*/  IADD3 R5, R5, c[0x3][0x3f80], RZ ;
/*1160*/  LOP3.LUT R5, R5, c[0x3][0x3fc0], RZ, 0x3c, !PT ;
/*1170*/  @!P1 CALL.REL.NOINC 0x1190 ;
/*1180*/  BRA 0x150 ;
```

### control-bit dependence -- 1 dependent chain

```
kernel              control_bits_chain1
mechanism           the stall counter in the control bits is the producer latency minus the distance the compiler scheduled, so a chain with more independent work in it issues at a shorter cadence
owning spec         spec-04 section 5
measured            cycles per FFMA issued by one warp = 4.141, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per FFMA issued by one warp = 4.031 [sass-derived]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            67840.0000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              69 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  I2FP.F32.U32 R7, R4 ;
/*0160*/  MOV R8, RZ ;
/*0170*/  FFMA R7, R5, R7, R6 ;
/*0180*/  IADD3 R8, R8, 0x1, RZ ;
/*0190*/  FFMA R7, R5, R7, R6 ;
/*01a0*/  ISETP.NE.AND P1, PT, R8, 0x100, PT ;
/*01b0*/  FFMA R7, R5, R7, R6 ;
/*01c0*/  FFMA R7, R5, R7, R6 ;
/*01d0*/  FFMA R7, R5, R7, R6 ;
/*01e0*/  FFMA R7, R5, R7, R6 ;
/*01f0*/  FFMA R7, R5, R7, R6 ;
/*0200*/  FFMA R7, R5, R7, R6 ;
/*0210*/  FFMA R7, R5, R7, R6 ;
/*0220*/  FFMA R7, R5, R7, R6 ;
/*0230*/  FFMA R7, R5, R7, R6 ;
/*0240*/  FFMA R7, R5, R7, R6 ;
/*0250*/  FFMA R7, R5, R7, R6 ;
/*0260*/  FFMA R7, R5, R7, R6 ;
/*0270*/  FFMA R7, R5, R7, R6 ;
/*0280*/  FFMA R7, R5, R7, R6 ;
/*0290*/  FFMA R7, R5, R7, R6 ;
/*02a0*/  FFMA R7, R5, R7, R6 ;
/*02b0*/  FFMA R7, R5, R7, R6 ;
/*02c0*/  FFMA R7, R5, R7, R6 ;
/*02d0*/  FFMA R7, R5, R7, R6 ;
/*02e0*/  FFMA R7, R5, R7, R6 ;
/*02f0*/  FFMA R7, R5, R7, R6 ;
/*0300*/  FFMA R7, R5, R7, R6 ;
/*0310*/  FFMA R7, R5, R7, R6 ;
/*0320*/  FFMA R7, R5, R7, R6 ;
/*0330*/  FFMA R7, R5, R7, R6 ;
/*0340*/  FFMA R7, R5, R7, R6 ;
/*0350*/  FFMA R7, R5, R7, R6 ;
/*0360*/  FFMA R7, R5, R7, R6 ;
/*0370*/  FFMA R7, R5, R7, R6 ;
/*0380*/  FFMA R7, R5, R7, R6 ;
/*0390*/  FFMA R7, R5, R7, R6 ;
/*03a0*/  FFMA R7, R5, R7, R6 ;
/*03b0*/  FFMA R7, R5, R7, R6 ;
/*03c0*/  FFMA R7, R5, R7, R6 ;
/*03d0*/  FFMA R7, R5, R7, R6 ;
/*03e0*/  FFMA R7, R5, R7, R6 ;
/*03f0*/  FFMA R7, R5, R7, R6 ;
/*0400*/  FFMA R7, R5, R7, R6 ;
/*0410*/  FFMA R7, R5, R7, R6 ;
/*0420*/  FFMA R7, R5, R7, R6 ;
/*0430*/  FFMA R7, R5, R7, R6 ;
/*0440*/  FFMA R7, R5, R7, R6 ;
/*0450*/  FFMA R7, R5, R7, R6 ;
/*0460*/  FFMA R7, R5, R7, R6 ;
/*0470*/  FFMA R7, R5, R7, R6 ;
/*0480*/  FFMA R7, R5, R7, R6 ;
/*0490*/  FFMA R7, R5, R7, R6 ;
/*04a0*/  FFMA R7, R5, R7, R6 ;
/*04b0*/  FFMA R7, R5, R7, R6 ;
/*04c0*/  FFMA R7, R5, R7, R6 ;
/*04d0*/  FFMA R7, R5, R7, R6 ;
/*04e0*/  FFMA R7, R5, R7, R6 ;
/*04f0*/  FFMA R7, R5, R7, R6 ;
/*0500*/  FFMA R7, R5, R7, R6 ;
/*0510*/  FFMA R7, R5, R7, R6 ;
/*0520*/  FFMA R7, R5, R7, R6 ;
/*0530*/  FFMA R7, R5, R7, R6 ;
/*0540*/  FFMA R7, R5, R7, R6 ;
/*0550*/  FFMA R7, R5, R7, R6 ;
/*0560*/  FFMA R7, R5, R7, R6 ;
/*0570*/  FFMA R7, R5, R7, R6 ;
/*0580*/  FFMA R7, R5, R7, R6 ;
/*0590*/  @P1 BRA 0x170 ;
```

### control-bit dependence -- 2 independent chains

```
kernel              control_bits_chain2
mechanism           the stall counter in the control bits is the producer latency minus the distance the compiler scheduled, so a chain with more independent work in it issues at a shorter cadence
owning spec         spec-04 section 5
measured            cycles per FFMA issued by one warp = 2.063, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per FFMA issued by one warp = 2.023 [sass-derived]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            67591.0000 cycles over 32768 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              135 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  IADD3 R7, R4, 0x1, RZ ;
/*0160*/  I2FP.F32.U32 R10, R4 ;
/*0170*/  MOV R8, RZ ;
/*0180*/  I2FP.F32.U32 R7, R7 ;
/*0190*/  FFMA R9, R5.reuse, R10, R6.reuse ;
/*01a0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*01b0*/  IADD3 R8, R8, 0x1, RZ ;
/*01c0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*01d0*/  FFMA R7, R5, R7, R6 ;
/*01e0*/  ISETP.NE.AND P1, PT, R8, 0x100, PT ;
/*01f0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0200*/  FFMA R7, R5, R7, R6 ;
/*0210*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0220*/  FFMA R7, R5, R7, R6 ;
/*0230*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0240*/  FFMA R7, R5, R7, R6 ;
/*0250*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0260*/  FFMA R7, R5, R7, R6 ;
/*0270*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0280*/  FFMA R7, R5, R7, R6 ;
/*0290*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*02a0*/  FFMA R7, R5, R7, R6 ;
/*02b0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*02c0*/  FFMA R7, R5, R7, R6 ;
/*02d0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*02e0*/  FFMA R7, R5, R7, R6 ;
/*02f0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0300*/  FFMA R7, R5, R7, R6 ;
/*0310*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0320*/  FFMA R7, R5, R7, R6 ;
/*0330*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0340*/  FFMA R7, R5, R7, R6 ;
/*0350*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0360*/  FFMA R7, R5, R7, R6 ;
/*0370*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0380*/  FFMA R7, R5, R7, R6 ;
/*0390*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*03a0*/  FFMA R7, R5, R7, R6 ;
/*03b0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*03c0*/  FFMA R7, R5, R7, R6 ;
/*03d0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*03e0*/  FFMA R7, R5, R7, R6 ;
/*03f0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0400*/  FFMA R7, R5, R7, R6 ;
/*0410*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0420*/  FFMA R7, R5, R7, R6 ;
/*0430*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0440*/  FFMA R7, R5, R7, R6 ;
/*0450*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0460*/  FFMA R7, R5, R7, R6 ;
/*0470*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0480*/  FFMA R7, R5, R7, R6 ;
/*0490*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*04a0*/  FFMA R7, R5, R7, R6 ;
/*04b0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*04c0*/  FFMA R7, R5, R7, R6 ;
/*04d0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*04e0*/  FFMA R7, R5, R7, R6 ;
/*04f0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0500*/  FFMA R7, R5, R7, R6 ;
/*0510*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0520*/  FFMA R7, R5, R7, R6 ;
/*0530*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0540*/  FFMA R7, R5, R7, R6 ;
/*0550*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0560*/  FFMA R7, R5, R7, R6 ;
/*0570*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0580*/  FFMA R7, R5, R7, R6 ;
/*0590*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*05a0*/  FFMA R7, R5, R7, R6 ;
/*05b0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*05c0*/  FFMA R7, R5, R7, R6 ;
/*05d0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*05e0*/  FFMA R7, R5, R7, R6 ;
/*05f0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0600*/  FFMA R7, R5, R7, R6 ;
/*0610*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0620*/  FFMA R7, R5, R7, R6 ;
/*0630*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0640*/  FFMA R7, R5, R7, R6 ;
/*0650*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0660*/  FFMA R7, R5, R7, R6 ;
/*0670*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0680*/  FFMA R7, R5, R7, R6 ;
/*0690*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*06a0*/  FFMA R7, R5, R7, R6 ;
/*06b0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*06c0*/  FFMA R7, R5, R7, R6 ;
/*06d0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*06e0*/  FFMA R7, R5, R7, R6 ;
/*06f0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0700*/  FFMA R7, R5, R7, R6 ;
/*0710*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0720*/  FFMA R7, R5, R7, R6 ;
/*0730*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0740*/  FFMA R7, R5, R7, R6 ;
/*0750*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0760*/  FFMA R7, R5, R7, R6 ;
/*0770*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0780*/  FFMA R7, R5, R7, R6 ;
/*0790*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*07a0*/  FFMA R7, R5, R7, R6 ;
/*07b0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*07c0*/  FFMA R7, R5, R7, R6 ;
/*07d0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*07e0*/  FFMA R7, R5, R7, R6 ;
/*07f0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0800*/  FFMA R7, R5, R7, R6 ;
/*0810*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0820*/  FFMA R7, R5, R7, R6 ;
/*0830*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0840*/  FFMA R7, R5, R7, R6 ;
/*0850*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0860*/  FFMA R7, R5, R7, R6 ;
/*0870*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0880*/  FFMA R7, R5, R7, R6 ;
/*0890*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*08a0*/  FFMA R7, R5, R7, R6 ;
/*08b0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*08c0*/  FFMA R7, R5, R7, R6 ;
/*08d0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*08e0*/  FFMA R7, R5, R7, R6 ;
/*08f0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0900*/  FFMA R7, R5, R7, R6 ;
/*0910*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0920*/  FFMA R7, R5, R7, R6 ;
/*0930*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0940*/  FFMA R7, R5, R7, R6 ;
/*0950*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0960*/  FFMA R7, R5, R7, R6 ;
/*0970*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0980*/  FFMA R7, R5, R7, R6 ;
/*0990*/  FFMA R10, R5.reuse, R9, R6.reuse ;
/*09a0*/  FFMA R7, R5, R7, R6 ;
/*09b0*/  @P1 BRA 0x190 ;
```

### control-bit dependence -- 3 independent chains

```
kernel              control_bits_chain3
mechanism           the stall counter in the control bits is the producer latency minus the distance the compiler scheduled, so a chain with more independent work in it issues at a shorter cadence
owning spec         spec-04 section 5
measured            cycles per FFMA issued by one warp = 1.380, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per FFMA issued by one warp = 1.354 [sass-derived]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            67851.0000 cycles over 49152 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              201 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  IADD3 R7, R4.reuse, 0x2, RZ ;
/*0160*/  IADD3 R8, R4, 0x1, RZ ;
/*0170*/  I2FP.F32.U32 R10, R4 ;
/*0180*/  MOV R12, RZ ;
/*0190*/  I2FP.F32.U32 R7, R7 ;
/*01a0*/  I2FP.F32.U32 R11, R8 ;
/*01b0*/  FFMA R9, R5.reuse, R10, R6.reuse ;
/*01c0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*01d0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*01e0*/  IADD3 R12, R12, 0x1, RZ ;
/*01f0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0200*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0210*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0220*/  ISETP.NE.AND P1, PT, R12, 0x100, PT ;
/*0230*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0240*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0250*/  FFMA R7, R5, R7, R6 ;
/*0260*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0270*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0280*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0290*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*02a0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*02b0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*02c0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*02d0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*02e0*/  FFMA R7, R5, R7, R6 ;
/*02f0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0300*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0310*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0320*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0330*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0340*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0350*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0360*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0370*/  FFMA R7, R5, R7, R6 ;
/*0380*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0390*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*03a0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*03b0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*03c0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*03d0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*03e0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*03f0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0400*/  FFMA R7, R5, R7, R6 ;
/*0410*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0420*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0430*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0440*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0450*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0460*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0470*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0480*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0490*/  FFMA R7, R5, R7, R6 ;
/*04a0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*04b0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*04c0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*04d0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*04e0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*04f0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0500*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0510*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0520*/  FFMA R7, R5, R7, R6 ;
/*0530*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0540*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0550*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0560*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0570*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0580*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0590*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*05a0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*05b0*/  FFMA R7, R5, R7, R6 ;
/*05c0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*05d0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*05e0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*05f0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0600*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0610*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0620*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0630*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0640*/  FFMA R7, R5, R7, R6 ;
/*0650*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0660*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0670*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0680*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0690*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*06a0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*06b0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*06c0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*06d0*/  FFMA R7, R5, R7, R6 ;
/*06e0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*06f0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0700*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0710*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0720*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0730*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0740*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0750*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0760*/  FFMA R7, R5, R7, R6 ;
/*0770*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0780*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0790*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*07a0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*07b0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*07c0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*07d0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*07e0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*07f0*/  FFMA R7, R5, R7, R6 ;
/*0800*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0810*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0820*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0830*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0840*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0850*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0860*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0870*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0880*/  FFMA R7, R5, R7, R6 ;
/*0890*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*08a0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*08b0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*08c0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*08d0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*08e0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*08f0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0900*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0910*/  FFMA R7, R5, R7, R6 ;
/*0920*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0930*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0940*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0950*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0960*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0970*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0980*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0990*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*09a0*/  FFMA R7, R5, R7, R6 ;
/*09b0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*09c0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*09d0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*09e0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*09f0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0a00*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0a10*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0a20*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0a30*/  FFMA R7, R5, R7, R6 ;
/*0a40*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0a50*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0a60*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0a70*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0a80*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0a90*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0aa0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0ab0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0ac0*/  FFMA R7, R5, R7, R6 ;
/*0ad0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0ae0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0af0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0b00*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0b10*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0b20*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0b30*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0b40*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0b50*/  FFMA R7, R5, R7, R6 ;
/*0b60*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0b70*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0b80*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0b90*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0ba0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0bb0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0bc0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0bd0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0be0*/  FFMA R7, R5, R7, R6 ;
/*0bf0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0c00*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0c10*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0c20*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0c30*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0c40*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0c50*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0c60*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0c70*/  FFMA R7, R5, R7, R6 ;
/*0c80*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0c90*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0ca0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0cb0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0cc0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0cd0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0ce0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0cf0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0d00*/  FFMA R7, R5, R7, R6 ;
/*0d10*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0d20*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0d30*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0d40*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0d50*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0d60*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0d70*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0d80*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0d90*/  FFMA R7, R5, R7, R6 ;
/*0da0*/  FFMA R10, R5.reuse, R9, R6.reuse ;
/*0db0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0dc0*/  FFMA R7, R5, R7, R6 ;
/*0dd0*/  @P1 BRA 0x1b0 ;
```

### control-bit dependence -- 4 independent chains

```
kernel              control_bits_chain4
mechanism           the stall counter in the control bits is the producer latency minus the distance the compiler scheduled, so a chain with more independent work in it issues at a shorter cadence
owning spec         spec-04 section 5
measured            cycles per FFMA issued by one warp = 1.051, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per FFMA issued by one warp = 1.031 [sass-derived]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            68886.0000 cycles over 65536 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              268 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  IADD3 R7, R4.reuse, 0x3, RZ ;
/*0160*/  IADD3 R8, R4.reuse, 0x2, RZ ;
/*0170*/  IADD3 R9, R4, 0x1, RZ ;
/*0180*/  I2FP.F32.U32 R12, R4 ;
/*0190*/  MOV R10, RZ ;
/*01a0*/  I2FP.F32.U32 R7, R7 ;
/*01b0*/  I2FP.F32.U32 R13, R8 ;
/*01c0*/  I2FP.F32.U32 R9, R9 ;
/*01d0*/  FFMA R11, R5.reuse, R12, R6.reuse ;
/*01e0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*01f0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0200*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0210*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0220*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0230*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0240*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0250*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0260*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0270*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0280*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0290*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*02a0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*02b0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*02c0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*02d0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*02e0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*02f0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0300*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0310*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0320*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0330*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0340*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0350*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0360*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0370*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0380*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0390*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*03a0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*03b0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*03c0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*03d0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*03e0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*03f0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0400*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0410*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0420*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0430*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0440*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0450*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0460*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0470*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0480*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0490*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*04a0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*04b0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*04c0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*04d0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*04e0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*04f0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0500*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0510*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0520*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0530*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0540*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0550*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0560*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0570*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0580*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0590*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*05a0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*05b0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*05c0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*05d0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*05e0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*05f0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0600*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0610*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0620*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0630*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0640*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0650*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0660*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0670*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0680*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0690*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*06a0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*06b0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*06c0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*06d0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*06e0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*06f0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0700*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0710*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0720*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0730*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0740*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0750*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0760*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0770*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0780*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0790*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*07a0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*07b0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*07c0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*07d0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*07e0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*07f0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0800*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0810*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0820*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0830*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0840*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0850*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0860*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0870*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0880*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0890*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*08a0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*08b0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*08c0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*08d0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*08e0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*08f0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0900*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0910*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0920*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0930*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0940*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0950*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0960*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0970*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0980*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0990*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*09a0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*09b0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*09c0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*09d0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*09e0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*09f0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0a00*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0a10*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0a20*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0a30*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0a40*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0a50*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0a60*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0a70*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0a80*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0a90*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0aa0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0ab0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0ac0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0ad0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0ae0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0af0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0b00*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0b10*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0b20*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0b30*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0b40*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0b50*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0b60*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0b70*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0b80*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0b90*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0ba0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0bb0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0bc0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0bd0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0be0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0bf0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0c00*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0c10*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0c20*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0c30*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0c40*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0c50*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0c60*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0c70*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0c80*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0c90*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0ca0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0cb0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0cc0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0cd0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0ce0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0cf0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0d00*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0d10*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0d20*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0d30*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0d40*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0d50*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0d60*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0d70*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0d80*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0d90*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0da0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0db0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0dc0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0dd0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0de0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0df0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0e00*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0e10*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0e20*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0e30*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0e40*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0e50*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0e60*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0e70*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0e80*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0e90*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0ea0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0eb0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0ec0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0ed0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0ee0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0ef0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0f00*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0f10*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0f20*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0f30*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0f40*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0f50*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0f60*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0f70*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0f80*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0f90*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0fa0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0fb0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*0fc0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*0fd0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*0fe0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*0ff0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*1000*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*1010*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*1020*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*1030*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*1040*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*1050*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*1060*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*1070*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*1080*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*1090*/  IADD3 R10, R10, 0x1, RZ ;
/*10a0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*10b0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*10c0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*10d0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*10e0*/  ISETP.NE.AND P1, PT, R10, 0x100, PT ;
/*10f0*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*1100*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*1110*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*1120*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*1130*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*1140*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*1150*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*1160*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*1170*/  FFMA R11, R5.reuse, R11, R6.reuse ;
/*1180*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*1190*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*11a0*/  FFMA R7, R5.reuse, R7, R6.reuse ;
/*11b0*/  FFMA R12, R5.reuse, R11, R6.reuse ;
/*11c0*/  FFMA R9, R5.reuse, R9, R6.reuse ;
/*11d0*/  FFMA R13, R5.reuse, R13, R6.reuse ;
/*11e0*/  FFMA R7, R5, R7, R6 ;
/*11f0*/  @!P1 CALL.REL.NOINC 0x1210 ;
/*1200*/  BRA 0x1d0 ;
```

### divergence -- one path, the whole warp

```
kernel              divergence_way01
mechanism           a warp is one instruction stream, so lanes that take different paths execute those paths one after another and every lane pays for the paths it is not on
owning spec         spec-04 section 10
measured            cycles per FFMA executed by one lane of a divergent warp = 4.281, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per FFMA executed by one lane of a divergent warp = 4 [ada-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            35074.0000 cycles over 8192 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              37 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  MOV R8, RZ ;
/*0160*/  MOV R17, R5 ;
/*0170*/  FFMA R7, R5, R17, R6 ;
/*0180*/  IADD3 R8, R8, 0x1, RZ ;
/*0190*/  FFMA R7, R5, R7, R6 ;
/*01a0*/  ISETP.NE.AND P1, PT, R8, 0x100, PT ;
/*01b0*/  FFMA R7, R5, R7, R6 ;
/*01c0*/  FFMA R7, R5, R7, R6 ;
/*01d0*/  FFMA R7, R5, R7, R6 ;
/*01e0*/  FFMA R7, R5, R7, R6 ;
/*01f0*/  FFMA R7, R5, R7, R6 ;
/*0200*/  FFMA R7, R5, R7, R6 ;
/*0210*/  FFMA R7, R5, R7, R6 ;
/*0220*/  FFMA R7, R5, R7, R6 ;
/*0230*/  FFMA R7, R5, R7, R6 ;
/*0240*/  FFMA R7, R5, R7, R6 ;
/*0250*/  FFMA R7, R5, R7, R6 ;
/*0260*/  FFMA R7, R5, R7, R6 ;
/*0270*/  FFMA R7, R5, R7, R6 ;
/*0280*/  FFMA R7, R5, R7, R6 ;
/*0290*/  FFMA R7, R5, R7, R6 ;
/*02a0*/  FFMA R7, R5, R7, R6 ;
/*02b0*/  FFMA R7, R5, R7, R6 ;
/*02c0*/  FFMA R7, R5, R7, R6 ;
/*02d0*/  FFMA R7, R5, R7, R6 ;
/*02e0*/  FFMA R7, R5, R7, R6 ;
/*02f0*/  FFMA R7, R5, R7, R6 ;
/*0300*/  FFMA R7, R5, R7, R6 ;
/*0310*/  FFMA R7, R5, R7, R6 ;
/*0320*/  FFMA R7, R5, R7, R6 ;
/*0330*/  FFMA R7, R5, R7, R6 ;
/*0340*/  FFMA R7, R5, R7, R6 ;
/*0350*/  FFMA R7, R5, R7, R6 ;
/*0360*/  FFMA R7, R5, R7, R6 ;
/*0370*/  FFMA R7, R5, R7, R6 ;
/*0380*/  FFMA R17, R5, R7, R6 ;
/*0390*/  @P1 BRA 0x170 ;
```

### divergence -- two paths, 16 lanes each

```
kernel              divergence_way02
mechanism           a warp is one instruction stream, so lanes that take different paths execute those paths one after another and every lane pays for the paths it is not on
owning spec         spec-04 section 10
measured            cycles per FFMA executed by one lane of a divergent warp = 8.220, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per FFMA executed by one lane of a divergent warp = 8 [ada-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            67338.0000 cycles over 8192 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              72 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0160*/  ISETP.NE.AND P1, PT, R9, RZ, PT ;
/*0170*/  IADD3 R8, R6, 0x1, RZ ;
/*0180*/  MOV R11, RZ ;
/*0190*/  MOV R4, R6 ;
/*01a0*/  @!P1 FFMA R10, R6.reuse, R4, R7.reuse ;
/*01b0*/  ISETP.NE.AND P2, PT, R9, RZ, PT ;
/*01c0*/  IADD3 R11, R11, 0x1, RZ ;
/*01d0*/  @!P1 FFMA R10, R6, R10, R7 ;
/*01e0*/  ISETP.NE.AND P3, PT, R11, 0x100, PT ;
/*01f0*/  @!P1 FFMA R10, R6, R10, R7 ;
/*0200*/  @!P1 FFMA R10, R6, R10, R7 ;
/*0210*/  @!P1 FFMA R10, R6, R10, R7 ;
/*0220*/  @!P1 FFMA R10, R6, R10, R7 ;
/*0230*/  @!P1 FFMA R10, R6, R10, R7 ;
/*0240*/  @!P1 FFMA R4, R6, R10, R7 ;
/*0250*/  @P2 FFMA R10, R8, R4, R7 ;
/*0260*/  @P2 FFMA R10, R8, R10, R7 ;
/*0270*/  @P2 FFMA R10, R8, R10, R7 ;
/*0280*/  @P2 FFMA R10, R8, R10, R7 ;
/*0290*/  @P2 FFMA R10, R8, R10, R7 ;
/*02a0*/  @P2 FFMA R10, R8, R10, R7 ;
/*02b0*/  @P2 FFMA R10, R8, R10, R7 ;
/*02c0*/  @P2 FFMA R4, R8, R10, R7 ;
/*02d0*/  @!P1 FFMA R10, R6, R4, R7 ;
/*02e0*/  @!P1 FFMA R10, R6, R10, R7 ;
/*02f0*/  @!P1 FFMA R10, R6, R10, R7 ;
/*0300*/  @!P1 FFMA R10, R6, R10, R7 ;
/*0310*/  @!P1 FFMA R10, R6, R10, R7 ;
/*0320*/  @!P1 FFMA R10, R6, R10, R7 ;
/*0330*/  @!P1 FFMA R10, R6, R10, R7 ;
/*0340*/  @!P1 FFMA R4, R6, R10, R7 ;
/*0350*/  @P2 FFMA R10, R8, R4, R7 ;
/*0360*/  @P2 FFMA R10, R8, R10, R7 ;
/*0370*/  @P2 FFMA R10, R8, R10, R7 ;
/*0380*/  @P2 FFMA R10, R8, R10, R7 ;
/*0390*/  @P2 FFMA R10, R8, R10, R7 ;
/*03a0*/  @P2 FFMA R10, R8, R10, R7 ;
/*03b0*/  @P2 FFMA R10, R8, R10, R7 ;
/*03c0*/  @P2 FFMA R4, R8, R10, R7 ;
/*03d0*/  @!P1 FFMA R10, R6, R4, R7 ;
/*03e0*/  @!P1 FFMA R10, R6, R10, R7 ;
/*03f0*/  @!P1 FFMA R10, R6, R10, R7 ;
/*0400*/  @!P1 FFMA R10, R6, R10, R7 ;
/*0410*/  @!P1 FFMA R10, R6, R10, R7 ;
/*0420*/  @!P1 FFMA R10, R6, R10, R7 ;
/*0430*/  @!P1 FFMA R10, R6, R10, R7 ;
/*0440*/  @!P1 FFMA R4, R6, R10, R7 ;
/*0450*/  @P2 FFMA R10, R8, R4, R7 ;
/*0460*/  @P2 FFMA R10, R8, R10, R7 ;
/*0470*/  @P2 FFMA R10, R8, R10, R7 ;
/*0480*/  @P2 FFMA R10, R8, R10, R7 ;
/*0490*/  @P2 FFMA R10, R8, R10, R7 ;
/*04a0*/  @P2 FFMA R10, R8, R10, R7 ;
/*04b0*/  @P2 FFMA R10, R8, R10, R7 ;
/*04c0*/  @P2 FFMA R4, R8, R10, R7 ;
/*04d0*/  @!P1 FFMA R10, R6, R4, R7 ;
/*04e0*/  @!P1 FFMA R10, R6, R10, R7 ;
/*04f0*/  @!P1 FFMA R10, R6, R10, R7 ;
/*0500*/  @!P1 FFMA R10, R6, R10, R7 ;
/*0510*/  @!P1 FFMA R10, R6, R10, R7 ;
/*0520*/  @!P1 FFMA R10, R6, R10, R7 ;
/*0530*/  @!P1 FFMA R10, R6, R10, R7 ;
/*0540*/  @!P1 FFMA R4, R6, R10, R7 ;
/*0550*/  @P2 FFMA R10, R8, R4, R7 ;
/*0560*/  @P2 FFMA R10, R8, R10, R7 ;
/*0570*/  @P2 FFMA R10, R8, R10, R7 ;
/*0580*/  @P2 FFMA R10, R8, R10, R7 ;
/*0590*/  @P2 FFMA R10, R8, R10, R7 ;
/*05a0*/  @P2 FFMA R10, R8, R10, R7 ;
/*05b0*/  @P2 FFMA R10, R8, R10, R7 ;
/*05c0*/  @P2 FFMA R4, R8, R10, R7 ;
/*05d0*/  @P3 BRA 0x1a0 ;
```

### divergence -- four paths, 8 lanes each

```
kernel              divergence_way04
mechanism           a warp is one instruction stream, so lanes that take different paths execute those paths one after another and every lane pays for the paths it is not on
owning spec         spec-04 section 10
measured            cycles per FFMA executed by one lane of a divergent warp = 16.220, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per FFMA executed by one lane of a divergent warp = 16 [ada-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            132876.0000 cycles over 8192 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              139 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0170*/  ISETP.NE.AND P1, PT, R8, RZ, PT ;
/*0180*/  IADD3 R11, R7.reuse, 0x2, RZ ;
/*0190*/  IADD3 R13, R7, 0x3, RZ ;
/*01a0*/  MOV R10, RZ ;
/*01b0*/  MOV R4, R7 ;
/*01c0*/  @!P1 FFMA R15, R7, R4, R6 ;
/*01d0*/  ISETP.NE.AND P3, PT, R8, 0x1, PT ;
/*01e0*/  ISETP.NE.AND P4, PT, R8.reuse, 0x2, PT ;
/*01f0*/  @!P1 FFMA R15, R7.reuse, R15, R6.reuse ;
/*0200*/  ISETP.NE.AND P2, PT, R8, 0x3, PT ;
/*0210*/  IADD3 R10, R10, 0x1, RZ ;
/*0220*/  @!P1 FFMA R15, R7, R15, R6 ;
/*0230*/  @!P1 FFMA R15, R7, R15, R6 ;
/*0240*/  @!P1 FFMA R15, R7, R15, R6 ;
/*0250*/  @!P1 FFMA R15, R7, R15, R6 ;
/*0260*/  @!P1 FFMA R15, R7, R15, R6 ;
/*0270*/  @!P1 FFMA R4, R7, R15, R6 ;
/*0280*/  @!P3 FFMA R15, R9, R4, R6 ;
/*0290*/  @!P3 FFMA R15, R9, R15, R6 ;
/*02a0*/  @!P3 FFMA R15, R9, R15, R6 ;
/*02b0*/  @!P3 FFMA R15, R9, R15, R6 ;
/*02c0*/  @!P3 FFMA R15, R9, R15, R6 ;
/*02d0*/  @!P3 FFMA R15, R9, R15, R6 ;
/*02e0*/  @!P3 FFMA R15, R9, R15, R6 ;
/*02f0*/  @!P3 FFMA R4, R9, R15, R6 ;
/*0300*/  @!P4 FFMA R15, R11, R4, R6 ;
/*0310*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0320*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0330*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0340*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0350*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0360*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0370*/  @!P4 FFMA R4, R11, R15, R6 ;
/*0380*/  @!P2 FFMA R15, R13, R4, R6 ;
/*0390*/  @!P2 FFMA R15, R13, R15, R6 ;
/*03a0*/  @!P2 FFMA R15, R13, R15, R6 ;
/*03b0*/  @!P2 FFMA R15, R13, R15, R6 ;
/*03c0*/  @!P2 FFMA R15, R13, R15, R6 ;
/*03d0*/  @!P2 FFMA R15, R13, R15, R6 ;
/*03e0*/  @!P2 FFMA R15, R13, R15, R6 ;
/*03f0*/  @!P2 FFMA R4, R13, R15, R6 ;
/*0400*/  @!P1 FFMA R15, R7, R4, R6 ;
/*0410*/  @!P1 FFMA R15, R7, R15, R6 ;
/*0420*/  @!P1 FFMA R15, R7, R15, R6 ;
/*0430*/  @!P1 FFMA R15, R7, R15, R6 ;
/*0440*/  @!P1 FFMA R15, R7, R15, R6 ;
/*0450*/  @!P1 FFMA R15, R7, R15, R6 ;
/*0460*/  @!P1 FFMA R15, R7, R15, R6 ;
/*0470*/  @!P1 FFMA R4, R7, R15, R6 ;
/*0480*/  @!P3 FFMA R15, R9, R4, R6 ;
/*0490*/  @!P3 FFMA R15, R9, R15, R6 ;
/*04a0*/  @!P3 FFMA R15, R9, R15, R6 ;
/*04b0*/  @!P3 FFMA R15, R9, R15, R6 ;
/*04c0*/  @!P3 FFMA R15, R9, R15, R6 ;
/*04d0*/  @!P3 FFMA R15, R9, R15, R6 ;
/*04e0*/  @!P3 FFMA R15, R9, R15, R6 ;
/*04f0*/  @!P3 FFMA R4, R9, R15, R6 ;
/*0500*/  @!P4 FFMA R15, R11, R4, R6 ;
/*0510*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0520*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0530*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0540*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0550*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0560*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0570*/  @!P4 FFMA R4, R11, R15, R6 ;
/*0580*/  @!P2 FFMA R15, R13, R4, R6 ;
/*0590*/  @!P2 FFMA R15, R13, R15, R6 ;
/*05a0*/  @!P2 FFMA R15, R13, R15, R6 ;
/*05b0*/  @!P2 FFMA R15, R13, R15, R6 ;
/*05c0*/  @!P2 FFMA R15, R13, R15, R6 ;
/*05d0*/  @!P2 FFMA R15, R13, R15, R6 ;
/*05e0*/  @!P2 FFMA R15, R13, R15, R6 ;
/*05f0*/  @!P2 FFMA R4, R13, R15, R6 ;
/*0600*/  @!P1 FFMA R15, R7, R4, R6 ;
/*0610*/  @!P1 FFMA R15, R7, R15, R6 ;
/*0620*/  @!P1 FFMA R15, R7, R15, R6 ;
/*0630*/  @!P1 FFMA R15, R7, R15, R6 ;
/*0640*/  @!P1 FFMA R15, R7, R15, R6 ;
/*0650*/  @!P1 FFMA R15, R7, R15, R6 ;
/*0660*/  @!P1 FFMA R15, R7, R15, R6 ;
/*0670*/  @!P1 FFMA R4, R7, R15, R6 ;
/*0680*/  @!P3 FFMA R15, R9, R4, R6 ;
/*0690*/  @!P3 FFMA R15, R9, R15, R6 ;
/*06a0*/  @!P3 FFMA R15, R9, R15, R6 ;
/*06b0*/  @!P3 FFMA R15, R9, R15, R6 ;
/*06c0*/  @!P3 FFMA R15, R9, R15, R6 ;
/*06d0*/  @!P3 FFMA R15, R9, R15, R6 ;
/*06e0*/  @!P3 FFMA R15, R9, R15, R6 ;
/*06f0*/  @!P3 FFMA R4, R9, R15, R6 ;
/*0700*/  @!P4 FFMA R15, R11, R4, R6 ;
/*0710*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0720*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0730*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0740*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0750*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0760*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0770*/  @!P4 FFMA R4, R11, R15, R6 ;
/*0780*/  @!P2 FFMA R15, R13, R4, R6 ;
/*0790*/  @!P2 FFMA R15, R13, R15, R6 ;
/*07a0*/  @!P2 FFMA R15, R13, R15, R6 ;
/*07b0*/  @!P2 FFMA R15, R13, R15, R6 ;
/*07c0*/  @!P2 FFMA R15, R13, R15, R6 ;
/*07d0*/  @!P2 FFMA R15, R13, R15, R6 ;
/*07e0*/  @!P2 FFMA R15, R13, R15, R6 ;
/*07f0*/  @!P2 FFMA R4, R13, R15, R6 ;
/*0800*/  @!P1 FFMA R15, R7, R4, R6 ;
/*0810*/  @!P1 FFMA R15, R7, R15, R6 ;
/*0820*/  @!P1 FFMA R15, R7, R15, R6 ;
/*0830*/  @!P1 FFMA R15, R7, R15, R6 ;
/*0840*/  @!P1 FFMA R15, R7, R15, R6 ;
/*0850*/  @!P1 FFMA R15, R7, R15, R6 ;
/*0860*/  @!P1 FFMA R15, R7, R15, R6 ;
/*0870*/  @!P1 FFMA R4, R7, R15, R6 ;
/*0880*/  @!P3 FFMA R15, R9, R4, R6 ;
/*0890*/  @!P3 FFMA R15, R9, R15, R6 ;
/*08a0*/  @!P3 FFMA R15, R9, R15, R6 ;
/*08b0*/  @!P3 FFMA R15, R9, R15, R6 ;
/*08c0*/  @!P3 FFMA R15, R9, R15, R6 ;
/*08d0*/  @!P3 FFMA R15, R9, R15, R6 ;
/*08e0*/  @!P3 FFMA R15, R9, R15, R6 ;
/*08f0*/  @!P3 FFMA R4, R9, R15, R6 ;
/*0900*/  ISETP.NE.AND P3, PT, R10, 0x100, PT ;
/*0910*/  @!P4 FFMA R15, R11, R4, R6 ;
/*0920*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0930*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0940*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0950*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0960*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0970*/  @!P4 FFMA R15, R11, R15, R6 ;
/*0980*/  @!P4 FFMA R4, R11, R15, R6 ;
/*0990*/  @!P2 FFMA R15, R13, R4, R6 ;
/*09a0*/  @!P2 FFMA R15, R13, R15, R6 ;
/*09b0*/  @!P2 FFMA R15, R13, R15, R6 ;
/*09c0*/  @!P2 FFMA R15, R13, R15, R6 ;
/*09d0*/  @!P2 FFMA R15, R13, R15, R6 ;
/*09e0*/  @!P2 FFMA R15, R13, R15, R6 ;
/*09f0*/  @!P2 FFMA R15, R13, R15, R6 ;
/*0a00*/  @!P2 FFMA R4, R13, R15, R6 ;
/*0a10*/  @P3 BRA 0x1c0 ;
```

### divergence -- eight paths, 4 lanes each

```
kernel              divergence_way08
mechanism           a warp is one instruction stream, so lanes that take different paths execute those paths one after another and every lane pays for the paths it is not on
owning spec         spec-04 section 10
measured            cycles per FFMA executed by one lane of a divergent warp = 33.683, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per FFMA executed by one lane of a divergent warp = 32 [ada-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            275929.0000 cycles over 8192 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              288 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0170*/  ISETP.NE.AND P0, PT, R7, RZ, PT ;
/*0180*/  IADD3 R11, R5.reuse, 0x2, RZ ;
/*0190*/  P2R R4, PR, RZ, 0x1 ;
/*01a0*/  IADD3 R13, R5.reuse, 0x3, RZ ;
/*01b0*/  IADD3 R15, R5, 0x4, RZ ;
/*01c0*/  IADD3 R17, R5.reuse, 0x5, RZ ;
/*01d0*/  IADD3 R19, R5.reuse, 0x6, RZ ;
/*01e0*/  IADD3 R21, R5, 0x7, RZ ;
/*01f0*/  MOV R8, RZ ;
/*0200*/  MOV R4, R5 ;
/*0210*/  ISETP.NE.AND P1, PT, R7.reuse, RZ, PT ;
/*0220*/  ISETP.NE.AND P0, PT, R7, 0x1, PT ;
/*0230*/  ISETP.NE.AND P2, PT, R7.reuse, 0x3, PT ;
/*0240*/  ISETP.NE.AND P3, PT, R7.reuse, 0x4, PT ;
/*0250*/  ISETP.NE.AND P4, PT, R7.reuse, 0x5, PT ;
/*0260*/  ISETP.NE.AND P5, PT, R7.reuse, 0x6, PT ;
/*0270*/  ISETP.NE.AND P6, PT, R7, 0x7, PT ;
/*0280*/  @!P1 FFMA R23, R5, R4, R6 ;
/*0290*/  P2R R10, PR, RZ, 0x1 ;
/*02a0*/  IADD3 R8, R8, 0x1, RZ ;
/*02b0*/  @!P1 FFMA R23, R5, R23, R6 ;
/*02c0*/  @!P1 FFMA R23, R5, R23, R6 ;
/*02d0*/  @!P1 FFMA R23, R5, R23, R6 ;
/*02e0*/  @!P1 FFMA R23, R5, R23, R6 ;
/*02f0*/  @!P1 FFMA R23, R5, R23, R6 ;
/*0300*/  @!P1 FFMA R23, R5, R23, R6 ;
/*0310*/  @!P1 FFMA R4, R5, R23, R6 ;
/*0320*/  ISETP.NE.AND P1, PT, R7, 0x2, PT ;
/*0330*/  @!P0 FFMA R23, R9, R4, R6 ;
/*0340*/  @!P0 FFMA R23, R9, R23, R6 ;
/*0350*/  @!P0 FFMA R23, R9, R23, R6 ;
/*0360*/  @!P0 FFMA R23, R9, R23, R6 ;
/*0370*/  @!P0 FFMA R23, R9, R23, R6 ;
/*0380*/  @!P0 FFMA R23, R9, R23, R6 ;
/*0390*/  @!P0 FFMA R23, R9, R23, R6 ;
/*03a0*/  @!P0 FFMA R4, R9, R23, R6 ;
/*03b0*/  ISETP.NE.AND P0, PT, R7, RZ, PT ;
/*03c0*/  @!P1 FFMA R23, R11, R4, R6 ;
/*03d0*/  @!P1 FFMA R23, R11, R23, R6 ;
/*03e0*/  @!P1 FFMA R23, R11, R23, R6 ;
/*03f0*/  @!P1 FFMA R23, R11, R23, R6 ;
/*0400*/  @!P1 FFMA R23, R11, R23, R6 ;
/*0410*/  @!P1 FFMA R23, R11, R23, R6 ;
/*0420*/  @!P1 FFMA R23, R11, R23, R6 ;
/*0430*/  @!P1 FFMA R4, R11, R23, R6 ;
/*0440*/  @!P2 FFMA R23, R13, R4, R6 ;
/*0450*/  @!P2 FFMA R23, R13, R23, R6 ;
/*0460*/  @!P2 FFMA R23, R13, R23, R6 ;
/*0470*/  @!P2 FFMA R23, R13, R23, R6 ;
/*0480*/  @!P2 FFMA R23, R13, R23, R6 ;
/*0490*/  @!P2 FFMA R23, R13, R23, R6 ;
/*04a0*/  @!P2 FFMA R23, R13, R23, R6 ;
/*04b0*/  @!P2 FFMA R4, R13, R23, R6 ;
/*04c0*/  @!P3 FFMA R23, R15, R4, R6 ;
/*04d0*/  @!P3 FFMA R23, R15, R23, R6 ;
/*04e0*/  @!P3 FFMA R23, R15, R23, R6 ;
/*04f0*/  @!P3 FFMA R23, R15, R23, R6 ;
/*0500*/  @!P3 FFMA R23, R15, R23, R6 ;
/*0510*/  @!P3 FFMA R23, R15, R23, R6 ;
/*0520*/  @!P3 FFMA R23, R15, R23, R6 ;
/*0530*/  @!P3 FFMA R4, R15, R23, R6 ;
/*0540*/  @!P4 FFMA R23, R17, R4, R6 ;
/*0550*/  @!P4 FFMA R23, R17, R23, R6 ;
/*0560*/  @!P4 FFMA R23, R17, R23, R6 ;
/*0570*/  @!P4 FFMA R23, R17, R23, R6 ;
/*0580*/  @!P4 FFMA R23, R17, R23, R6 ;
/*0590*/  @!P4 FFMA R23, R17, R23, R6 ;
/*05a0*/  @!P4 FFMA R23, R17, R23, R6 ;
/*05b0*/  @!P4 FFMA R4, R17, R23, R6 ;
/*05c0*/  @!P5 FFMA R23, R19, R4, R6 ;
/*05d0*/  @!P5 FFMA R23, R19, R23, R6 ;
/*05e0*/  @!P5 FFMA R23, R19, R23, R6 ;
/*05f0*/  @!P5 FFMA R23, R19, R23, R6 ;
/*0600*/  @!P5 FFMA R23, R19, R23, R6 ;
/*0610*/  @!P5 FFMA R23, R19, R23, R6 ;
/*0620*/  @!P5 FFMA R23, R19, R23, R6 ;
/*0630*/  @!P5 FFMA R4, R19, R23, R6 ;
/*0640*/  @!P6 FFMA R23, R21, R4, R6 ;
/*0650*/  @!P6 FFMA R23, R21, R23, R6 ;
/*0660*/  @!P6 FFMA R23, R21, R23, R6 ;
/*0670*/  @!P6 FFMA R23, R21, R23, R6 ;
/*0680*/  @!P6 FFMA R23, R21, R23, R6 ;
/*0690*/  @!P6 FFMA R23, R21, R23, R6 ;
/*06a0*/  @!P6 FFMA R23, R21, R23, R6 ;
/*06b0*/  @!P6 FFMA R4, R21, R23, R6 ;
/*06c0*/  @!P0 FFMA R23, R5, R4, R6 ;
/*06d0*/  @!P0 FFMA R23, R5, R23, R6 ;
/*06e0*/  @!P0 FFMA R23, R5, R23, R6 ;
/*06f0*/  @!P0 FFMA R23, R5, R23, R6 ;
/*0700*/  @!P0 FFMA R23, R5, R23, R6 ;
/*0710*/  @!P0 FFMA R23, R5, R23, R6 ;
/*0720*/  @!P0 FFMA R23, R5, R23, R6 ;
/*0730*/  @!P0 FFMA R4, R5, R23, R6 ;
/*0740*/  ISETP.NE.AND P0, PT, R10, RZ, PT ;
/*0750*/  P2R R10, PR, RZ, 0x1 ;
/*0760*/  @!P0 FFMA R23, R9, R4, R6 ;
/*0770*/  @!P0 FFMA R23, R9, R23, R6 ;
/*0780*/  @!P0 FFMA R23, R9, R23, R6 ;
/*0790*/  @!P0 FFMA R23, R9, R23, R6 ;
/*07a0*/  @!P0 FFMA R23, R9, R23, R6 ;
/*07b0*/  @!P0 FFMA R23, R9, R23, R6 ;
/*07c0*/  @!P0 FFMA R23, R9, R23, R6 ;
/*07d0*/  @!P0 FFMA R4, R9, R23, R6 ;
/*07e0*/  ISETP.NE.AND P0, PT, R7, RZ, PT ;
/*07f0*/  @!P1 FFMA R23, R11, R4, R6 ;
/*0800*/  @!P1 FFMA R23, R11, R23, R6 ;
/*0810*/  @!P1 FFMA R23, R11, R23, R6 ;
/*0820*/  @!P1 FFMA R23, R11, R23, R6 ;
/*0830*/  @!P1 FFMA R23, R11, R23, R6 ;
/*0840*/  @!P1 FFMA R23, R11, R23, R6 ;
/*0850*/  @!P1 FFMA R23, R11, R23, R6 ;
/*0860*/  @!P1 FFMA R4, R11, R23, R6 ;
/*0870*/  @!P2 FFMA R23, R13, R4, R6 ;
/*0880*/  @!P2 FFMA R23, R13, R23, R6 ;
/*0890*/  @!P2 FFMA R23, R13, R23, R6 ;
/*08a0*/  @!P2 FFMA R23, R13, R23, R6 ;
/*08b0*/  @!P2 FFMA R23, R13, R23, R6 ;
/*08c0*/  @!P2 FFMA R23, R13, R23, R6 ;
/*08d0*/  @!P2 FFMA R23, R13, R23, R6 ;
/*08e0*/  @!P2 FFMA R4, R13, R23, R6 ;
/*08f0*/  @!P3 FFMA R23, R15, R4, R6 ;
/*0900*/  @!P3 FFMA R23, R15, R23, R6 ;
/*0910*/  @!P3 FFMA R23, R15, R23, R6 ;
/*0920*/  @!P3 FFMA R23, R15, R23, R6 ;
/*0930*/  @!P3 FFMA R23, R15, R23, R6 ;
/*0940*/  @!P3 FFMA R23, R15, R23, R6 ;
/*0950*/  @!P3 FFMA R23, R15, R23, R6 ;
/*0960*/  @!P3 FFMA R4, R15, R23, R6 ;
/*0970*/  @!P4 FFMA R23, R17, R4, R6 ;
/*0980*/  @!P4 FFMA R23, R17, R23, R6 ;
/*0990*/  @!P4 FFMA R23, R17, R23, R6 ;
/*09a0*/  @!P4 FFMA R23, R17, R23, R6 ;
/*09b0*/  @!P4 FFMA R23, R17, R23, R6 ;
/*09c0*/  @!P4 FFMA R23, R17, R23, R6 ;
/*09d0*/  @!P4 FFMA R23, R17, R23, R6 ;
/*09e0*/  @!P4 FFMA R4, R17, R23, R6 ;
/*09f0*/  @!P5 FFMA R23, R19, R4, R6 ;
/*0a00*/  @!P5 FFMA R23, R19, R23, R6 ;
/*0a10*/  @!P5 FFMA R23, R19, R23, R6 ;
/*0a20*/  @!P5 FFMA R23, R19, R23, R6 ;
/*0a30*/  @!P5 FFMA R23, R19, R23, R6 ;
/*0a40*/  @!P5 FFMA R23, R19, R23, R6 ;
/*0a50*/  @!P5 FFMA R23, R19, R23, R6 ;
/*0a60*/  @!P5 FFMA R4, R19, R23, R6 ;
/*0a70*/  @!P6 FFMA R23, R21, R4, R6 ;
/*0a80*/  @!P6 FFMA R23, R21, R23, R6 ;
/*0a90*/  @!P6 FFMA R23, R21, R23, R6 ;
/*0aa0*/  @!P6 FFMA R23, R21, R23, R6 ;
/*0ab0*/  @!P6 FFMA R23, R21, R23, R6 ;
/*0ac0*/  @!P6 FFMA R23, R21, R23, R6 ;
/*0ad0*/  @!P6 FFMA R23, R21, R23, R6 ;
/*0ae0*/  @!P6 FFMA R4, R21, R23, R6 ;
/*0af0*/  @!P0 FFMA R23, R5, R4, R6 ;
/*0b00*/  @!P0 FFMA R23, R5, R23, R6 ;
/*0b10*/  @!P0 FFMA R23, R5, R23, R6 ;
/*0b20*/  @!P0 FFMA R23, R5, R23, R6 ;
/*0b30*/  @!P0 FFMA R23, R5, R23, R6 ;
/*0b40*/  @!P0 FFMA R23, R5, R23, R6 ;
/*0b50*/  @!P0 FFMA R23, R5, R23, R6 ;
/*0b60*/  @!P0 FFMA R4, R5, R23, R6 ;
/*0b70*/  ISETP.NE.AND P0, PT, R10, RZ, PT ;
/*0b80*/  P2R R10, PR, RZ, 0x1 ;
/*0b90*/  @!P0 FFMA R23, R9, R4, R6 ;
/*0ba0*/  @!P0 FFMA R23, R9, R23, R6 ;
/*0bb0*/  @!P0 FFMA R23, R9, R23, R6 ;
/*0bc0*/  @!P0 FFMA R23, R9, R23, R6 ;
/*0bd0*/  @!P0 FFMA R23, R9, R23, R6 ;
/*0be0*/  @!P0 FFMA R23, R9, R23, R6 ;
/*0bf0*/  @!P0 FFMA R23, R9, R23, R6 ;
/*0c00*/  @!P0 FFMA R4, R9, R23, R6 ;
/*0c10*/  ISETP.NE.AND P0, PT, R7, RZ, PT ;
/*0c20*/  @!P1 FFMA R23, R11, R4, R6 ;
/*0c30*/  @!P1 FFMA R23, R11, R23, R6 ;
/*0c40*/  @!P1 FFMA R23, R11, R23, R6 ;
/*0c50*/  @!P1 FFMA R23, R11, R23, R6 ;
/*0c60*/  @!P1 FFMA R23, R11, R23, R6 ;
/*0c70*/  @!P1 FFMA R23, R11, R23, R6 ;
/*0c80*/  @!P1 FFMA R23, R11, R23, R6 ;
/*0c90*/  @!P1 FFMA R4, R11, R23, R6 ;
/*0ca0*/  @!P2 FFMA R23, R13, R4, R6 ;
/*0cb0*/  @!P2 FFMA R23, R13, R23, R6 ;
/*0cc0*/  @!P2 FFMA R23, R13, R23, R6 ;
/*0cd0*/  @!P2 FFMA R23, R13, R23, R6 ;
/*0ce0*/  @!P2 FFMA R23, R13, R23, R6 ;
/*0cf0*/  @!P2 FFMA R23, R13, R23, R6 ;
/*0d00*/  @!P2 FFMA R23, R13, R23, R6 ;
/*0d10*/  @!P2 FFMA R4, R13, R23, R6 ;
/*0d20*/  @!P3 FFMA R23, R15, R4, R6 ;
/*0d30*/  @!P3 FFMA R23, R15, R23, R6 ;
/*0d40*/  @!P3 FFMA R23, R15, R23, R6 ;
/*0d50*/  @!P3 FFMA R23, R15, R23, R6 ;
/*0d60*/  @!P3 FFMA R23, R15, R23, R6 ;
/*0d70*/  @!P3 FFMA R23, R15, R23, R6 ;
/*0d80*/  @!P3 FFMA R23, R15, R23, R6 ;
/*0d90*/  @!P3 FFMA R4, R15, R23, R6 ;
/*0da0*/  @!P4 FFMA R23, R17, R4, R6 ;
/*0db0*/  @!P4 FFMA R23, R17, R23, R6 ;
/*0dc0*/  @!P4 FFMA R23, R17, R23, R6 ;
/*0dd0*/  @!P4 FFMA R23, R17, R23, R6 ;
/*0de0*/  @!P4 FFMA R23, R17, R23, R6 ;
/*0df0*/  @!P4 FFMA R23, R17, R23, R6 ;
/*0e00*/  @!P4 FFMA R23, R17, R23, R6 ;
/*0e10*/  @!P4 FFMA R4, R17, R23, R6 ;
/*0e20*/  @!P5 FFMA R23, R19, R4, R6 ;
/*0e30*/  @!P5 FFMA R23, R19, R23, R6 ;
/*0e40*/  @!P5 FFMA R23, R19, R23, R6 ;
/*0e50*/  @!P5 FFMA R23, R19, R23, R6 ;
/*0e60*/  @!P5 FFMA R23, R19, R23, R6 ;
/*0e70*/  @!P5 FFMA R23, R19, R23, R6 ;
/*0e80*/  @!P5 FFMA R23, R19, R23, R6 ;
/*0e90*/  @!P5 FFMA R4, R19, R23, R6 ;
/*0ea0*/  @!P6 FFMA R23, R21, R4, R6 ;
/*0eb0*/  @!P6 FFMA R23, R21, R23, R6 ;
/*0ec0*/  @!P6 FFMA R23, R21, R23, R6 ;
/*0ed0*/  @!P6 FFMA R23, R21, R23, R6 ;
/*0ee0*/  @!P6 FFMA R23, R21, R23, R6 ;
/*0ef0*/  @!P6 FFMA R23, R21, R23, R6 ;
/*0f00*/  @!P6 FFMA R23, R21, R23, R6 ;
/*0f10*/  @!P6 FFMA R4, R21, R23, R6 ;
/*0f20*/  @!P0 FFMA R23, R5, R4, R6 ;
/*0f30*/  @!P0 FFMA R23, R5, R23, R6 ;
/*0f40*/  @!P0 FFMA R23, R5, R23, R6 ;
/*0f50*/  @!P0 FFMA R23, R5, R23, R6 ;
/*0f60*/  @!P0 FFMA R23, R5, R23, R6 ;
/*0f70*/  @!P0 FFMA R23, R5, R23, R6 ;
/*0f80*/  @!P0 FFMA R23, R5, R23, R6 ;
/*0f90*/  @!P0 FFMA R4, R5, R23, R6 ;
/*0fa0*/  ISETP.NE.AND P0, PT, R10, RZ, PT ;
/*0fb0*/  @!P0 FFMA R23, R9, R4, R6 ;
/*0fc0*/  @!P0 FFMA R23, R9, R23, R6 ;
/*0fd0*/  @!P0 FFMA R23, R9, R23, R6 ;
/*0fe0*/  @!P0 FFMA R23, R9, R23, R6 ;
/*0ff0*/  @!P0 FFMA R23, R9, R23, R6 ;
/*1000*/  @!P0 FFMA R23, R9, R23, R6 ;
/*1010*/  @!P0 FFMA R23, R9, R23, R6 ;
/*1020*/  @!P0 FFMA R4, R9, R23, R6 ;
/*1030*/  ISETP.NE.AND P0, PT, R8, 0x100, PT ;
/*1040*/  @!P1 FFMA R23, R11, R4, R6 ;
/*1050*/  @!P1 FFMA R23, R11, R23, R6 ;
/*1060*/  @!P1 FFMA R23, R11, R23, R6 ;
/*1070*/  @!P1 FFMA R23, R11, R23, R6 ;
/*1080*/  @!P1 FFMA R23, R11, R23, R6 ;
/*1090*/  @!P1 FFMA R23, R11, R23, R6 ;
/*10a0*/  @!P1 FFMA R23, R11, R23, R6 ;
/*10b0*/  @!P1 FFMA R4, R11, R23, R6 ;
/*10c0*/  @!P2 FFMA R23, R13, R4, R6 ;
/*10d0*/  @!P2 FFMA R23, R13, R23, R6 ;
/*10e0*/  @!P2 FFMA R23, R13, R23, R6 ;
/*10f0*/  @!P2 FFMA R23, R13, R23, R6 ;
/*1100*/  @!P2 FFMA R23, R13, R23, R6 ;
/*1110*/  @!P2 FFMA R23, R13, R23, R6 ;
/*1120*/  @!P2 FFMA R23, R13, R23, R6 ;
/*1130*/  @!P2 FFMA R4, R13, R23, R6 ;
/*1140*/  @!P3 FFMA R23, R15, R4, R6 ;
/*1150*/  @!P3 FFMA R23, R15, R23, R6 ;
/*1160*/  @!P3 FFMA R23, R15, R23, R6 ;
/*1170*/  @!P3 FFMA R23, R15, R23, R6 ;
/*1180*/  @!P3 FFMA R23, R15, R23, R6 ;
/*1190*/  @!P3 FFMA R23, R15, R23, R6 ;
/*11a0*/  @!P3 FFMA R23, R15, R23, R6 ;
/*11b0*/  @!P3 FFMA R4, R15, R23, R6 ;
/*11c0*/  @!P4 FFMA R23, R17, R4, R6 ;
/*11d0*/  @!P4 FFMA R23, R17, R23, R6 ;
/*11e0*/  @!P4 FFMA R23, R17, R23, R6 ;
/*11f0*/  @!P4 FFMA R23, R17, R23, R6 ;
/*1200*/  @!P4 FFMA R23, R17, R23, R6 ;
/*1210*/  @!P4 FFMA R23, R17, R23, R6 ;
/*1220*/  @!P4 FFMA R23, R17, R23, R6 ;
/*1230*/  @!P4 FFMA R4, R17, R23, R6 ;
/*1240*/  @!P5 FFMA R23, R19, R4, R6 ;
/*1250*/  @!P5 FFMA R23, R19, R23, R6 ;
/*1260*/  @!P5 FFMA R23, R19, R23, R6 ;
/*1270*/  @!P5 FFMA R23, R19, R23, R6 ;
/*1280*/  @!P5 FFMA R23, R19, R23, R6 ;
/*1290*/  @!P5 FFMA R23, R19, R23, R6 ;
/*12a0*/  @!P5 FFMA R23, R19, R23, R6 ;
/*12b0*/  @!P5 FFMA R4, R19, R23, R6 ;
/*12c0*/  @!P6 FFMA R23, R21, R4, R6 ;
/*12d0*/  @!P6 FFMA R23, R21, R23, R6 ;
/*12e0*/  @!P6 FFMA R23, R21, R23, R6 ;
/*12f0*/  @!P6 FFMA R23, R21, R23, R6 ;
/*1300*/  @!P6 FFMA R23, R21, R23, R6 ;
/*1310*/  @!P6 FFMA R23, R21, R23, R6 ;
/*1320*/  @!P6 FFMA R23, R21, R23, R6 ;
/*1330*/  @!P6 FFMA R4, R21, R23, R6 ;
/*1340*/  @!P0 CALL.REL.NOINC 0x1360 ;
/*1350*/  BRA 0x210 ;
/*1360*/  S2R R10, SR_TID.X ;
```

### instruction supply -- one block, 8.3 KB, one L0 under spec-04's sizes

```
kernel              instruction_supply_1_block
mechanism           a warp issues no faster than the front end delivers, so a body of independent arithmetic whose static footprint outgrows a cache level costs the fill of that level unless the stream buffer ahead of it covers the walk
owning spec         spec-04 section 3
measured            cycles per instruction of the walked footprint = 1.211, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per instruction of the walked footprint = 1 [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            658409.0000 cycles over 543744 operations and 1024 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              6 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  MOV R11, RZ ;
/*0160*/  IADD3 R11, R11, 0x1, RZ ;
/*0170*/  MOV R6, 0x1a0 ;
/*0180*/  ISETP.NE.AND P1, PT, R11, 0x400, PT ;
/*0190*/  CALL.REL.NOINC 0x400 ;
/*01a0*/  @P1 BRA 0x160 ;
```

### instruction supply -- four blocks, 33.1 KB, past the L0 and inside the L1

```
kernel              instruction_supply_4_blocks
mechanism           a warp issues no faster than the front end delivers, so a body of independent arithmetic whose static footprint outgrows a cache level costs the fill of that level unless the stream buffer ahead of it covers the walk
owning spec         spec-04 section 3
measured            cycles per instruction of the walked footprint = 1.151, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per instruction of the walked footprint = 1, bound the front end keeps ahead of the issue rate at this footprint, which is what the point tests [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            625639.0000 cycles over 543744 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              12 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  MOV R11, RZ ;
/*0160*/  IADD3 R11, R11, 0x1, RZ ;
/*0170*/  MOV R6, 0x1a0 ;
/*0180*/  ISETP.NE.AND P1, PT, R11, 0x100, PT ;
/*0190*/  CALL.REL.NOINC 0x460 ;
/*01a0*/  MOV R6, 0x1c0 ;
/*01b0*/  CALL.REL.NOINC 0x2590 ;
/*01c0*/  MOV R6, 0x1e0 ;
/*01d0*/  CALL.REL.NOINC 0x46c0 ;
/*01e0*/  MOV R6, 0x200 ;
/*01f0*/  CALL.REL.NOINC 0x67f0 ;
/*0200*/  @P1 BRA 0x160 ;
```

### instruction supply -- five blocks, 41.4 KB, between the prior inside-L1 point and the first point past the configured L1

```
kernel              instruction_supply_5_blocks
mechanism           a warp issues no faster than the front end delivers, so a body of independent arithmetic whose static footprint outgrows a cache level costs the fill of that level unless the stream buffer ahead of it covers the walk
owning spec         spec-04 section 3
measured            cycles per instruction of the walked footprint = 1.144, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per instruction of the walked footprint = 1, bound the front end keeps ahead of the issue rate at this footprint, which is what the point tests [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            619729.0000 cycles over 541620 operations and 204 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              14 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  MOV R11, RZ ;
/*0160*/  IADD3 R11, R11, 0x1, RZ ;
/*0170*/  MOV R6, 0x1a0 ;
/*0180*/  ISETP.NE.AND P1, PT, R11, 0xcc, PT ;
/*0190*/  CALL.REL.NOINC 0x480 ;
/*01a0*/  MOV R6, 0x1c0 ;
/*01b0*/  CALL.REL.NOINC 0x25b0 ;
/*01c0*/  MOV R6, 0x1e0 ;
/*01d0*/  CALL.REL.NOINC 0x46e0 ;
/*01e0*/  MOV R6, 0x200 ;
/*01f0*/  CALL.REL.NOINC 0x6810 ;
/*0200*/  MOV R6, 0x220 ;
/*0210*/  CALL.REL.NOINC 0x8940 ;
/*0220*/  @P1 BRA 0x160 ;
```

### instruction supply -- six blocks, 49.7 KB, between the prior inside-L1 point and the first point past the configured L1

```
kernel              instruction_supply_6_blocks
mechanism           a warp issues no faster than the front end delivers, so a body of independent arithmetic whose static footprint outgrows a cache level costs the fill of that level unless the stream buffer ahead of it covers the walk
owning spec         spec-04 section 3
measured            cycles per instruction of the walked footprint = 1.142, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per instruction of the walked footprint = 1, bound the front end keeps ahead of the issue rate at this footprint, which is what the point tests [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            618436.0000 cycles over 541620 operations and 170 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              16 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  MOV R10, RZ ;
/*0160*/  IADD3 R10, R10, 0x1, RZ ;
/*0170*/  MOV R8, 0x1a0 ;
/*0180*/  ISETP.NE.AND P1, PT, R10, 0xaa, PT ;
/*0190*/  CALL.REL.NOINC 0x4a0 ;
/*01a0*/  MOV R8, 0x1c0 ;
/*01b0*/  CALL.REL.NOINC 0x25c0 ;
/*01c0*/  MOV R8, 0x1e0 ;
/*01d0*/  CALL.REL.NOINC 0x46e0 ;
/*01e0*/  MOV R8, 0x200 ;
/*01f0*/  CALL.REL.NOINC 0x6800 ;
/*0200*/  MOV R8, 0x220 ;
/*0210*/  CALL.REL.NOINC 0x8920 ;
/*0220*/  MOV R8, 0x240 ;
/*0230*/  CALL.REL.NOINC 0xaa40 ;
/*0240*/  @P1 BRA 0x160 ;
```

### instruction supply -- seven blocks, 58.0 KB, between the prior inside-L1 point and the first point past the configured L1

```
kernel              instruction_supply_7_blocks
mechanism           a warp issues no faster than the front end delivers, so a body of independent arithmetic whose static footprint outgrows a cache level costs the fill of that level unless the stream buffer ahead of it covers the walk
owning spec         spec-04 section 3
measured            cycles per instruction of the walked footprint = 1.148, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per instruction of the walked footprint = 1, bound the front end keeps ahead of the issue rate at this footprint, which is what the point tests [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            623103.0000 cycles over 542682 operations and 146 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              18 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  MOV R7, RZ ;
/*0160*/  IADD3 R7, R7, 0x1, RZ ;
/*0170*/  MOV R8, 0x1a0 ;
/*0180*/  ISETP.NE.AND P1, PT, R7, 0x92, PT ;
/*0190*/  CALL.REL.NOINC 0x4c0 ;
/*01a0*/  MOV R8, 0x1c0 ;
/*01b0*/  CALL.REL.NOINC 0x25e0 ;
/*01c0*/  MOV R8, 0x1e0 ;
/*01d0*/  CALL.REL.NOINC 0x4700 ;
/*01e0*/  MOV R8, 0x200 ;
/*01f0*/  CALL.REL.NOINC 0x6820 ;
/*0200*/  MOV R8, 0x220 ;
/*0210*/  CALL.REL.NOINC 0x8940 ;
/*0220*/  MOV R8, 0x240 ;
/*0230*/  CALL.REL.NOINC 0xaa60 ;
/*0240*/  MOV R8, 0x260 ;
/*0250*/  CALL.REL.NOINC 0xcb80 ;
/*0260*/  @P1 BRA 0x160 ;
```

### instruction supply -- eight blocks, 66.3 KB, the first footprint past the L1 config gives the part

```
kernel              instruction_supply_8_blocks
mechanism           a warp issues no faster than the front end delivers, so a body of independent arithmetic whose static footprint outgrows a cache level costs the fill of that level unless the stream buffer ahead of it covers the walk
owning spec         spec-04 section 3
measured            cycles per instruction of the walked footprint = 1.481, bound spread 0.0013 over 15 repetitions [ada-measured]
expected            cycles per instruction of the walked footprint = 1, bound the front end keeps ahead of the issue rate at this footprint, which is what the point tests [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0013
interval            805505.0000 cycles over 543744 operations and 128 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              20 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  MOV R7, RZ ;
/*0160*/  IADD3 R7, R7, 0x1, RZ ;
/*0170*/  MOV R8, 0x1a0 ;
/*0180*/  ISETP.NE.AND P1, PT, R7, 0x80, PT ;
/*0190*/  CALL.REL.NOINC 0x4e0 ;
/*01a0*/  MOV R8, 0x1c0 ;
/*01b0*/  CALL.REL.NOINC 0x2600 ;
/*01c0*/  MOV R8, 0x1e0 ;
/*01d0*/  CALL.REL.NOINC 0x4720 ;
/*01e0*/  MOV R8, 0x200 ;
/*01f0*/  CALL.REL.NOINC 0x6840 ;
/*0200*/  MOV R8, 0x220 ;
/*0210*/  CALL.REL.NOINC 0x8960 ;
/*0220*/  MOV R8, 0x240 ;
/*0230*/  CALL.REL.NOINC 0xaa80 ;
/*0240*/  MOV R8, 0x260 ;
/*0250*/  CALL.REL.NOINC 0xcba0 ;
/*0260*/  MOV R8, 0x280 ;
/*0270*/  CALL.REL.NOINC 0xecc0 ;
/*0280*/  @P1 BRA 0x160 ;
```

### instruction supply -- twelve blocks, 99.4 KB, half again past it

```
kernel              instruction_supply_12_blocks
mechanism           a warp issues no faster than the front end delivers, so a body of independent arithmetic whose static footprint outgrows a cache level costs the fill of that level unless the stream buffer ahead of it covers the walk
owning spec         spec-04 section 3
measured            cycles per instruction of the walked footprint = 2.426, bound spread 0.0028 over 15 repetitions [ada-measured]
expected            cycles per instruction of the walked footprint = 1, bound the front end keeps ahead of the issue rate at this footprint, which is what the point tests [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0028
interval            1314077.5000 cycles over 541620 operations and 85 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              28 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  MOV R7, RZ ;
/*0160*/  IADD3 R7, R7, 0x1, RZ ;
/*0170*/  MOV R8, 0x1a0 ;
/*0180*/  ISETP.NE.AND P1, PT, R7, 0x55, PT ;
/*0190*/  CALL.REL.NOINC 0x560 ;
/*01a0*/  MOV R8, 0x1c0 ;
/*01b0*/  CALL.REL.NOINC 0x2680 ;
/*01c0*/  MOV R8, 0x1e0 ;
/*01d0*/  CALL.REL.NOINC 0x47a0 ;
/*01e0*/  MOV R8, 0x200 ;
/*01f0*/  CALL.REL.NOINC 0x68c0 ;
/*0200*/  MOV R8, 0x220 ;
/*0210*/  CALL.REL.NOINC 0x89e0 ;
/*0220*/  MOV R8, 0x240 ;
/*0230*/  CALL.REL.NOINC 0xab00 ;
/*0240*/  MOV R8, 0x260 ;
/*0250*/  CALL.REL.NOINC 0xcc20 ;
/*0260*/  MOV R8, 0x280 ;
/*0270*/  CALL.REL.NOINC 0xed40 ;
/*0280*/  MOV R8, 0x2a0 ;
/*0290*/  CALL.REL.NOINC 0x10e60 ;
/*02a0*/  MOV R8, 0x2c0 ;
/*02b0*/  CALL.REL.NOINC 0x12f80 ;
/*02c0*/  MOV R8, 0x2e0 ;
/*02d0*/  CALL.REL.NOINC 0x150a0 ;
/*02e0*/  MOV R8, 0x300 ;
/*02f0*/  CALL.REL.NOINC 0x171c0 ;
/*0300*/  @P1 BRA 0x160 ;
```

### instruction supply -- sixteen blocks, 132.5 KB, twice the L1

```
kernel              instruction_supply_16_blocks
mechanism           a warp issues no faster than the front end delivers, so a body of independent arithmetic whose static footprint outgrows a cache level costs the fill of that level unless the stream buffer ahead of it covers the walk
owning spec         spec-04 section 3
measured            cycles per instruction of the walked footprint = 3.664, bound spread 0.0037 over 15 repetitions [ada-measured]
expected            cycles per instruction of the walked footprint = 1, bound the front end keeps ahead of the issue rate at this footprint, which is what the point tests [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0037
interval            1992235.0000 cycles over 543744 operations and 64 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              37 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  MOV R8, RZ ;
/*0160*/  IADD3 R8, R8, 0x1, RZ ;
/*0170*/  MOV R6, 0x1a0 ;
/*0180*/  ISETP.NE.AND P1, PT, R8, 0x40, PT ;
/*0190*/  CALL.REL.NOINC 0x5f0 ;
/*01a0*/  MOV R6, 0x1c0 ;
/*01b0*/  CALL.REL.NOINC 0x2720 ;
/*01c0*/  MOV R6, 0x1e0 ;
/*01d0*/  CALL.REL.NOINC 0x4850 ;
/*01e0*/  MOV R6, 0x200 ;
/*01f0*/  CALL.REL.NOINC 0x6980 ;
/*0200*/  MOV R6, 0x220 ;
/*0210*/  CALL.REL.NOINC 0x8ab0 ;
/*0220*/  MOV R6, 0x240 ;
/*0230*/  CALL.REL.NOINC 0xabe0 ;
/*0240*/  MOV R6, 0x260 ;
/*0250*/  CALL.REL.NOINC 0xcd10 ;
/*0260*/  MOV R6, 0x280 ;
/*0270*/  CALL.REL.NOINC 0xee40 ;
/*0280*/  MOV R6, 0x2a0 ;
/*0290*/  CALL.REL.NOINC 0x10f70 ;
/*02a0*/  MOV R6, 0x2c0 ;
/*02b0*/  CALL.REL.NOINC 0x130a0 ;
/*02c0*/  MOV R6, 0x2e0 ;
/*02d0*/  CALL.REL.NOINC 0x151d0 ;
/*02e0*/  MOV R6, 0x300 ;
/*02f0*/  CALL.REL.NOINC 0x17300 ;
/*0300*/  MOV R6, 0x320 ;
/*0310*/  CALL.REL.NOINC 0x19430 ;
/*0320*/  MOV R6, 0x340 ;
/*0330*/  CALL.REL.NOINC 0x1b560 ;
/*0340*/  MOV R6, 0x360 ;
/*0350*/  CALL.REL.NOINC 0x1d690 ;
/*0360*/  MOV R6, 0x380 ;
/*0370*/  CALL.REL.NOINC 0x1f7c0 ;
/*0380*/  MOV R7, R14 ;
/*0390*/  @P1 BRA 0x160 ;
```

### instruction supply -- thirty-two blocks, 265.0 KB, four times the L1

```
kernel              instruction_supply_32_blocks
mechanism           a warp issues no faster than the front end delivers, so a body of independent arithmetic whose static footprint outgrows a cache level costs the fill of that level unless the stream buffer ahead of it covers the walk
owning spec         spec-04 section 3
measured            cycles per instruction of the walked footprint = 5.612, bound spread 0.0028 over 15 repetitions [ada-measured]
expected            cycles per instruction of the walked footprint = 1, bound the front end keeps ahead of the issue rate at this footprint, which is what the point tests [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0028
interval            3051712.5000 cycles over 543744 operations and 32 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              69 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  MOV R8, RZ ;
/*0160*/  IADD3 R8, R8, 0x1, RZ ;
/*0170*/  MOV R6, 0x1a0 ;
/*0180*/  ISETP.NE.AND P1, PT, R8, 0x20, PT ;
/*0190*/  CALL.REL.NOINC 0x7f0 ;
/*01a0*/  MOV R6, 0x1c0 ;
/*01b0*/  CALL.REL.NOINC 0x2920 ;
/*01c0*/  MOV R6, 0x1e0 ;
/*01d0*/  CALL.REL.NOINC 0x4a50 ;
/*01e0*/  MOV R6, 0x200 ;
/*01f0*/  CALL.REL.NOINC 0x6b80 ;
/*0200*/  MOV R6, 0x220 ;
/*0210*/  CALL.REL.NOINC 0x8cb0 ;
/*0220*/  MOV R6, 0x240 ;
/*0230*/  CALL.REL.NOINC 0xade0 ;
/*0240*/  MOV R6, 0x260 ;
/*0250*/  CALL.REL.NOINC 0xcf10 ;
/*0260*/  MOV R6, 0x280 ;
/*0270*/  CALL.REL.NOINC 0xf040 ;
/*0280*/  MOV R6, 0x2a0 ;
/*0290*/  CALL.REL.NOINC 0x11170 ;
/*02a0*/  MOV R6, 0x2c0 ;
/*02b0*/  CALL.REL.NOINC 0x132a0 ;
/*02c0*/  MOV R6, 0x2e0 ;
/*02d0*/  CALL.REL.NOINC 0x153d0 ;
/*02e0*/  MOV R6, 0x300 ;
/*02f0*/  CALL.REL.NOINC 0x17500 ;
/*0300*/  MOV R6, 0x320 ;
/*0310*/  CALL.REL.NOINC 0x19630 ;
/*0320*/  MOV R6, 0x340 ;
/*0330*/  CALL.REL.NOINC 0x1b760 ;
/*0340*/  MOV R6, 0x360 ;
/*0350*/  CALL.REL.NOINC 0x1d890 ;
/*0360*/  MOV R6, 0x380 ;
/*0370*/  CALL.REL.NOINC 0x1f9c0 ;
/*0380*/  MOV R6, 0x3a0 ;
/*0390*/  CALL.REL.NOINC 0x21af0 ;
/*03a0*/  MOV R6, 0x3c0 ;
/*03b0*/  CALL.REL.NOINC 0x23c20 ;
/*03c0*/  MOV R6, 0x3e0 ;
/*03d0*/  CALL.REL.NOINC 0x25d50 ;
/*03e0*/  MOV R6, 0x400 ;
/*03f0*/  CALL.REL.NOINC 0x27e80 ;
/*0400*/  MOV R6, 0x420 ;
/*0410*/  CALL.REL.NOINC 0x29fb0 ;
/*0420*/  MOV R6, 0x440 ;
/*0430*/  CALL.REL.NOINC 0x2c0e0 ;
/*0440*/  MOV R6, 0x460 ;
/*0450*/  CALL.REL.NOINC 0x2e210 ;
/*0460*/  MOV R6, 0x480 ;
/*0470*/  CALL.REL.NOINC 0x30340 ;
/*0480*/  MOV R6, 0x4a0 ;
/*0490*/  CALL.REL.NOINC 0x32470 ;
/*04a0*/  MOV R6, 0x4c0 ;
/*04b0*/  CALL.REL.NOINC 0x345a0 ;
/*04c0*/  MOV R6, 0x4e0 ;
/*04d0*/  CALL.REL.NOINC 0x366d0 ;
/*04e0*/  MOV R6, 0x500 ;
/*04f0*/  CALL.REL.NOINC 0x38800 ;
/*0500*/  MOV R6, 0x520 ;
/*0510*/  CALL.REL.NOINC 0x3a930 ;
/*0520*/  MOV R6, 0x540 ;
/*0530*/  CALL.REL.NOINC 0x3ca60 ;
/*0540*/  MOV R6, 0x560 ;
/*0550*/  CALL.REL.NOINC 0x3eb90 ;
/*0560*/  MOV R6, 0x580 ;
/*0570*/  CALL.REL.NOINC 0x40cc0 ;
/*0580*/  MOV R7, R14 ;
/*0590*/  @P1 BRA 0x160 ;
```

### matrix instruction interval source -- HMMA.16816.F16, the rate axis alone

```
kernel              interval_source_16816_f16
mechanism           a matrix instruction's initiation interval follows from its shape and from one throughput rate per datatype and accumulate class, floored, rather than from the opcode, so moving either term alone moves the interval by the amount that term contributes
owning spec         spec-06 section 5
measured            cycles per MMA issued by one warp = 16.003, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per MMA issued by one warp = 16, bound 0.005 spread over 15 repetitions [ada-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            131099.0000 cycles over 8192 operations and 64 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              148 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*01a0*/  MOV R25, RZ ;
/*01b0*/  IMAD.MOV.U32 R4, RZ, RZ, R5.reuse ;
/*01c0*/  MOV R6, R5.reuse ;
/*01d0*/  IMAD.MOV.U32 R7, RZ, RZ, R5.reuse ;
/*01e0*/  MOV R11, R5.reuse ;
/*01f0*/  IMAD.MOV.U32 R9, RZ, RZ, R5.reuse ;
/*0200*/  MOV R13, R5.reuse ;
/*0210*/  IMAD.MOV.U32 R8, RZ, RZ, R5.reuse ;
/*0220*/  MOV R15, R5.reuse ;
/*0230*/  IMAD.MOV.U32 R10, RZ, RZ, R5.reuse ;
/*0240*/  MOV R21, R5.reuse ;
/*0250*/  IMAD.MOV.U32 R12, RZ, RZ, R5.reuse ;
/*0260*/  MOV R23, R5 ;
/*0270*/  IMAD.MOV.U32 R14, RZ, RZ, R5 ;
/*0280*/  IMAD.MOV.U32 R20, RZ, RZ, R5.reuse ;
/*0290*/  IMAD.MOV.U32 R22, RZ, RZ, R5 ;
/*02a0*/  HMMA.16816.F16 R22, R16, R2, R22 ;
/*02b0*/  IADD3 R25, R25, 0x10, RZ ;
/*02c0*/  ISETP.NE.AND P1, PT, R25, 0x400, PT ;
/*02d0*/  HMMA.16816.F16 R20, R16.reuse, R2.reuse, R20 ;
/*02e0*/  HMMA.16816.F16 R14, R16.reuse, R2.reuse, R14 ;
/*02f0*/  HMMA.16816.F16 R12, R16.reuse, R2.reuse, R12 ;
/*0300*/  HMMA.16816.F16 R10, R16.reuse, R2.reuse, R10 ;
/*0310*/  HMMA.16816.F16 R8, R16.reuse, R2.reuse, R8 ;
/*0320*/  HMMA.16816.F16 R6, R16.reuse, R2.reuse, R6 ;
/*0330*/  HMMA.16816.F16 R4, R16.reuse, R2.reuse, R4 ;
/*0340*/  HMMA.16816.F16 R22, R16.reuse, R2.reuse, R22 ;
/*0350*/  HMMA.16816.F16 R20, R16.reuse, R2.reuse, R20 ;
/*0360*/  HMMA.16816.F16 R14, R16.reuse, R2.reuse, R14 ;
/*0370*/  HMMA.16816.F16 R12, R16.reuse, R2.reuse, R12 ;
/*0380*/  HMMA.16816.F16 R10, R16.reuse, R2.reuse, R10 ;
/*0390*/  HMMA.16816.F16 R8, R16.reuse, R2.reuse, R8 ;
/*03a0*/  HMMA.16816.F16 R6, R16.reuse, R2.reuse, R6 ;
/*03b0*/  HMMA.16816.F16 R4, R16.reuse, R2.reuse, R4 ;
/*03c0*/  HMMA.16816.F16 R22, R16.reuse, R2.reuse, R22 ;
/*03d0*/  HMMA.16816.F16 R20, R16.reuse, R2.reuse, R20 ;
/*03e0*/  HMMA.16816.F16 R14, R16.reuse, R2.reuse, R14 ;
/*03f0*/  HMMA.16816.F16 R12, R16.reuse, R2.reuse, R12 ;
/*0400*/  HMMA.16816.F16 R10, R16.reuse, R2.reuse, R10 ;
/*0410*/  HMMA.16816.F16 R8, R16.reuse, R2.reuse, R8 ;
/*0420*/  HMMA.16816.F16 R6, R16.reuse, R2.reuse, R6 ;
/*0430*/  HMMA.16816.F16 R4, R16.reuse, R2.reuse, R4 ;
/*0440*/  HMMA.16816.F16 R22, R16.reuse, R2.reuse, R22 ;
/*0450*/  HMMA.16816.F16 R20, R16.reuse, R2.reuse, R20 ;
/*0460*/  HMMA.16816.F16 R14, R16.reuse, R2.reuse, R14 ;
/*0470*/  HMMA.16816.F16 R12, R16.reuse, R2.reuse, R12 ;
/*0480*/  HMMA.16816.F16 R10, R16.reuse, R2.reuse, R10 ;
/*0490*/  HMMA.16816.F16 R8, R16.reuse, R2.reuse, R8 ;
/*04a0*/  HMMA.16816.F16 R6, R16.reuse, R2.reuse, R6 ;
/*04b0*/  HMMA.16816.F16 R4, R16.reuse, R2.reuse, R4 ;
/*04c0*/  HMMA.16816.F16 R22, R16.reuse, R2.reuse, R22 ;
/*04d0*/  HMMA.16816.F16 R20, R16.reuse, R2.reuse, R20 ;
/*04e0*/  HMMA.16816.F16 R14, R16.reuse, R2.reuse, R14 ;
/*04f0*/  HMMA.16816.F16 R12, R16.reuse, R2.reuse, R12 ;
/*0500*/  HMMA.16816.F16 R10, R16.reuse, R2.reuse, R10 ;
/*0510*/  HMMA.16816.F16 R8, R16.reuse, R2.reuse, R8 ;
/*0520*/  HMMA.16816.F16 R6, R16.reuse, R2.reuse, R6 ;
/*0530*/  HMMA.16816.F16 R4, R16.reuse, R2.reuse, R4 ;
/*0540*/  HMMA.16816.F16 R22, R16.reuse, R2.reuse, R22 ;
/*0550*/  HMMA.16816.F16 R20, R16.reuse, R2.reuse, R20 ;
/*0560*/  HMMA.16816.F16 R14, R16.reuse, R2.reuse, R14 ;
/*0570*/  HMMA.16816.F16 R12, R16.reuse, R2.reuse, R12 ;
/*0580*/  HMMA.16816.F16 R10, R16.reuse, R2.reuse, R10 ;
/*0590*/  HMMA.16816.F16 R8, R16.reuse, R2.reuse, R8 ;
/*05a0*/  HMMA.16816.F16 R6, R16.reuse, R2.reuse, R6 ;
/*05b0*/  HMMA.16816.F16 R4, R16.reuse, R2.reuse, R4 ;
/*05c0*/  HMMA.16816.F16 R22, R16.reuse, R2.reuse, R22 ;
/*05d0*/  HMMA.16816.F16 R20, R16.reuse, R2.reuse, R20 ;
/*05e0*/  HMMA.16816.F16 R14, R16.reuse, R2.reuse, R14 ;
/*05f0*/  HMMA.16816.F16 R12, R16.reuse, R2.reuse, R12 ;
/*0600*/  HMMA.16816.F16 R10, R16.reuse, R2.reuse, R10 ;
/*0610*/  HMMA.16816.F16 R8, R16.reuse, R2.reuse, R8 ;
/*0620*/  HMMA.16816.F16 R6, R16.reuse, R2.reuse, R6 ;
/*0630*/  HMMA.16816.F16 R4, R16.reuse, R2.reuse, R4 ;
/*0640*/  HMMA.16816.F16 R22, R16.reuse, R2.reuse, R22 ;
/*0650*/  HMMA.16816.F16 R20, R16.reuse, R2.reuse, R20 ;
/*0660*/  HMMA.16816.F16 R14, R16.reuse, R2.reuse, R14 ;
/*0670*/  HMMA.16816.F16 R12, R16.reuse, R2.reuse, R12 ;
/*0680*/  HMMA.16816.F16 R10, R16.reuse, R2.reuse, R10 ;
/*0690*/  HMMA.16816.F16 R8, R16.reuse, R2.reuse, R8 ;
/*06a0*/  HMMA.16816.F16 R6, R16.reuse, R2.reuse, R6 ;
/*06b0*/  HMMA.16816.F16 R4, R16.reuse, R2.reuse, R4 ;
/*06c0*/  HMMA.16816.F16 R22, R16.reuse, R2.reuse, R22 ;
/*06d0*/  HMMA.16816.F16 R20, R16.reuse, R2.reuse, R20 ;
/*06e0*/  HMMA.16816.F16 R14, R16.reuse, R2.reuse, R14 ;
/*06f0*/  HMMA.16816.F16 R12, R16.reuse, R2.reuse, R12 ;
/*0700*/  HMMA.16816.F16 R10, R16.reuse, R2.reuse, R10 ;
/*0710*/  HMMA.16816.F16 R8, R16.reuse, R2.reuse, R8 ;
/*0720*/  HMMA.16816.F16 R6, R16.reuse, R2.reuse, R6 ;
/*0730*/  HMMA.16816.F16 R4, R16.reuse, R2.reuse, R4 ;
/*0740*/  HMMA.16816.F16 R22, R16.reuse, R2.reuse, R22 ;
/*0750*/  HMMA.16816.F16 R20, R16.reuse, R2.reuse, R20 ;
/*0760*/  HMMA.16816.F16 R14, R16.reuse, R2.reuse, R14 ;
/*0770*/  HMMA.16816.F16 R12, R16.reuse, R2.reuse, R12 ;
/*0780*/  HMMA.16816.F16 R10, R16.reuse, R2.reuse, R10 ;
/*0790*/  HMMA.16816.F16 R8, R16.reuse, R2.reuse, R8 ;
/*07a0*/  HMMA.16816.F16 R6, R16.reuse, R2.reuse, R6 ;
/*07b0*/  HMMA.16816.F16 R4, R16.reuse, R2.reuse, R4 ;
/*07c0*/  HMMA.16816.F16 R22, R16.reuse, R2.reuse, R22 ;
/*07d0*/  HMMA.16816.F16 R20, R16.reuse, R2.reuse, R20 ;
/*07e0*/  HMMA.16816.F16 R14, R16.reuse, R2.reuse, R14 ;
/*07f0*/  HMMA.16816.F16 R12, R16.reuse, R2.reuse, R12 ;
/*0800*/  HMMA.16816.F16 R10, R16.reuse, R2.reuse, R10 ;
/*0810*/  HMMA.16816.F16 R8, R16.reuse, R2.reuse, R8 ;
/*0820*/  HMMA.16816.F16 R6, R16.reuse, R2.reuse, R6 ;
/*0830*/  HMMA.16816.F16 R4, R16.reuse, R2.reuse, R4 ;
/*0840*/  HMMA.16816.F16 R22, R16.reuse, R2.reuse, R22 ;
/*0850*/  HMMA.16816.F16 R20, R16.reuse, R2.reuse, R20 ;
/*0860*/  HMMA.16816.F16 R14, R16.reuse, R2.reuse, R14 ;
/*0870*/  HMMA.16816.F16 R12, R16.reuse, R2.reuse, R12 ;
/*0880*/  HMMA.16816.F16 R10, R16.reuse, R2.reuse, R10 ;
/*0890*/  HMMA.16816.F16 R8, R16.reuse, R2.reuse, R8 ;
/*08a0*/  HMMA.16816.F16 R6, R16.reuse, R2.reuse, R6 ;
/*08b0*/  HMMA.16816.F16 R4, R16.reuse, R2.reuse, R4 ;
/*08c0*/  HMMA.16816.F16 R22, R16.reuse, R2.reuse, R22 ;
/*08d0*/  HMMA.16816.F16 R20, R16.reuse, R2.reuse, R20 ;
/*08e0*/  HMMA.16816.F16 R14, R16.reuse, R2.reuse, R14 ;
/*08f0*/  HMMA.16816.F16 R12, R16.reuse, R2.reuse, R12 ;
/*0900*/  HMMA.16816.F16 R10, R16.reuse, R2.reuse, R10 ;
/*0910*/  HMMA.16816.F16 R8, R16.reuse, R2.reuse, R8 ;
/*0920*/  HMMA.16816.F16 R6, R16.reuse, R2.reuse, R6 ;
/*0930*/  HMMA.16816.F16 R4, R16.reuse, R2.reuse, R4 ;
/*0940*/  HMMA.16816.F16 R22, R16.reuse, R2.reuse, R22 ;
/*0950*/  HMMA.16816.F16 R20, R16.reuse, R2.reuse, R20 ;
/*0960*/  HMMA.16816.F16 R14, R16.reuse, R2.reuse, R14 ;
/*0970*/  HMMA.16816.F16 R12, R16.reuse, R2.reuse, R12 ;
/*0980*/  HMMA.16816.F16 R10, R16.reuse, R2.reuse, R10 ;
/*0990*/  HMMA.16816.F16 R8, R16.reuse, R2.reuse, R8 ;
/*09a0*/  HMMA.16816.F16 R6, R16.reuse, R2.reuse, R6 ;
/*09b0*/  HMMA.16816.F16 R4, R16.reuse, R2.reuse, R4 ;
/*09c0*/  HMMA.16816.F16 R22, R16.reuse, R2.reuse, R22 ;
/*09d0*/  HMMA.16816.F16 R20, R16.reuse, R2.reuse, R20 ;
/*09e0*/  HMMA.16816.F16 R14, R16.reuse, R2.reuse, R14 ;
/*09f0*/  HMMA.16816.F16 R12, R16.reuse, R2.reuse, R12 ;
/*0a00*/  HMMA.16816.F16 R10, R16.reuse, R2.reuse, R10 ;
/*0a10*/  HMMA.16816.F16 R8, R16.reuse, R2.reuse, R8 ;
/*0a20*/  HMMA.16816.F16 R6, R16.reuse, R2.reuse, R6 ;
/*0a30*/  HMMA.16816.F16 R4, R16.reuse, R2.reuse, R4 ;
/*0a40*/  HMMA.16816.F16 R22, R16.reuse, R2.reuse, R22 ;
/*0a50*/  HMMA.16816.F16 R20, R16.reuse, R2.reuse, R20 ;
/*0a60*/  HMMA.16816.F16 R14, R16.reuse, R2.reuse, R14 ;
/*0a70*/  HMMA.16816.F16 R12, R16.reuse, R2.reuse, R12 ;
/*0a80*/  HMMA.16816.F16 R10, R16.reuse, R2.reuse, R10 ;
/*0a90*/  HMMA.16816.F16 R8, R16.reuse, R2.reuse, R8 ;
/*0aa0*/  HMMA.16816.F16 R6, R16.reuse, R2.reuse, R6 ;
/*0ab0*/  HMMA.16816.F16 R4, R16, R2, R4 ;
/*0ac0*/  @P1 BRA 0x2a0 ;
/*0ad0*/  NOP ;
```

### matrix instruction interval source -- HMMA.1688.F32, the shape axis alone

```
kernel              interval_source_1688_f32
mechanism           a matrix instruction's initiation interval follows from its shape and from one throughput rate per datatype and accumulate class, floored, rather than from the opcode, so moving either term alone moves the interval by the amount that term contributes
owning spec         spec-06 section 5
measured            cycles per MMA issued by one warp = 16.017, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per MMA issued by one warp = 16.02, bound 0.005 spread over 15 repetitions [ada-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            131215.0000 cycles over 8192 operations and 64 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              199 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*01c0*/  R2UR UR10, R4 ;
/*01d0*/  IADD3 R31, R0.reuse, 0x1f, RZ ;
/*01e0*/  UMOV UR4, URZ ;
/*01f0*/  IADD3 R30, R0.reuse, 0x1e, RZ ;
/*0200*/  IADD3 R29, R0.reuse, 0x1d, RZ ;
/*0210*/  IADD3 R28, R0.reuse, 0x1c, RZ ;
/*0220*/  R2UR UR11, R5 ;
/*0230*/  IADD3 R27, R0.reuse, 0x1b, RZ ;
/*0240*/  IADD3 R26, R0, 0x1a, RZ ;
/*0250*/  IADD3 R25, R0.reuse, 0x19, RZ ;
/*0260*/  IADD3 R24, R0.reuse, 0x18, RZ ;
/*0270*/  IADD3 R23, R0.reuse, 0x17, RZ ;
/*0280*/  IADD3 R22, R0.reuse, 0x16, RZ ;
/*0290*/  IADD3 R21, R0.reuse, 0x15, RZ ;
/*02a0*/  IADD3 R20, R0, 0x14, RZ ;
/*02b0*/  IADD3 R19, R0.reuse, 0x13, RZ ;
/*02c0*/  IADD3 R18, R0.reuse, 0x12, RZ ;
/*02d0*/  IADD3 R17, R0.reuse, 0x11, RZ ;
/*02e0*/  IADD3 R16, R0.reuse, 0x10, RZ ;
/*02f0*/  IADD3 R15, R0.reuse, 0xf, RZ ;
/*0300*/  IADD3 R14, R0, 0xe, RZ ;
/*0310*/  IADD3 R13, R0.reuse, 0xd, RZ ;
/*0320*/  IADD3 R12, R0.reuse, 0xc, RZ ;
/*0330*/  IADD3 R11, R0.reuse, 0xb, RZ ;
/*0340*/  IADD3 R10, R0.reuse, 0xa, RZ ;
/*0350*/  IADD3 R9, R0.reuse, 0x9, RZ ;
/*0360*/  IADD3 R8, R0, 0x8, RZ ;
/*0370*/  IADD3 R7, R0.reuse, 0x7, RZ ;
/*0380*/  IADD3 R6, R0.reuse, 0x6, RZ ;
/*0390*/  IADD3 R5, R0.reuse, 0x5, RZ ;
/*03a0*/  IADD3 R4, R0.reuse, 0x4, RZ ;
/*03b0*/  IADD3 R35, R0.reuse, 0x3, RZ ;
/*03c0*/  IADD3 R34, R0, 0x2, RZ ;
/*03d0*/  IADD3 R33, R0, 0x1, RZ ;
/*03e0*/  I2FP.F32.U32 R32, R0 ;
/*03f0*/  I2FP.F32.U32 R31, R31 ;
/*0400*/  I2FP.F32.U32 R30, R30 ;
/*0410*/  I2FP.F32.U32 R29, R29 ;
/*0420*/  I2FP.F32.U32 R28, R28 ;
/*0430*/  I2FP.F32.U32 R27, R27 ;
/*0440*/  I2FP.F32.U32 R26, R26 ;
/*0450*/  I2FP.F32.U32 R25, R25 ;
/*0460*/  I2FP.F32.U32 R24, R24 ;
/*0470*/  I2FP.F32.U32 R23, R23 ;
/*0480*/  I2FP.F32.U32 R22, R22 ;
/*0490*/  I2FP.F32.U32 R21, R21 ;
/*04a0*/  I2FP.F32.U32 R20, R20 ;
/*04b0*/  I2FP.F32.U32 R19, R19 ;
/*04c0*/  I2FP.F32.U32 R18, R18 ;
/*04d0*/  I2FP.F32.U32 R17, R17 ;
/*04e0*/  I2FP.F32.U32 R16, R16 ;
/*04f0*/  I2FP.F32.U32 R15, R15 ;
/*0500*/  I2FP.F32.U32 R14, R14 ;
/*0510*/  I2FP.F32.U32 R13, R13 ;
/*0520*/  I2FP.F32.U32 R12, R12 ;
/*0530*/  I2FP.F32.U32 R11, R11 ;
/*0540*/  I2FP.F32.U32 R10, R10 ;
/*0550*/  I2FP.F32.U32 R9, R9 ;
/*0560*/  I2FP.F32.U32 R8, R8 ;
/*0570*/  I2FP.F32.U32 R7, R7 ;
/*0580*/  I2FP.F32.U32 R6, R6 ;
/*0590*/  I2FP.F32.U32 R5, R5 ;
/*05a0*/  I2FP.F32.U32 R4, R4 ;
/*05b0*/  I2FP.F32.U32 R35, R35 ;
/*05c0*/  I2FP.F32.U32 R34, R34 ;
/*05d0*/  I2FP.F32.U32 R33, R33 ;
/*05e0*/  HMMA.1688.F32 R32, R2, R36, R32 ;
/*05f0*/  UIADD3 UR4, UR4, 0x10, URZ ;
/*0600*/  HMMA.1688.F32 R4, R2, R36, R4 ;
/*0610*/  UISETP.NE.AND UP0, UPT, UR4, 0x400, UPT ;
/*0620*/  HMMA.1688.F32 R8, R2.reuse, R36.reuse, R8 ;
/*0630*/  PLOP3.LUT P1, PT, PT, PT, UP0, 0x80, 0x0 ;
/*0640*/  HMMA.1688.F32 R12, R2.reuse, R36.reuse, R12 ;
/*0650*/  HMMA.1688.F32 R16, R2.reuse, R36.reuse, R16 ;
/*0660*/  HMMA.1688.F32 R20, R2.reuse, R36.reuse, R20 ;
/*0670*/  HMMA.1688.F32 R24, R2.reuse, R36.reuse, R24 ;
/*0680*/  HMMA.1688.F32 R28, R2.reuse, R36.reuse, R28 ;
/*0690*/  HMMA.1688.F32 R32, R2.reuse, R36.reuse, R32 ;
/*06a0*/  HMMA.1688.F32 R4, R2.reuse, R36.reuse, R4 ;
/*06b0*/  HMMA.1688.F32 R8, R2.reuse, R36.reuse, R8 ;
/*06c0*/  HMMA.1688.F32 R12, R2.reuse, R36.reuse, R12 ;
/*06d0*/  HMMA.1688.F32 R16, R2.reuse, R36.reuse, R16 ;
/*06e0*/  HMMA.1688.F32 R20, R2.reuse, R36.reuse, R20 ;
/*06f0*/  HMMA.1688.F32 R24, R2.reuse, R36.reuse, R24 ;
/*0700*/  HMMA.1688.F32 R28, R2.reuse, R36.reuse, R28 ;
/*0710*/  HMMA.1688.F32 R32, R2.reuse, R36.reuse, R32 ;
/*0720*/  HMMA.1688.F32 R4, R2.reuse, R36.reuse, R4 ;
/*0730*/  HMMA.1688.F32 R8, R2.reuse, R36.reuse, R8 ;
/*0740*/  HMMA.1688.F32 R12, R2.reuse, R36.reuse, R12 ;
/*0750*/  HMMA.1688.F32 R16, R2.reuse, R36.reuse, R16 ;
/*0760*/  HMMA.1688.F32 R20, R2.reuse, R36.reuse, R20 ;
/*0770*/  HMMA.1688.F32 R24, R2.reuse, R36.reuse, R24 ;
/*0780*/  HMMA.1688.F32 R28, R2.reuse, R36.reuse, R28 ;
/*0790*/  HMMA.1688.F32 R32, R2.reuse, R36.reuse, R32 ;
/*07a0*/  HMMA.1688.F32 R4, R2.reuse, R36.reuse, R4 ;
/*07b0*/  HMMA.1688.F32 R8, R2.reuse, R36.reuse, R8 ;
/*07c0*/  HMMA.1688.F32 R12, R2.reuse, R36.reuse, R12 ;
/*07d0*/  HMMA.1688.F32 R16, R2.reuse, R36.reuse, R16 ;
/*07e0*/  HMMA.1688.F32 R20, R2.reuse, R36.reuse, R20 ;
/*07f0*/  HMMA.1688.F32 R24, R2.reuse, R36.reuse, R24 ;
/*0800*/  HMMA.1688.F32 R28, R2.reuse, R36.reuse, R28 ;
/*0810*/  HMMA.1688.F32 R32, R2.reuse, R36.reuse, R32 ;
/*0820*/  HMMA.1688.F32 R4, R2.reuse, R36.reuse, R4 ;
/*0830*/  HMMA.1688.F32 R8, R2.reuse, R36.reuse, R8 ;
/*0840*/  HMMA.1688.F32 R12, R2.reuse, R36.reuse, R12 ;
/*0850*/  HMMA.1688.F32 R16, R2.reuse, R36.reuse, R16 ;
/*0860*/  HMMA.1688.F32 R20, R2.reuse, R36.reuse, R20 ;
/*0870*/  HMMA.1688.F32 R24, R2.reuse, R36.reuse, R24 ;
/*0880*/  HMMA.1688.F32 R28, R2.reuse, R36.reuse, R28 ;
/*0890*/  HMMA.1688.F32 R32, R2.reuse, R36.reuse, R32 ;
/*08a0*/  HMMA.1688.F32 R4, R2.reuse, R36.reuse, R4 ;
/*08b0*/  HMMA.1688.F32 R8, R2.reuse, R36.reuse, R8 ;
/*08c0*/  HMMA.1688.F32 R12, R2.reuse, R36.reuse, R12 ;
/*08d0*/  HMMA.1688.F32 R16, R2.reuse, R36.reuse, R16 ;
/*08e0*/  HMMA.1688.F32 R20, R2.reuse, R36.reuse, R20 ;
/*08f0*/  HMMA.1688.F32 R24, R2.reuse, R36.reuse, R24 ;
/*0900*/  HMMA.1688.F32 R28, R2.reuse, R36.reuse, R28 ;
/*0910*/  HMMA.1688.F32 R32, R2.reuse, R36.reuse, R32 ;
/*0920*/  HMMA.1688.F32 R4, R2.reuse, R36.reuse, R4 ;
/*0930*/  HMMA.1688.F32 R8, R2.reuse, R36.reuse, R8 ;
/*0940*/  HMMA.1688.F32 R12, R2.reuse, R36.reuse, R12 ;
/*0950*/  HMMA.1688.F32 R16, R2.reuse, R36.reuse, R16 ;
/*0960*/  HMMA.1688.F32 R20, R2.reuse, R36.reuse, R20 ;
/*0970*/  HMMA.1688.F32 R24, R2.reuse, R36.reuse, R24 ;
/*0980*/  HMMA.1688.F32 R28, R2.reuse, R36.reuse, R28 ;
/*0990*/  HMMA.1688.F32 R32, R2.reuse, R36.reuse, R32 ;
/*09a0*/  HMMA.1688.F32 R4, R2.reuse, R36.reuse, R4 ;
/*09b0*/  HMMA.1688.F32 R8, R2.reuse, R36.reuse, R8 ;
/*09c0*/  HMMA.1688.F32 R12, R2.reuse, R36.reuse, R12 ;
/*09d0*/  HMMA.1688.F32 R16, R2.reuse, R36.reuse, R16 ;
/*09e0*/  HMMA.1688.F32 R20, R2.reuse, R36.reuse, R20 ;
/*09f0*/  HMMA.1688.F32 R24, R2.reuse, R36.reuse, R24 ;
/*0a00*/  HMMA.1688.F32 R28, R2.reuse, R36.reuse, R28 ;
/*0a10*/  HMMA.1688.F32 R32, R2.reuse, R36.reuse, R32 ;
/*0a20*/  HMMA.1688.F32 R4, R2.reuse, R36.reuse, R4 ;
/*0a30*/  HMMA.1688.F32 R8, R2.reuse, R36.reuse, R8 ;
/*0a40*/  HMMA.1688.F32 R12, R2.reuse, R36.reuse, R12 ;
/*0a50*/  HMMA.1688.F32 R16, R2.reuse, R36.reuse, R16 ;
/*0a60*/  HMMA.1688.F32 R20, R2.reuse, R36.reuse, R20 ;
/*0a70*/  HMMA.1688.F32 R24, R2.reuse, R36.reuse, R24 ;
/*0a80*/  HMMA.1688.F32 R28, R2.reuse, R36.reuse, R28 ;
/*0a90*/  HMMA.1688.F32 R32, R2.reuse, R36.reuse, R32 ;
/*0aa0*/  HMMA.1688.F32 R4, R2.reuse, R36.reuse, R4 ;
/*0ab0*/  HMMA.1688.F32 R8, R2.reuse, R36.reuse, R8 ;
/*0ac0*/  HMMA.1688.F32 R12, R2.reuse, R36.reuse, R12 ;
/*0ad0*/  HMMA.1688.F32 R16, R2.reuse, R36.reuse, R16 ;
/*0ae0*/  HMMA.1688.F32 R20, R2.reuse, R36.reuse, R20 ;
/*0af0*/  HMMA.1688.F32 R24, R2.reuse, R36.reuse, R24 ;
/*0b00*/  HMMA.1688.F32 R28, R2.reuse, R36.reuse, R28 ;
/*0b10*/  HMMA.1688.F32 R32, R2.reuse, R36.reuse, R32 ;
/*0b20*/  HMMA.1688.F32 R4, R2.reuse, R36.reuse, R4 ;
/*0b30*/  HMMA.1688.F32 R8, R2.reuse, R36.reuse, R8 ;
/*0b40*/  HMMA.1688.F32 R12, R2.reuse, R36.reuse, R12 ;
/*0b50*/  HMMA.1688.F32 R16, R2.reuse, R36.reuse, R16 ;
/*0b60*/  HMMA.1688.F32 R20, R2.reuse, R36.reuse, R20 ;
/*0b70*/  HMMA.1688.F32 R24, R2.reuse, R36.reuse, R24 ;
/*0b80*/  HMMA.1688.F32 R28, R2.reuse, R36.reuse, R28 ;
/*0b90*/  HMMA.1688.F32 R32, R2.reuse, R36.reuse, R32 ;
/*0ba0*/  HMMA.1688.F32 R4, R2.reuse, R36.reuse, R4 ;
/*0bb0*/  HMMA.1688.F32 R8, R2.reuse, R36.reuse, R8 ;
/*0bc0*/  HMMA.1688.F32 R12, R2.reuse, R36.reuse, R12 ;
/*0bd0*/  HMMA.1688.F32 R16, R2.reuse, R36.reuse, R16 ;
/*0be0*/  HMMA.1688.F32 R20, R2.reuse, R36.reuse, R20 ;
/*0bf0*/  HMMA.1688.F32 R24, R2.reuse, R36.reuse, R24 ;
/*0c00*/  HMMA.1688.F32 R28, R2.reuse, R36.reuse, R28 ;
/*0c10*/  HMMA.1688.F32 R32, R2.reuse, R36.reuse, R32 ;
/*0c20*/  HMMA.1688.F32 R4, R2.reuse, R36.reuse, R4 ;
/*0c30*/  HMMA.1688.F32 R8, R2.reuse, R36.reuse, R8 ;
/*0c40*/  HMMA.1688.F32 R12, R2.reuse, R36.reuse, R12 ;
/*0c50*/  HMMA.1688.F32 R16, R2.reuse, R36.reuse, R16 ;
/*0c60*/  HMMA.1688.F32 R20, R2.reuse, R36.reuse, R20 ;
/*0c70*/  HMMA.1688.F32 R24, R2.reuse, R36.reuse, R24 ;
/*0c80*/  HMMA.1688.F32 R28, R2.reuse, R36.reuse, R28 ;
/*0c90*/  HMMA.1688.F32 R32, R2.reuse, R36.reuse, R32 ;
/*0ca0*/  HMMA.1688.F32 R4, R2.reuse, R36.reuse, R4 ;
/*0cb0*/  HMMA.1688.F32 R8, R2.reuse, R36.reuse, R8 ;
/*0cc0*/  HMMA.1688.F32 R12, R2.reuse, R36.reuse, R12 ;
/*0cd0*/  HMMA.1688.F32 R16, R2.reuse, R36.reuse, R16 ;
/*0ce0*/  HMMA.1688.F32 R20, R2.reuse, R36.reuse, R20 ;
/*0cf0*/  HMMA.1688.F32 R24, R2.reuse, R36.reuse, R24 ;
/*0d00*/  HMMA.1688.F32 R28, R2.reuse, R36.reuse, R28 ;
/*0d10*/  HMMA.1688.F32 R32, R2.reuse, R36.reuse, R32 ;
/*0d20*/  HMMA.1688.F32 R4, R2.reuse, R36.reuse, R4 ;
/*0d30*/  HMMA.1688.F32 R8, R2.reuse, R36.reuse, R8 ;
/*0d40*/  HMMA.1688.F32 R12, R2.reuse, R36.reuse, R12 ;
/*0d50*/  HMMA.1688.F32 R16, R2.reuse, R36.reuse, R16 ;
/*0d60*/  HMMA.1688.F32 R20, R2.reuse, R36.reuse, R20 ;
/*0d70*/  HMMA.1688.F32 R24, R2.reuse, R36.reuse, R24 ;
/*0d80*/  HMMA.1688.F32 R28, R2.reuse, R36.reuse, R28 ;
/*0d90*/  HMMA.1688.F32 R32, R2.reuse, R36.reuse, R32 ;
/*0da0*/  HMMA.1688.F32 R4, R2.reuse, R36.reuse, R4 ;
/*0db0*/  HMMA.1688.F32 R8, R2.reuse, R36.reuse, R8 ;
/*0dc0*/  HMMA.1688.F32 R12, R2.reuse, R36.reuse, R12 ;
/*0dd0*/  HMMA.1688.F32 R16, R2.reuse, R36.reuse, R16 ;
/*0de0*/  HMMA.1688.F32 R20, R2.reuse, R36.reuse, R20 ;
/*0df0*/  HMMA.1688.F32 R24, R2.reuse, R36.reuse, R24 ;
/*0e00*/  HMMA.1688.F32 R28, R2, R36, R28 ;
/*0e10*/  @P1 BRA 0x5e0 ;
/*0e20*/  NOP ;
```

### the cost of an asynchronous copy to the issuing warp -- one copy, committed and waited on immediately

```
kernel              ldgsts_latency
mechanism           LDGSTS writes shared memory with no register destination, so it costs the issuing warp an acceptance slot rather than its latency, and the latency is observable only through a group wait
owning spec         spec-05 section 5
measured            cycles per asynchronous copy issued by one warp = 56.754, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per asynchronous copy issued by one warp = 39 [ampere-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            58116.0000 cycles over 1024 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              19 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0250*/  IMAD.MOV.U32 R8, RZ, RZ, RZ ;
/*0260*/  @!PT LDS RZ, [RZ] ;
/*0270*/  @!PT LDS RZ, [RZ] ;
/*0280*/  @!PT LDS RZ, [RZ] ;
/*0290*/  LDGSTS.E [R9], [R4.64] ;
/*02a0*/  IADD3 R8, R8, 0x1, RZ ;
/*02b0*/  LDGDEPBAR ;
/*02c0*/  ISETP.NE.AND P1, PT, R8, 0x100, PT ;
/*02d0*/  DEPBAR.LE SB0, 0x0 ;
/*02e0*/  LDGSTS.E [R9+0x80], [R4.64+0x80] ;
/*02f0*/  LDGDEPBAR ;
/*0300*/  DEPBAR.LE SB0, 0x0 ;
/*0310*/  LDGSTS.E [R9+0x100], [R4.64+0x100] ;
/*0320*/  LDGDEPBAR ;
/*0330*/  DEPBAR.LE SB0, 0x0 ;
/*0340*/  LDGSTS.E [R9+0x180], [R4.64+0x180] ;
/*0350*/  LDGDEPBAR ;
/*0360*/  DEPBAR.LE SB0, 0x0 ;
/*0370*/  @P1 BRA 0x260 ;
```

### the cost of an asynchronous copy to the issuing warp -- eight copies a pass with three groups outstanding

```
kernel              ldgsts_interval
mechanism           LDGSTS writes shared memory with no register destination, so it costs the issuing warp an acceptance slot rather than its latency, and the latency is observable only through a group wait
owning spec         spec-05 section 5
measured            cycles per asynchronous copy issued by one warp = 8.627, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per asynchronous copy issued by one warp = 4 [ada-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            17668.0000 cycles over 2048 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              17 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0250*/  IMAD.MOV.U32 R10, RZ, RZ, RZ ;
/*0260*/  @!PT LDS RZ, [RZ] ;
/*0270*/  @!PT LDS RZ, [RZ] ;
/*0280*/  @!PT LDS RZ, [RZ] ;
/*0290*/  LDGSTS.E [R5], [R6.64] ;
/*02a0*/  IADD3 R10, R10, 0x1, RZ ;
/*02b0*/  LDGSTS.E [R5+0x80], [R6.64+0x80] ;
/*02c0*/  ISETP.NE.AND P1, PT, R10, 0x100, PT ;
/*02d0*/  LDGSTS.E [R5+0x100], [R6.64+0x100] ;
/*02e0*/  LDGSTS.E [R5+0x180], [R6.64+0x180] ;
/*02f0*/  LDGSTS.E [R5+0x200], [R6.64+0x200] ;
/*0300*/  LDGSTS.E [R5+0x280], [R6.64+0x280] ;
/*0310*/  LDGSTS.E [R5+0x300], [R6.64+0x300] ;
/*0320*/  LDGSTS.E [R5+0x380], [R6.64+0x380] ;
/*0330*/  LDGDEPBAR ;
/*0340*/  DEPBAR.LE SB0, 0x3 ;
/*0350*/  @P1 BRA 0x260 ;
```

### LDSM is a shared-memory access -- one fragment, 128 bytes, one phase

```
kernel              ldsm_x1
mechanism           LDSM reads its fragments through the shared memory bank array, so its cost is the array's rate applied to the bytes the form moves and not a property of the tensor unit
owning spec         spec-05 section 6
measured            cycles per LDSM issued by one warp = 6.508, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per LDSM issued by one warp = 4 [ada-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            13328.0000 cycles over 2048 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              12 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0210*/  MOV R5, RZ ;
/*0220*/  IADD3 R5, R5, 0x1, RZ ;
/*0230*/  LDSM.16.M88 R6, [R4] ;
/*0240*/  ISETP.NE.AND P1, PT, R5, 0x100, PT ;
/*0250*/  LDSM.16.M88 R7, [R4+0x200] ;
/*0260*/  LDSM.16.M88 R9, [R4+0x400] ;
/*0270*/  LDSM.16.M88 R10, [R4+0x600] ;
/*0280*/  LDSM.16.M88 R11, [R4+0x800] ;
/*0290*/  LDSM.16.M88 R12, [R4+0xa00] ;
/*02a0*/  LDSM.16.M88 R13, [R4+0xc00] ;
/*02b0*/  LDSM.16.M88 R14, [R4+0xe00] ;
/*02c0*/  @P1 BRA 0x220 ;
```

### LDSM is a shared-memory access -- two fragments, 256 bytes, two phases

```
kernel              ldsm_x2
mechanism           LDSM reads its fragments through the shared memory bank array, so its cost is the array's rate applied to the bytes the form moves and not a property of the tensor unit
owning spec         spec-05 section 6
measured            cycles per LDSM issued by one warp = 6.748, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per LDSM issued by one warp = 4 [ada-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            13820.0000 cycles over 2048 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              12 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0210*/  IMAD.MOV.U32 R6, RZ, RZ, RZ ;
/*0220*/  IADD3 R6, R6, 0x1, RZ ;
/*0230*/  LDSM.16.M88.2 R16, [R3] ;
/*0240*/  ISETP.NE.AND P1, PT, R6, 0x100, PT ;
/*0250*/  LDSM.16.M88.2 R18, [R3+0x200] ;
/*0260*/  LDSM.16.M88.2 R20, [R3+0x400] ;
/*0270*/  LDSM.16.M88.2 R22, [R3+0x600] ;
/*0280*/  LDSM.16.M88.2 R14, [R3+0x800] ;
/*0290*/  LDSM.16.M88.2 R12, [R3+0xa00] ;
/*02a0*/  LDSM.16.M88.2 R10, [R3+0xc00] ;
/*02b0*/  LDSM.16.M88.2 R8, [R3+0xe00] ;
/*02c0*/  @P1 BRA 0x220 ;
```

### LDSM is a shared-memory access -- four fragments, 512 bytes, four phases

```
kernel              ldsm_x4
mechanism           LDSM reads its fragments through the shared memory bank array, so its cost is the array's rate applied to the bytes the form moves and not a property of the tensor unit
owning spec         spec-05 section 6
measured            cycles per LDSM issued by one warp = 10.732, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per LDSM issued by one warp = 8 [ada-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            21980.0000 cycles over 2048 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              12 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0210*/  IMAD.MOV.U32 R38, RZ, RZ, RZ ;
/*0220*/  IADD3 R38, R38, 0x1, RZ ;
/*0230*/  LDSM.16.M88.4 R4, [R3] ;
/*0240*/  ISETP.NE.AND P1, PT, R38, 0x100, PT ;
/*0250*/  LDSM.16.M88.4 R8, [R3+0x200] ;
/*0260*/  LDSM.16.M88.4 R12, [R3+0x400] ;
/*0270*/  LDSM.16.M88.4 R16, [R3+0x600] ;
/*0280*/  LDSM.16.M88.4 R20, [R3+0x800] ;
/*0290*/  LDSM.16.M88.4 R24, [R3+0xa00] ;
/*02a0*/  LDSM.16.M88.4 R28, [R3+0xc00] ;
/*02b0*/  LDSM.16.M88.4 R32, [R3+0xe00] ;
/*02c0*/  @P1 BRA 0x220 ;
```

### mma initiation interval -- HMMA.16816.F32 at 1 warp

```
kernel              mma_interval_16816_f32_w1
mechanism           the interval at which one warp can place HMMA.16816.F32 into its sub-core's tensor pipe with no dependence between successive instructions
owning spec         spec-06
measured            cycles per MMA issued by one warp = 32.016, bound spread 0.0006 over 15 repetitions [ada-measured]
expected            cycles per MMA issued by one warp = 32.02, bound 0.005 spread over 15 repetitions [ada-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0006
interval            262277.5000 cycles over 8192 operations and 64 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              199 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*01f0*/  R2UR UR8, R8 ;
/*0200*/  IADD3 R31, R0.reuse, 0x1f, RZ ;
/*0210*/  UMOV UR4, URZ ;
/*0220*/  IADD3 R30, R0.reuse, 0x1e, RZ ;
/*0230*/  IADD3 R29, R0.reuse, 0x1d, RZ ;
/*0240*/  IADD3 R28, R0.reuse, 0x1c, RZ ;
/*0250*/  R2UR UR9, R9 ;
/*0260*/  IADD3 R27, R0.reuse, 0x1b, RZ ;
/*0270*/  IADD3 R26, R0, 0x1a, RZ ;
/*0280*/  IADD3 R25, R0.reuse, 0x19, RZ ;
/*0290*/  IADD3 R24, R0.reuse, 0x18, RZ ;
/*02a0*/  IADD3 R23, R0.reuse, 0x17, RZ ;
/*02b0*/  IADD3 R22, R0.reuse, 0x16, RZ ;
/*02c0*/  IADD3 R21, R0.reuse, 0x15, RZ ;
/*02d0*/  IADD3 R20, R0, 0x14, RZ ;
/*02e0*/  IADD3 R19, R0.reuse, 0x13, RZ ;
/*02f0*/  IADD3 R18, R0.reuse, 0x12, RZ ;
/*0300*/  IADD3 R17, R0.reuse, 0x11, RZ ;
/*0310*/  IADD3 R16, R0.reuse, 0x10, RZ ;
/*0320*/  IADD3 R15, R0.reuse, 0xf, RZ ;
/*0330*/  IADD3 R14, R0, 0xe, RZ ;
/*0340*/  IADD3 R13, R0.reuse, 0xd, RZ ;
/*0350*/  IADD3 R12, R0.reuse, 0xc, RZ ;
/*0360*/  IADD3 R11, R0.reuse, 0xb, RZ ;
/*0370*/  IADD3 R10, R0.reuse, 0xa, RZ ;
/*0380*/  IADD3 R9, R0.reuse, 0x9, RZ ;
/*0390*/  IADD3 R8, R0, 0x8, RZ ;
/*03a0*/  IADD3 R39, R0.reuse, 0x7, RZ ;
/*03b0*/  IADD3 R38, R0.reuse, 0x6, RZ ;
/*03c0*/  IADD3 R37, R0.reuse, 0x5, RZ ;
/*03d0*/  IADD3 R36, R0.reuse, 0x4, RZ ;
/*03e0*/  IADD3 R35, R0.reuse, 0x3, RZ ;
/*03f0*/  IADD3 R34, R0, 0x2, RZ ;
/*0400*/  IADD3 R33, R0, 0x1, RZ ;
/*0410*/  I2FP.F32.U32 R32, R0 ;
/*0420*/  I2FP.F32.U32 R31, R31 ;
/*0430*/  I2FP.F32.U32 R30, R30 ;
/*0440*/  I2FP.F32.U32 R29, R29 ;
/*0450*/  I2FP.F32.U32 R28, R28 ;
/*0460*/  I2FP.F32.U32 R27, R27 ;
/*0470*/  I2FP.F32.U32 R26, R26 ;
/*0480*/  I2FP.F32.U32 R25, R25 ;
/*0490*/  I2FP.F32.U32 R24, R24 ;
/*04a0*/  I2FP.F32.U32 R23, R23 ;
/*04b0*/  I2FP.F32.U32 R22, R22 ;
/*04c0*/  I2FP.F32.U32 R21, R21 ;
/*04d0*/  I2FP.F32.U32 R20, R20 ;
/*04e0*/  I2FP.F32.U32 R19, R19 ;
/*04f0*/  I2FP.F32.U32 R18, R18 ;
/*0500*/  I2FP.F32.U32 R17, R17 ;
/*0510*/  I2FP.F32.U32 R16, R16 ;
/*0520*/  I2FP.F32.U32 R15, R15 ;
/*0530*/  I2FP.F32.U32 R14, R14 ;
/*0540*/  I2FP.F32.U32 R13, R13 ;
/*0550*/  I2FP.F32.U32 R12, R12 ;
/*0560*/  I2FP.F32.U32 R11, R11 ;
/*0570*/  I2FP.F32.U32 R10, R10 ;
/*0580*/  I2FP.F32.U32 R9, R9 ;
/*0590*/  I2FP.F32.U32 R8, R8 ;
/*05a0*/  I2FP.F32.U32 R39, R39 ;
/*05b0*/  I2FP.F32.U32 R38, R38 ;
/*05c0*/  I2FP.F32.U32 R37, R37 ;
/*05d0*/  I2FP.F32.U32 R36, R36 ;
/*05e0*/  I2FP.F32.U32 R35, R35 ;
/*05f0*/  I2FP.F32.U32 R34, R34 ;
/*0600*/  I2FP.F32.U32 R33, R33 ;
/*0610*/  HMMA.16816.F32 R32, R4, R2, R32 ;
/*0620*/  UIADD3 UR4, UR4, 0x10, URZ ;
/*0630*/  UISETP.NE.AND UP0, UPT, UR4, 0x400, UPT ;
/*0640*/  HMMA.16816.F32 R36, R4, R2, R36 ;
/*0650*/  PLOP3.LUT P1, PT, PT, PT, UP0, 0x80, 0x0 ;
/*0660*/  HMMA.16816.F32 R8, R4.reuse, R2.reuse, R8 ;
/*0670*/  HMMA.16816.F32 R12, R4.reuse, R2.reuse, R12 ;
/*0680*/  HMMA.16816.F32 R16, R4.reuse, R2.reuse, R16 ;
/*0690*/  HMMA.16816.F32 R20, R4.reuse, R2.reuse, R20 ;
/*06a0*/  HMMA.16816.F32 R24, R4.reuse, R2.reuse, R24 ;
/*06b0*/  HMMA.16816.F32 R28, R4.reuse, R2.reuse, R28 ;
/*06c0*/  HMMA.16816.F32 R32, R4.reuse, R2.reuse, R32 ;
/*06d0*/  HMMA.16816.F32 R36, R4.reuse, R2.reuse, R36 ;
/*06e0*/  HMMA.16816.F32 R8, R4.reuse, R2.reuse, R8 ;
/*06f0*/  HMMA.16816.F32 R12, R4.reuse, R2.reuse, R12 ;
/*0700*/  HMMA.16816.F32 R16, R4.reuse, R2.reuse, R16 ;
/*0710*/  HMMA.16816.F32 R20, R4.reuse, R2.reuse, R20 ;
/*0720*/  HMMA.16816.F32 R24, R4.reuse, R2.reuse, R24 ;
/*0730*/  HMMA.16816.F32 R28, R4.reuse, R2.reuse, R28 ;
/*0740*/  HMMA.16816.F32 R32, R4.reuse, R2.reuse, R32 ;
/*0750*/  HMMA.16816.F32 R36, R4.reuse, R2.reuse, R36 ;
/*0760*/  HMMA.16816.F32 R8, R4.reuse, R2.reuse, R8 ;
/*0770*/  HMMA.16816.F32 R12, R4.reuse, R2.reuse, R12 ;
/*0780*/  HMMA.16816.F32 R16, R4.reuse, R2.reuse, R16 ;
/*0790*/  HMMA.16816.F32 R20, R4.reuse, R2.reuse, R20 ;
/*07a0*/  HMMA.16816.F32 R24, R4.reuse, R2.reuse, R24 ;
/*07b0*/  HMMA.16816.F32 R28, R4.reuse, R2.reuse, R28 ;
/*07c0*/  HMMA.16816.F32 R32, R4.reuse, R2.reuse, R32 ;
/*07d0*/  HMMA.16816.F32 R36, R4.reuse, R2.reuse, R36 ;
/*07e0*/  HMMA.16816.F32 R8, R4.reuse, R2.reuse, R8 ;
/*07f0*/  HMMA.16816.F32 R12, R4.reuse, R2.reuse, R12 ;
/*0800*/  HMMA.16816.F32 R16, R4.reuse, R2.reuse, R16 ;
/*0810*/  HMMA.16816.F32 R20, R4.reuse, R2.reuse, R20 ;
/*0820*/  HMMA.16816.F32 R24, R4.reuse, R2.reuse, R24 ;
/*0830*/  HMMA.16816.F32 R28, R4.reuse, R2.reuse, R28 ;
/*0840*/  HMMA.16816.F32 R32, R4.reuse, R2.reuse, R32 ;
/*0850*/  HMMA.16816.F32 R36, R4.reuse, R2.reuse, R36 ;
/*0860*/  HMMA.16816.F32 R8, R4.reuse, R2.reuse, R8 ;
/*0870*/  HMMA.16816.F32 R12, R4.reuse, R2.reuse, R12 ;
/*0880*/  HMMA.16816.F32 R16, R4.reuse, R2.reuse, R16 ;
/*0890*/  HMMA.16816.F32 R20, R4.reuse, R2.reuse, R20 ;
/*08a0*/  HMMA.16816.F32 R24, R4.reuse, R2.reuse, R24 ;
/*08b0*/  HMMA.16816.F32 R28, R4.reuse, R2.reuse, R28 ;
/*08c0*/  HMMA.16816.F32 R32, R4.reuse, R2.reuse, R32 ;
/*08d0*/  HMMA.16816.F32 R36, R4.reuse, R2.reuse, R36 ;
/*08e0*/  HMMA.16816.F32 R8, R4.reuse, R2.reuse, R8 ;
/*08f0*/  HMMA.16816.F32 R12, R4.reuse, R2.reuse, R12 ;
/*0900*/  HMMA.16816.F32 R16, R4.reuse, R2.reuse, R16 ;
/*0910*/  HMMA.16816.F32 R20, R4.reuse, R2.reuse, R20 ;
/*0920*/  HMMA.16816.F32 R24, R4.reuse, R2.reuse, R24 ;
/*0930*/  HMMA.16816.F32 R28, R4.reuse, R2.reuse, R28 ;
/*0940*/  HMMA.16816.F32 R32, R4.reuse, R2.reuse, R32 ;
/*0950*/  HMMA.16816.F32 R36, R4.reuse, R2.reuse, R36 ;
/*0960*/  HMMA.16816.F32 R8, R4.reuse, R2.reuse, R8 ;
/*0970*/  HMMA.16816.F32 R12, R4.reuse, R2.reuse, R12 ;
/*0980*/  HMMA.16816.F32 R16, R4.reuse, R2.reuse, R16 ;
/*0990*/  HMMA.16816.F32 R20, R4.reuse, R2.reuse, R20 ;
/*09a0*/  HMMA.16816.F32 R24, R4.reuse, R2.reuse, R24 ;
/*09b0*/  HMMA.16816.F32 R28, R4.reuse, R2.reuse, R28 ;
/*09c0*/  HMMA.16816.F32 R32, R4.reuse, R2.reuse, R32 ;
/*09d0*/  HMMA.16816.F32 R36, R4.reuse, R2.reuse, R36 ;
/*09e0*/  HMMA.16816.F32 R8, R4.reuse, R2.reuse, R8 ;
/*09f0*/  HMMA.16816.F32 R12, R4.reuse, R2.reuse, R12 ;
/*0a00*/  HMMA.16816.F32 R16, R4.reuse, R2.reuse, R16 ;
/*0a10*/  HMMA.16816.F32 R20, R4.reuse, R2.reuse, R20 ;
/*0a20*/  HMMA.16816.F32 R24, R4.reuse, R2.reuse, R24 ;
/*0a30*/  HMMA.16816.F32 R28, R4.reuse, R2.reuse, R28 ;
/*0a40*/  HMMA.16816.F32 R32, R4.reuse, R2.reuse, R32 ;
/*0a50*/  HMMA.16816.F32 R36, R4.reuse, R2.reuse, R36 ;
/*0a60*/  HMMA.16816.F32 R8, R4.reuse, R2.reuse, R8 ;
/*0a70*/  HMMA.16816.F32 R12, R4.reuse, R2.reuse, R12 ;
/*0a80*/  HMMA.16816.F32 R16, R4.reuse, R2.reuse, R16 ;
/*0a90*/  HMMA.16816.F32 R20, R4.reuse, R2.reuse, R20 ;
/*0aa0*/  HMMA.16816.F32 R24, R4.reuse, R2.reuse, R24 ;
/*0ab0*/  HMMA.16816.F32 R28, R4.reuse, R2.reuse, R28 ;
/*0ac0*/  HMMA.16816.F32 R32, R4.reuse, R2.reuse, R32 ;
/*0ad0*/  HMMA.16816.F32 R36, R4.reuse, R2.reuse, R36 ;
/*0ae0*/  HMMA.16816.F32 R8, R4.reuse, R2.reuse, R8 ;
/*0af0*/  HMMA.16816.F32 R12, R4.reuse, R2.reuse, R12 ;
/*0b00*/  HMMA.16816.F32 R16, R4.reuse, R2.reuse, R16 ;
/*0b10*/  HMMA.16816.F32 R20, R4.reuse, R2.reuse, R20 ;
/*0b20*/  HMMA.16816.F32 R24, R4.reuse, R2.reuse, R24 ;
/*0b30*/  HMMA.16816.F32 R28, R4.reuse, R2.reuse, R28 ;
/*0b40*/  HMMA.16816.F32 R32, R4.reuse, R2.reuse, R32 ;
/*0b50*/  HMMA.16816.F32 R36, R4.reuse, R2.reuse, R36 ;
/*0b60*/  HMMA.16816.F32 R8, R4.reuse, R2.reuse, R8 ;
/*0b70*/  HMMA.16816.F32 R12, R4.reuse, R2.reuse, R12 ;
/*0b80*/  HMMA.16816.F32 R16, R4.reuse, R2.reuse, R16 ;
/*0b90*/  HMMA.16816.F32 R20, R4.reuse, R2.reuse, R20 ;
/*0ba0*/  HMMA.16816.F32 R24, R4.reuse, R2.reuse, R24 ;
/*0bb0*/  HMMA.16816.F32 R28, R4.reuse, R2.reuse, R28 ;
/*0bc0*/  HMMA.16816.F32 R32, R4.reuse, R2.reuse, R32 ;
/*0bd0*/  HMMA.16816.F32 R36, R4.reuse, R2.reuse, R36 ;
/*0be0*/  HMMA.16816.F32 R8, R4.reuse, R2.reuse, R8 ;
/*0bf0*/  HMMA.16816.F32 R12, R4.reuse, R2.reuse, R12 ;
/*0c00*/  HMMA.16816.F32 R16, R4.reuse, R2.reuse, R16 ;
/*0c10*/  HMMA.16816.F32 R20, R4.reuse, R2.reuse, R20 ;
/*0c20*/  HMMA.16816.F32 R24, R4.reuse, R2.reuse, R24 ;
/*0c30*/  HMMA.16816.F32 R28, R4.reuse, R2.reuse, R28 ;
/*0c40*/  HMMA.16816.F32 R32, R4.reuse, R2.reuse, R32 ;
/*0c50*/  HMMA.16816.F32 R36, R4.reuse, R2.reuse, R36 ;
/*0c60*/  HMMA.16816.F32 R8, R4.reuse, R2.reuse, R8 ;
/*0c70*/  HMMA.16816.F32 R12, R4.reuse, R2.reuse, R12 ;
/*0c80*/  HMMA.16816.F32 R16, R4.reuse, R2.reuse, R16 ;
/*0c90*/  HMMA.16816.F32 R20, R4.reuse, R2.reuse, R20 ;
/*0ca0*/  HMMA.16816.F32 R24, R4.reuse, R2.reuse, R24 ;
/*0cb0*/  HMMA.16816.F32 R28, R4.reuse, R2.reuse, R28 ;
/*0cc0*/  HMMA.16816.F32 R32, R4.reuse, R2.reuse, R32 ;
/*0cd0*/  HMMA.16816.F32 R36, R4.reuse, R2.reuse, R36 ;
/*0ce0*/  HMMA.16816.F32 R8, R4.reuse, R2.reuse, R8 ;
/*0cf0*/  HMMA.16816.F32 R12, R4.reuse, R2.reuse, R12 ;
/*0d00*/  HMMA.16816.F32 R16, R4.reuse, R2.reuse, R16 ;
/*0d10*/  HMMA.16816.F32 R20, R4.reuse, R2.reuse, R20 ;
/*0d20*/  HMMA.16816.F32 R24, R4.reuse, R2.reuse, R24 ;
/*0d30*/  HMMA.16816.F32 R28, R4.reuse, R2.reuse, R28 ;
/*0d40*/  HMMA.16816.F32 R32, R4.reuse, R2.reuse, R32 ;
/*0d50*/  HMMA.16816.F32 R36, R4.reuse, R2.reuse, R36 ;
/*0d60*/  HMMA.16816.F32 R8, R4.reuse, R2.reuse, R8 ;
/*0d70*/  HMMA.16816.F32 R12, R4.reuse, R2.reuse, R12 ;
/*0d80*/  HMMA.16816.F32 R16, R4.reuse, R2.reuse, R16 ;
/*0d90*/  HMMA.16816.F32 R20, R4.reuse, R2.reuse, R20 ;
/*0da0*/  HMMA.16816.F32 R24, R4.reuse, R2.reuse, R24 ;
/*0db0*/  HMMA.16816.F32 R28, R4.reuse, R2.reuse, R28 ;
/*0dc0*/  HMMA.16816.F32 R32, R4.reuse, R2.reuse, R32 ;
/*0dd0*/  HMMA.16816.F32 R36, R4.reuse, R2.reuse, R36 ;
/*0de0*/  HMMA.16816.F32 R8, R4.reuse, R2.reuse, R8 ;
/*0df0*/  HMMA.16816.F32 R12, R4.reuse, R2.reuse, R12 ;
/*0e00*/  HMMA.16816.F32 R16, R4.reuse, R2.reuse, R16 ;
/*0e10*/  HMMA.16816.F32 R20, R4.reuse, R2.reuse, R20 ;
/*0e20*/  HMMA.16816.F32 R24, R4.reuse, R2.reuse, R24 ;
/*0e30*/  HMMA.16816.F32 R28, R4, R2, R28 ;
/*0e40*/  @P1 BRA 0x610 ;
/*0e50*/  NOP ;
```

### register file bank conflict -- one register in three operand positions

```
kernel              rf_bank_one_register
mechanism           the two banks of the register file have one read port each, so the source operands of one instruction that fall in the same bank are read one after another and the instruction stream is spaced by the busiest bank
owning spec         spec-04 section 7
measured            cycles per FFMA issued by one warp with no dependence and no operand reuse = 1.094, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per FFMA issued by one warp with no dependence and no operand reuse = 3 [sass-derived]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            35856.0000 cycles over 32768 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              139 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0140*/  MOV R15, RZ ;
/*0150*/  MOV R10, R2.reuse ;
/*0160*/  MOV R8, R2.reuse ;
/*0170*/  MOV R9, R2.reuse ;
/*0180*/  MOV R11, R2.reuse ;
/*0190*/  MOV R12, R2 ;
/*01a0*/  MOV R13, R2.reuse ;
/*01b0*/  MOV R14, R2 ;
/*01c0*/  FFMA R6, R14, R14, R14 ;
/*01d0*/  FFMA R7, R13, R13, R13 ;
/*01e0*/  FFMA R12, R12, R12, R12 ;
/*01f0*/  FFMA R11, R11, R11, R11 ;
/*0200*/  FFMA R9, R9, R9, R9 ;
/*0210*/  FFMA R8, R8, R8, R8 ;
/*0220*/  FFMA R10, R10, R10, R10 ;
/*0230*/  FFMA R2, R2, R2, R2 ;
/*0240*/  FFMA R6, R6, R6, R6 ;
/*0250*/  FFMA R7, R7, R7, R7 ;
/*0260*/  FFMA R12, R12, R12, R12 ;
/*0270*/  FFMA R11, R11, R11, R11 ;
/*0280*/  FFMA R9, R9, R9, R9 ;
/*0290*/  FFMA R8, R8, R8, R8 ;
/*02a0*/  FFMA R10, R10, R10, R10 ;
/*02b0*/  FFMA R2, R2, R2, R2 ;
/*02c0*/  FFMA R6, R6, R6, R6 ;
/*02d0*/  FFMA R7, R7, R7, R7 ;
/*02e0*/  FFMA R12, R12, R12, R12 ;
/*02f0*/  FFMA R11, R11, R11, R11 ;
/*0300*/  FFMA R9, R9, R9, R9 ;
/*0310*/  FFMA R8, R8, R8, R8 ;
/*0320*/  FFMA R10, R10, R10, R10 ;
/*0330*/  FFMA R2, R2, R2, R2 ;
/*0340*/  FFMA R6, R6, R6, R6 ;
/*0350*/  FFMA R7, R7, R7, R7 ;
/*0360*/  FFMA R12, R12, R12, R12 ;
/*0370*/  FFMA R11, R11, R11, R11 ;
/*0380*/  FFMA R9, R9, R9, R9 ;
/*0390*/  FFMA R8, R8, R8, R8 ;
/*03a0*/  FFMA R10, R10, R10, R10 ;
/*03b0*/  FFMA R2, R2, R2, R2 ;
/*03c0*/  FFMA R6, R6, R6, R6 ;
/*03d0*/  FFMA R7, R7, R7, R7 ;
/*03e0*/  FFMA R12, R12, R12, R12 ;
/*03f0*/  FFMA R11, R11, R11, R11 ;
/*0400*/  FFMA R9, R9, R9, R9 ;
/*0410*/  FFMA R8, R8, R8, R8 ;
/*0420*/  FFMA R10, R10, R10, R10 ;
/*0430*/  FFMA R2, R2, R2, R2 ;
/*0440*/  FFMA R6, R6, R6, R6 ;
/*0450*/  FFMA R7, R7, R7, R7 ;
/*0460*/  FFMA R12, R12, R12, R12 ;
/*0470*/  FFMA R11, R11, R11, R11 ;
/*0480*/  FFMA R9, R9, R9, R9 ;
/*0490*/  FFMA R8, R8, R8, R8 ;
/*04a0*/  FFMA R10, R10, R10, R10 ;
/*04b0*/  FFMA R2, R2, R2, R2 ;
/*04c0*/  FFMA R6, R6, R6, R6 ;
/*04d0*/  FFMA R7, R7, R7, R7 ;
/*04e0*/  FFMA R12, R12, R12, R12 ;
/*04f0*/  FFMA R11, R11, R11, R11 ;
/*0500*/  FFMA R9, R9, R9, R9 ;
/*0510*/  FFMA R8, R8, R8, R8 ;
/*0520*/  FFMA R10, R10, R10, R10 ;
/*0530*/  FFMA R2, R2, R2, R2 ;
/*0540*/  FFMA R6, R6, R6, R6 ;
/*0550*/  FFMA R7, R7, R7, R7 ;
/*0560*/  FFMA R12, R12, R12, R12 ;
/*0570*/  FFMA R11, R11, R11, R11 ;
/*0580*/  FFMA R9, R9, R9, R9 ;
/*0590*/  FFMA R8, R8, R8, R8 ;
/*05a0*/  FFMA R10, R10, R10, R10 ;
/*05b0*/  FFMA R2, R2, R2, R2 ;
/*05c0*/  FFMA R6, R6, R6, R6 ;
/*05d0*/  FFMA R7, R7, R7, R7 ;
/*05e0*/  FFMA R12, R12, R12, R12 ;
/*05f0*/  FFMA R11, R11, R11, R11 ;
/*0600*/  FFMA R9, R9, R9, R9 ;
/*0610*/  FFMA R8, R8, R8, R8 ;
/*0620*/  FFMA R10, R10, R10, R10 ;
/*0630*/  FFMA R2, R2, R2, R2 ;
/*0640*/  FFMA R6, R6, R6, R6 ;
/*0650*/  FFMA R7, R7, R7, R7 ;
/*0660*/  FFMA R12, R12, R12, R12 ;
/*0670*/  FFMA R11, R11, R11, R11 ;
/*0680*/  FFMA R9, R9, R9, R9 ;
/*0690*/  FFMA R8, R8, R8, R8 ;
/*06a0*/  FFMA R10, R10, R10, R10 ;
/*06b0*/  FFMA R2, R2, R2, R2 ;
/*06c0*/  FFMA R6, R6, R6, R6 ;
/*06d0*/  FFMA R7, R7, R7, R7 ;
/*06e0*/  FFMA R12, R12, R12, R12 ;
/*06f0*/  FFMA R11, R11, R11, R11 ;
/*0700*/  FFMA R9, R9, R9, R9 ;
/*0710*/  FFMA R8, R8, R8, R8 ;
/*0720*/  FFMA R10, R10, R10, R10 ;
/*0730*/  FFMA R2, R2, R2, R2 ;
/*0740*/  IADD3 R15, R15, 0x1, RZ ;
/*0750*/  FFMA R6, R6, R6, R6 ;
/*0760*/  FFMA R7, R7, R7, R7 ;
/*0770*/  FFMA R12, R12, R12, R12 ;
/*0780*/  FFMA R11, R11, R11, R11 ;
/*0790*/  FFMA R9, R9, R9, R9 ;
/*07a0*/  FFMA R8, R8, R8, R8 ;
/*07b0*/  FFMA R10, R10, R10, R10 ;
/*07c0*/  FFMA R2, R2, R2, R2 ;
/*07d0*/  ISETP.NE.AND P1, PT, R15, 0x100, PT ;
/*07e0*/  FFMA R6, R6, R6, R6 ;
/*07f0*/  FFMA R7, R7, R7, R7 ;
/*0800*/  FFMA R12, R12, R12, R12 ;
/*0810*/  FFMA R11, R11, R11, R11 ;
/*0820*/  FFMA R9, R9, R9, R9 ;
/*0830*/  FFMA R8, R8, R8, R8 ;
/*0840*/  FFMA R10, R10, R10, R10 ;
/*0850*/  FFMA R2, R2, R2, R2 ;
/*0860*/  FFMA R6, R6, R6, R6 ;
/*0870*/  FFMA R7, R7, R7, R7 ;
/*0880*/  FFMA R12, R12, R12, R12 ;
/*0890*/  FFMA R11, R11, R11, R11 ;
/*08a0*/  FFMA R9, R9, R9, R9 ;
/*08b0*/  FFMA R8, R8, R8, R8 ;
/*08c0*/  FFMA R10, R10, R10, R10 ;
/*08d0*/  FFMA R2, R2, R2, R2 ;
/*08e0*/  FFMA R6, R6, R6, R6 ;
/*08f0*/  FFMA R7, R7, R7, R7 ;
/*0900*/  FFMA R12, R12, R12, R12 ;
/*0910*/  FFMA R11, R11, R11, R11 ;
/*0920*/  FFMA R9, R9, R9, R9 ;
/*0930*/  FFMA R8, R8, R8, R8 ;
/*0940*/  FFMA R10, R10, R10, R10 ;
/*0950*/  FFMA R2, R2, R2, R2 ;
/*0960*/  FFMA R14, R6, R6, R6 ;
/*0970*/  FFMA R13, R7, R7, R7 ;
/*0980*/  FFMA R12, R12, R12, R12 ;
/*0990*/  FFMA R11, R11, R11, R11 ;
/*09a0*/  FFMA R9, R9, R9, R9 ;
/*09b0*/  FFMA R8, R8, R8, R8 ;
/*09c0*/  FFMA R10, R10, R10, R10 ;
/*09d0*/  FFMA R2, R2, R2, R2 ;
/*09e0*/  @P1 BRA 0x1c0 ;
```

### register file bank conflict -- two registers, the accumulator twice

```
kernel              rf_bank_two_registers
mechanism           the two banks of the register file have one read port each, so the source operands of one instruction that fall in the same bank are read one after another and the instruction stream is spaced by the busiest bank
owning spec         spec-04 section 7
measured            cycles per FFMA issued by one warp with no dependence and no operand reuse = 1.095, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per FFMA issued by one warp with no dependence and no operand reuse = 2 [sass-derived]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            35867.0000 cycles over 32768 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              146 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  IADD3 R7, R6.reuse, -0x1, RZ ;
/*0160*/  IADD3 R8, R6.reuse, -0x2, RZ ;
/*0170*/  IADD3 R9, R6.reuse, -0x3, RZ ;
/*0180*/  IADD3 R10, R6.reuse, -0x4, RZ ;
/*0190*/  IADD3 R11, R6.reuse, -0x5, RZ ;
/*01a0*/  IADD3 R12, R6, -0x6, RZ ;
/*01b0*/  IADD3 R13, R6, -0x7, RZ ;
/*01c0*/  MOV R20, RZ ;
/*01d0*/  MOV R14, R15.reuse ;
/*01e0*/  MOV R19, R15.reuse ;
/*01f0*/  MOV R16, R15.reuse ;
/*0200*/  MOV R21, R15 ;
/*0210*/  MOV R18, R15.reuse ;
/*0220*/  MOV R17, R15.reuse ;
/*0230*/  MOV R4, R15 ;
/*0240*/  FFMA R15, R6, R15, R15 ;
/*0250*/  FFMA R14, R7, R14, R14 ;
/*0260*/  FFMA R19, R8, R19, R19 ;
/*0270*/  FFMA R16, R9, R16, R16 ;
/*0280*/  FFMA R21, R10, R21, R21 ;
/*0290*/  FFMA R18, R11, R18, R18 ;
/*02a0*/  FFMA R17, R12, R17, R17 ;
/*02b0*/  FFMA R4, R13, R4, R4 ;
/*02c0*/  FFMA R15, R6, R15, R15 ;
/*02d0*/  FFMA R14, R7, R14, R14 ;
/*02e0*/  FFMA R19, R8, R19, R19 ;
/*02f0*/  FFMA R16, R9, R16, R16 ;
/*0300*/  FFMA R21, R10, R21, R21 ;
/*0310*/  FFMA R18, R11, R18, R18 ;
/*0320*/  FFMA R17, R12, R17, R17 ;
/*0330*/  FFMA R4, R13, R4, R4 ;
/*0340*/  FFMA R15, R6, R15, R15 ;
/*0350*/  FFMA R14, R7, R14, R14 ;
/*0360*/  FFMA R19, R8, R19, R19 ;
/*0370*/  FFMA R16, R9, R16, R16 ;
/*0380*/  FFMA R21, R10, R21, R21 ;
/*0390*/  FFMA R18, R11, R18, R18 ;
/*03a0*/  FFMA R17, R12, R17, R17 ;
/*03b0*/  FFMA R4, R13, R4, R4 ;
/*03c0*/  FFMA R15, R6, R15, R15 ;
/*03d0*/  FFMA R14, R7, R14, R14 ;
/*03e0*/  FFMA R19, R8, R19, R19 ;
/*03f0*/  FFMA R16, R9, R16, R16 ;
/*0400*/  FFMA R21, R10, R21, R21 ;
/*0410*/  FFMA R18, R11, R18, R18 ;
/*0420*/  FFMA R17, R12, R17, R17 ;
/*0430*/  FFMA R4, R13, R4, R4 ;
/*0440*/  FFMA R15, R6, R15, R15 ;
/*0450*/  FFMA R14, R7, R14, R14 ;
/*0460*/  FFMA R19, R8, R19, R19 ;
/*0470*/  FFMA R16, R9, R16, R16 ;
/*0480*/  FFMA R21, R10, R21, R21 ;
/*0490*/  FFMA R18, R11, R18, R18 ;
/*04a0*/  FFMA R17, R12, R17, R17 ;
/*04b0*/  FFMA R4, R13, R4, R4 ;
/*04c0*/  FFMA R15, R6, R15, R15 ;
/*04d0*/  FFMA R14, R7, R14, R14 ;
/*04e0*/  FFMA R19, R8, R19, R19 ;
/*04f0*/  FFMA R16, R9, R16, R16 ;
/*0500*/  FFMA R21, R10, R21, R21 ;
/*0510*/  FFMA R18, R11, R18, R18 ;
/*0520*/  FFMA R17, R12, R17, R17 ;
/*0530*/  FFMA R4, R13, R4, R4 ;
/*0540*/  FFMA R15, R6, R15, R15 ;
/*0550*/  FFMA R14, R7, R14, R14 ;
/*0560*/  FFMA R19, R8, R19, R19 ;
/*0570*/  FFMA R16, R9, R16, R16 ;
/*0580*/  FFMA R21, R10, R21, R21 ;
/*0590*/  FFMA R18, R11, R18, R18 ;
/*05a0*/  FFMA R17, R12, R17, R17 ;
/*05b0*/  FFMA R4, R13, R4, R4 ;
/*05c0*/  FFMA R15, R6, R15, R15 ;
/*05d0*/  FFMA R14, R7, R14, R14 ;
/*05e0*/  FFMA R19, R8, R19, R19 ;
/*05f0*/  FFMA R16, R9, R16, R16 ;
/*0600*/  FFMA R21, R10, R21, R21 ;
/*0610*/  FFMA R18, R11, R18, R18 ;
/*0620*/  FFMA R17, R12, R17, R17 ;
/*0630*/  FFMA R4, R13, R4, R4 ;
/*0640*/  FFMA R15, R6, R15, R15 ;
/*0650*/  FFMA R14, R7, R14, R14 ;
/*0660*/  FFMA R19, R8, R19, R19 ;
/*0670*/  FFMA R16, R9, R16, R16 ;
/*0680*/  FFMA R21, R10, R21, R21 ;
/*0690*/  FFMA R18, R11, R18, R18 ;
/*06a0*/  FFMA R17, R12, R17, R17 ;
/*06b0*/  FFMA R4, R13, R4, R4 ;
/*06c0*/  FFMA R15, R6, R15, R15 ;
/*06d0*/  FFMA R14, R7, R14, R14 ;
/*06e0*/  FFMA R19, R8, R19, R19 ;
/*06f0*/  FFMA R16, R9, R16, R16 ;
/*0700*/  FFMA R21, R10, R21, R21 ;
/*0710*/  FFMA R18, R11, R18, R18 ;
/*0720*/  FFMA R17, R12, R17, R17 ;
/*0730*/  FFMA R4, R13, R4, R4 ;
/*0740*/  FFMA R15, R6, R15, R15 ;
/*0750*/  FFMA R14, R7, R14, R14 ;
/*0760*/  FFMA R19, R8, R19, R19 ;
/*0770*/  FFMA R16, R9, R16, R16 ;
/*0780*/  FFMA R21, R10, R21, R21 ;
/*0790*/  FFMA R18, R11, R18, R18 ;
/*07a0*/  FFMA R17, R12, R17, R17 ;
/*07b0*/  FFMA R4, R13, R4, R4 ;
/*07c0*/  IADD3 R20, R20, 0x1, RZ ;
/*07d0*/  FFMA R15, R6, R15, R15 ;
/*07e0*/  FFMA R14, R7, R14, R14 ;
/*07f0*/  FFMA R19, R8, R19, R19 ;
/*0800*/  FFMA R16, R9, R16, R16 ;
/*0810*/  FFMA R21, R10, R21, R21 ;
/*0820*/  FFMA R18, R11, R18, R18 ;
/*0830*/  FFMA R17, R12, R17, R17 ;
/*0840*/  FFMA R4, R13, R4, R4 ;
/*0850*/  ISETP.NE.AND P1, PT, R20, 0x100, PT ;
/*0860*/  FFMA R15, R6, R15, R15 ;
/*0870*/  FFMA R14, R7, R14, R14 ;
/*0880*/  FFMA R19, R8, R19, R19 ;
/*0890*/  FFMA R16, R9, R16, R16 ;
/*08a0*/  FFMA R21, R10, R21, R21 ;
/*08b0*/  FFMA R18, R11, R18, R18 ;
/*08c0*/  FFMA R17, R12, R17, R17 ;
/*08d0*/  FFMA R4, R13, R4, R4 ;
/*08e0*/  FFMA R15, R6, R15, R15 ;
/*08f0*/  FFMA R14, R7, R14, R14 ;
/*0900*/  FFMA R19, R8, R19, R19 ;
/*0910*/  FFMA R16, R9, R16, R16 ;
/*0920*/  FFMA R21, R10, R21, R21 ;
/*0930*/  FFMA R18, R11, R18, R18 ;
/*0940*/  FFMA R17, R12, R17, R17 ;
/*0950*/  FFMA R4, R13, R4, R4 ;
/*0960*/  FFMA R15, R6, R15, R15 ;
/*0970*/  FFMA R14, R7, R14, R14 ;
/*0980*/  FFMA R19, R8, R19, R19 ;
/*0990*/  FFMA R16, R9, R16, R16 ;
/*09a0*/  FFMA R21, R10, R21, R21 ;
/*09b0*/  FFMA R18, R11, R18, R18 ;
/*09c0*/  FFMA R17, R12, R17, R17 ;
/*09d0*/  FFMA R4, R13, R4, R4 ;
/*09e0*/  FFMA R15, R6, R15, R15 ;
/*09f0*/  FFMA R14, R7, R14, R14 ;
/*0a00*/  FFMA R19, R8, R19, R19 ;
/*0a10*/  FFMA R16, R9, R16, R16 ;
/*0a20*/  FFMA R21, R10, R21, R21 ;
/*0a30*/  FFMA R18, R11, R18, R18 ;
/*0a40*/  FFMA R17, R12, R17, R17 ;
/*0a50*/  FFMA R4, R13, R4, R4 ;
/*0a60*/  @P1 BRA 0x240 ;
```

### register file bank conflict -- three registers, one per position

```
kernel              rf_bank_three_registers
mechanism           the two banks of the register file have one read port each, so the source operands of one instruction that fall in the same bank are read one after another and the instruction stream is spaced by the busiest bank
owning spec         spec-04 section 7
measured            cycles per FFMA issued by one warp with no dependence and no operand reuse = 1.478, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per FFMA issued by one warp with no dependence and no operand reuse = 2 [sass-derived]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            48427.0000 cycles over 32768 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              154 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  IADD3 R9, R6.reuse, 0x8, RZ ;
/*0160*/  IADD3 R8, R6.reuse, -0x1, RZ ;
/*0170*/  IADD3 R11, R6.reuse, 0x9, RZ ;
/*0180*/  IADD3 R10, R6.reuse, -0x2, RZ ;
/*0190*/  IADD3 R13, R6.reuse, 0xa, RZ ;
/*01a0*/  IADD3 R12, R6, -0x3, RZ ;
/*01b0*/  IADD3 R15, R6.reuse, 0xb, RZ ;
/*01c0*/  IADD3 R14, R6.reuse, -0x4, RZ ;
/*01d0*/  IADD3 R17, R6.reuse, 0xc, RZ ;
/*01e0*/  IADD3 R16, R6.reuse, -0x5, RZ ;
/*01f0*/  IADD3 R19, R6.reuse, 0xd, RZ ;
/*0200*/  IADD3 R18, R6, -0x6, RZ ;
/*0210*/  IADD3 R21, R6.reuse, 0xe, RZ ;
/*0220*/  IADD3 R23, R6.reuse, -0x7, RZ ;
/*0230*/  IADD3 R20, R6, 0xf, RZ ;
/*0240*/  MOV R28, RZ ;
/*0250*/  MOV R29, R22.reuse ;
/*0260*/  MOV R27, R22 ;
/*0270*/  MOV R26, R22.reuse ;
/*0280*/  MOV R25, R22.reuse ;
/*0290*/  MOV R24, R22.reuse ;
/*02a0*/  MOV R7, R22.reuse ;
/*02b0*/  MOV R4, R22 ;
/*02c0*/  FFMA R22, R6, R22, R9 ;
/*02d0*/  FFMA R29, R8, R29, R11 ;
/*02e0*/  FFMA R27, R10, R27, R13 ;
/*02f0*/  FFMA R26, R12, R26, R15 ;
/*0300*/  FFMA R25, R14, R25, R17 ;
/*0310*/  FFMA R24, R16, R24, R19 ;
/*0320*/  FFMA R7, R18, R7, R21 ;
/*0330*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*0340*/  FFMA R22, R6, R22, R9 ;
/*0350*/  FFMA R29, R8, R29, R11 ;
/*0360*/  FFMA R27, R10, R27, R13 ;
/*0370*/  FFMA R26, R12, R26, R15 ;
/*0380*/  FFMA R25, R14, R25, R17 ;
/*0390*/  FFMA R24, R16, R24, R19 ;
/*03a0*/  FFMA R7, R18, R7, R21 ;
/*03b0*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*03c0*/  FFMA R22, R6, R22, R9 ;
/*03d0*/  FFMA R29, R8, R29, R11 ;
/*03e0*/  FFMA R27, R10, R27, R13 ;
/*03f0*/  FFMA R26, R12, R26, R15 ;
/*0400*/  FFMA R25, R14, R25, R17 ;
/*0410*/  FFMA R24, R16, R24, R19 ;
/*0420*/  FFMA R7, R18, R7, R21 ;
/*0430*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*0440*/  FFMA R22, R6, R22, R9 ;
/*0450*/  FFMA R29, R8, R29, R11 ;
/*0460*/  FFMA R27, R10, R27, R13 ;
/*0470*/  FFMA R26, R12, R26, R15 ;
/*0480*/  FFMA R25, R14, R25, R17 ;
/*0490*/  FFMA R24, R16, R24, R19 ;
/*04a0*/  FFMA R7, R18, R7, R21 ;
/*04b0*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*04c0*/  FFMA R22, R6, R22, R9 ;
/*04d0*/  FFMA R29, R8, R29, R11 ;
/*04e0*/  FFMA R27, R10, R27, R13 ;
/*04f0*/  FFMA R26, R12, R26, R15 ;
/*0500*/  FFMA R25, R14, R25, R17 ;
/*0510*/  FFMA R24, R16, R24, R19 ;
/*0520*/  FFMA R7, R18, R7, R21 ;
/*0530*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*0540*/  FFMA R22, R6, R22, R9 ;
/*0550*/  FFMA R29, R8, R29, R11 ;
/*0560*/  FFMA R27, R10, R27, R13 ;
/*0570*/  FFMA R26, R12, R26, R15 ;
/*0580*/  FFMA R25, R14, R25, R17 ;
/*0590*/  FFMA R24, R16, R24, R19 ;
/*05a0*/  FFMA R7, R18, R7, R21 ;
/*05b0*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*05c0*/  FFMA R22, R6, R22, R9 ;
/*05d0*/  FFMA R29, R8, R29, R11 ;
/*05e0*/  FFMA R27, R10, R27, R13 ;
/*05f0*/  FFMA R26, R12, R26, R15 ;
/*0600*/  FFMA R25, R14, R25, R17 ;
/*0610*/  FFMA R24, R16, R24, R19 ;
/*0620*/  FFMA R7, R18, R7, R21 ;
/*0630*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*0640*/  FFMA R22, R6, R22, R9 ;
/*0650*/  FFMA R29, R8, R29, R11 ;
/*0660*/  FFMA R27, R10, R27, R13 ;
/*0670*/  FFMA R26, R12, R26, R15 ;
/*0680*/  FFMA R25, R14, R25, R17 ;
/*0690*/  FFMA R24, R16, R24, R19 ;
/*06a0*/  FFMA R7, R18, R7, R21 ;
/*06b0*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*06c0*/  FFMA R22, R6, R22, R9 ;
/*06d0*/  FFMA R29, R8, R29, R11 ;
/*06e0*/  FFMA R27, R10, R27, R13 ;
/*06f0*/  FFMA R26, R12, R26, R15 ;
/*0700*/  FFMA R25, R14, R25, R17 ;
/*0710*/  FFMA R24, R16, R24, R19 ;
/*0720*/  FFMA R7, R18, R7, R21 ;
/*0730*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*0740*/  FFMA R22, R6, R22, R9 ;
/*0750*/  FFMA R29, R8, R29, R11 ;
/*0760*/  FFMA R27, R10, R27, R13 ;
/*0770*/  FFMA R26, R12, R26, R15 ;
/*0780*/  FFMA R25, R14, R25, R17 ;
/*0790*/  FFMA R24, R16, R24, R19 ;
/*07a0*/  FFMA R7, R18, R7, R21 ;
/*07b0*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*07c0*/  FFMA R22, R6, R22, R9 ;
/*07d0*/  FFMA R29, R8, R29, R11 ;
/*07e0*/  FFMA R27, R10, R27, R13 ;
/*07f0*/  FFMA R26, R12, R26, R15 ;
/*0800*/  FFMA R25, R14, R25, R17 ;
/*0810*/  FFMA R24, R16, R24, R19 ;
/*0820*/  FFMA R7, R18, R7, R21 ;
/*0830*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*0840*/  IADD3 R28, R28, 0x1, RZ ;
/*0850*/  FFMA R22, R6, R22, R9 ;
/*0860*/  FFMA R29, R8, R29, R11 ;
/*0870*/  FFMA R27, R10, R27, R13 ;
/*0880*/  FFMA R26, R12, R26, R15 ;
/*0890*/  FFMA R25, R14, R25, R17 ;
/*08a0*/  FFMA R24, R16, R24, R19 ;
/*08b0*/  FFMA R7, R18, R7, R21 ;
/*08c0*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*08d0*/  ISETP.NE.AND P1, PT, R28, 0x100, PT ;
/*08e0*/  FFMA R22, R6, R22, R9 ;
/*08f0*/  FFMA R29, R8, R29, R11 ;
/*0900*/  FFMA R27, R10, R27, R13 ;
/*0910*/  FFMA R26, R12, R26, R15 ;
/*0920*/  FFMA R25, R14, R25, R17 ;
/*0930*/  FFMA R24, R16, R24, R19 ;
/*0940*/  FFMA R7, R18, R7, R21 ;
/*0950*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*0960*/  FFMA R22, R6, R22, R9 ;
/*0970*/  FFMA R29, R8, R29, R11 ;
/*0980*/  FFMA R27, R10, R27, R13 ;
/*0990*/  FFMA R26, R12, R26, R15 ;
/*09a0*/  FFMA R25, R14, R25, R17 ;
/*09b0*/  FFMA R24, R16, R24, R19 ;
/*09c0*/  FFMA R7, R18, R7, R21 ;
/*09d0*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*09e0*/  FFMA R22, R6, R22, R9 ;
/*09f0*/  FFMA R29, R8, R29, R11 ;
/*0a00*/  FFMA R27, R10, R27, R13 ;
/*0a10*/  FFMA R26, R12, R26, R15 ;
/*0a20*/  FFMA R25, R14, R25, R17 ;
/*0a30*/  FFMA R24, R16, R24, R19 ;
/*0a40*/  FFMA R7, R18, R7, R21 ;
/*0a50*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*0a60*/  FFMA R22, R6, R22, R9 ;
/*0a70*/  FFMA R29, R8, R29, R11 ;
/*0a80*/  FFMA R27, R10, R27, R13 ;
/*0a90*/  FFMA R26, R12, R26, R15 ;
/*0aa0*/  FFMA R25, R14, R25, R17 ;
/*0ab0*/  FFMA R24, R16, R24, R19 ;
/*0ac0*/  FFMA R7, R18, R7, R21 ;
/*0ad0*/  FFMA R4, R23, R4, R20 ;
/*0ae0*/  @P1 BRA 0x2c0 ;
```

### register file cache -- same multiplier and addend registers each instruction

```
kernel              rf_cache_repeated
mechanism           the operand reuse structure in front of the banks holds the previous read of each bank and operand position, so a source the compiler flagged as reused is delivered without a port cycle and only the operands it does not cover reach the file
owning spec         spec-04 section 7
measured            cycles per FFMA issued by one warp with no dependence, by operand adjacency = 1.102, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per FFMA issued by one warp with no dependence, by operand adjacency = 1.11 [ada-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            36110.0000 cycles over 32768 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              140 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  IADD3 R8, R5, 0x8, RZ ;
/*0160*/  MOV R12, RZ ;
/*0170*/  MOV R7, R10.reuse ;
/*0180*/  MOV R11, R10.reuse ;
/*0190*/  MOV R13, R10.reuse ;
/*01a0*/  MOV R15, R10 ;
/*01b0*/  MOV R17, R10.reuse ;
/*01c0*/  MOV R19, R10.reuse ;
/*01d0*/  MOV R6, R10 ;
/*01e0*/  FFMA R9, R5.reuse, R10, R8.reuse ;
/*01f0*/  FFMA R7, R5.reuse, R7, R8.reuse ;
/*0200*/  FFMA R11, R5.reuse, R11, R8.reuse ;
/*0210*/  FFMA R13, R5.reuse, R13, R8.reuse ;
/*0220*/  FFMA R15, R5.reuse, R15, R8.reuse ;
/*0230*/  FFMA R17, R5.reuse, R17, R8.reuse ;
/*0240*/  FFMA R19, R5.reuse, R19, R8.reuse ;
/*0250*/  FFMA R21, R5.reuse, R6, R8.reuse ;
/*0260*/  FFMA R9, R5.reuse, R9, R8.reuse ;
/*0270*/  FFMA R7, R5.reuse, R7, R8.reuse ;
/*0280*/  FFMA R11, R5.reuse, R11, R8.reuse ;
/*0290*/  FFMA R13, R5.reuse, R13, R8.reuse ;
/*02a0*/  FFMA R15, R5.reuse, R15, R8.reuse ;
/*02b0*/  FFMA R17, R5.reuse, R17, R8.reuse ;
/*02c0*/  FFMA R19, R5.reuse, R19, R8.reuse ;
/*02d0*/  FFMA R21, R5.reuse, R21, R8.reuse ;
/*02e0*/  FFMA R9, R5.reuse, R9, R8.reuse ;
/*02f0*/  FFMA R7, R5.reuse, R7, R8.reuse ;
/*0300*/  FFMA R11, R5.reuse, R11, R8.reuse ;
/*0310*/  FFMA R13, R5.reuse, R13, R8.reuse ;
/*0320*/  FFMA R15, R5.reuse, R15, R8.reuse ;
/*0330*/  FFMA R17, R5.reuse, R17, R8.reuse ;
/*0340*/  FFMA R19, R5.reuse, R19, R8.reuse ;
/*0350*/  FFMA R21, R5.reuse, R21, R8.reuse ;
/*0360*/  FFMA R9, R5.reuse, R9, R8.reuse ;
/*0370*/  FFMA R7, R5.reuse, R7, R8.reuse ;
/*0380*/  FFMA R11, R5.reuse, R11, R8.reuse ;
/*0390*/  FFMA R13, R5.reuse, R13, R8.reuse ;
/*03a0*/  FFMA R15, R5.reuse, R15, R8.reuse ;
/*03b0*/  FFMA R17, R5.reuse, R17, R8.reuse ;
/*03c0*/  FFMA R19, R5.reuse, R19, R8.reuse ;
/*03d0*/  FFMA R21, R5.reuse, R21, R8.reuse ;
/*03e0*/  FFMA R9, R5.reuse, R9, R8.reuse ;
/*03f0*/  FFMA R7, R5.reuse, R7, R8.reuse ;
/*0400*/  FFMA R11, R5.reuse, R11, R8.reuse ;
/*0410*/  FFMA R13, R5.reuse, R13, R8.reuse ;
/*0420*/  FFMA R15, R5.reuse, R15, R8.reuse ;
/*0430*/  FFMA R17, R5.reuse, R17, R8.reuse ;
/*0440*/  FFMA R19, R5.reuse, R19, R8.reuse ;
/*0450*/  FFMA R21, R5.reuse, R21, R8.reuse ;
/*0460*/  FFMA R9, R5.reuse, R9, R8.reuse ;
/*0470*/  FFMA R7, R5.reuse, R7, R8.reuse ;
/*0480*/  FFMA R11, R5.reuse, R11, R8.reuse ;
/*0490*/  FFMA R13, R5.reuse, R13, R8.reuse ;
/*04a0*/  FFMA R15, R5.reuse, R15, R8.reuse ;
/*04b0*/  FFMA R17, R5.reuse, R17, R8.reuse ;
/*04c0*/  FFMA R19, R5.reuse, R19, R8.reuse ;
/*04d0*/  FFMA R21, R5.reuse, R21, R8.reuse ;
/*04e0*/  FFMA R9, R5.reuse, R9, R8.reuse ;
/*04f0*/  FFMA R7, R5.reuse, R7, R8.reuse ;
/*0500*/  FFMA R11, R5.reuse, R11, R8.reuse ;
/*0510*/  FFMA R13, R5.reuse, R13, R8.reuse ;
/*0520*/  FFMA R15, R5.reuse, R15, R8.reuse ;
/*0530*/  FFMA R17, R5.reuse, R17, R8.reuse ;
/*0540*/  FFMA R19, R5.reuse, R19, R8.reuse ;
/*0550*/  FFMA R21, R5.reuse, R21, R8.reuse ;
/*0560*/  FFMA R9, R5.reuse, R9, R8.reuse ;
/*0570*/  FFMA R7, R5.reuse, R7, R8.reuse ;
/*0580*/  FFMA R11, R5.reuse, R11, R8.reuse ;
/*0590*/  FFMA R13, R5.reuse, R13, R8.reuse ;
/*05a0*/  FFMA R15, R5.reuse, R15, R8.reuse ;
/*05b0*/  FFMA R17, R5.reuse, R17, R8.reuse ;
/*05c0*/  FFMA R19, R5.reuse, R19, R8.reuse ;
/*05d0*/  FFMA R21, R5.reuse, R21, R8.reuse ;
/*05e0*/  FFMA R9, R5.reuse, R9, R8.reuse ;
/*05f0*/  FFMA R7, R5.reuse, R7, R8.reuse ;
/*0600*/  FFMA R11, R5.reuse, R11, R8.reuse ;
/*0610*/  FFMA R13, R5.reuse, R13, R8.reuse ;
/*0620*/  FFMA R15, R5.reuse, R15, R8.reuse ;
/*0630*/  FFMA R17, R5.reuse, R17, R8.reuse ;
/*0640*/  FFMA R19, R5.reuse, R19, R8.reuse ;
/*0650*/  FFMA R21, R5.reuse, R21, R8.reuse ;
/*0660*/  FFMA R9, R5.reuse, R9, R8.reuse ;
/*0670*/  FFMA R7, R5.reuse, R7, R8.reuse ;
/*0680*/  FFMA R11, R5.reuse, R11, R8.reuse ;
/*0690*/  FFMA R13, R5.reuse, R13, R8.reuse ;
/*06a0*/  FFMA R15, R5.reuse, R15, R8.reuse ;
/*06b0*/  FFMA R17, R5.reuse, R17, R8.reuse ;
/*06c0*/  FFMA R19, R5.reuse, R19, R8.reuse ;
/*06d0*/  FFMA R21, R5.reuse, R21, R8.reuse ;
/*06e0*/  FFMA R9, R5.reuse, R9, R8.reuse ;
/*06f0*/  FFMA R7, R5.reuse, R7, R8.reuse ;
/*0700*/  FFMA R11, R5.reuse, R11, R8.reuse ;
/*0710*/  FFMA R13, R5.reuse, R13, R8.reuse ;
/*0720*/  FFMA R15, R5.reuse, R15, R8.reuse ;
/*0730*/  FFMA R17, R5.reuse, R17, R8.reuse ;
/*0740*/  FFMA R19, R5.reuse, R19, R8.reuse ;
/*0750*/  FFMA R21, R5.reuse, R21, R8.reuse ;
/*0760*/  IADD3 R12, R12, 0x1, RZ ;
/*0770*/  FFMA R9, R5.reuse, R9, R8.reuse ;
/*0780*/  FFMA R7, R5.reuse, R7, R8.reuse ;
/*0790*/  FFMA R11, R5.reuse, R11, R8.reuse ;
/*07a0*/  FFMA R13, R5.reuse, R13, R8.reuse ;
/*07b0*/  FFMA R15, R5.reuse, R15, R8.reuse ;
/*07c0*/  FFMA R17, R5.reuse, R17, R8.reuse ;
/*07d0*/  FFMA R19, R5.reuse, R19, R8.reuse ;
/*07e0*/  FFMA R21, R5.reuse, R21, R8.reuse ;
/*07f0*/  ISETP.NE.AND P1, PT, R12, 0x100, PT ;
/*0800*/  FFMA R9, R5.reuse, R9, R8.reuse ;
/*0810*/  FFMA R7, R5.reuse, R7, R8.reuse ;
/*0820*/  FFMA R11, R5.reuse, R11, R8.reuse ;
/*0830*/  FFMA R13, R5.reuse, R13, R8.reuse ;
/*0840*/  FFMA R15, R5.reuse, R15, R8.reuse ;
/*0850*/  FFMA R17, R5.reuse, R17, R8.reuse ;
/*0860*/  FFMA R19, R5.reuse, R19, R8.reuse ;
/*0870*/  FFMA R21, R5.reuse, R21, R8.reuse ;
/*0880*/  FFMA R9, R5.reuse, R9, R8.reuse ;
/*0890*/  FFMA R7, R5.reuse, R7, R8.reuse ;
/*08a0*/  FFMA R11, R5.reuse, R11, R8.reuse ;
/*08b0*/  FFMA R13, R5.reuse, R13, R8.reuse ;
/*08c0*/  FFMA R15, R5.reuse, R15, R8.reuse ;
/*08d0*/  FFMA R17, R5.reuse, R17, R8.reuse ;
/*08e0*/  FFMA R19, R5.reuse, R19, R8.reuse ;
/*08f0*/  FFMA R21, R5.reuse, R21, R8.reuse ;
/*0900*/  FFMA R9, R5.reuse, R9, R8.reuse ;
/*0910*/  FFMA R7, R5.reuse, R7, R8.reuse ;
/*0920*/  FFMA R11, R5.reuse, R11, R8.reuse ;
/*0930*/  FFMA R13, R5.reuse, R13, R8.reuse ;
/*0940*/  FFMA R15, R5.reuse, R15, R8.reuse ;
/*0950*/  FFMA R17, R5.reuse, R17, R8.reuse ;
/*0960*/  FFMA R19, R5.reuse, R19, R8.reuse ;
/*0970*/  FFMA R21, R5.reuse, R21, R8.reuse ;
/*0980*/  FFMA R10, R5.reuse, R9, R8.reuse ;
/*0990*/  FFMA R7, R5.reuse, R7, R8.reuse ;
/*09a0*/  FFMA R11, R5.reuse, R11, R8.reuse ;
/*09b0*/  FFMA R13, R5.reuse, R13, R8.reuse ;
/*09c0*/  FFMA R15, R5.reuse, R15, R8.reuse ;
/*09d0*/  FFMA R17, R5.reuse, R17, R8.reuse ;
/*09e0*/  FFMA R19, R5.reuse, R19, R8.reuse ;
/*09f0*/  FFMA R6, R5, R21, R8 ;
/*0a00*/  @P1 BRA 0x1e0 ;
```

### register file cache -- a multiplier and an addend per chain, no reuse possible

```
kernel              rf_cache_rotated
mechanism           the operand reuse structure in front of the banks holds the previous read of each bank and operand position, so a source the compiler flagged as reused is delivered without a port cycle and only the operands it does not cover reach the file
owning spec         spec-04 section 7
measured            cycles per FFMA issued by one warp with no dependence, by operand adjacency = 1.478, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per FFMA issued by one warp with no dependence, by operand adjacency = 2 [sass-derived]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            48427.0000 cycles over 32768 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              154 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  IADD3 R9, R6.reuse, 0x8, RZ ;
/*0160*/  IADD3 R8, R6.reuse, -0x1, RZ ;
/*0170*/  IADD3 R11, R6.reuse, 0x9, RZ ;
/*0180*/  IADD3 R10, R6.reuse, -0x2, RZ ;
/*0190*/  IADD3 R13, R6.reuse, 0xa, RZ ;
/*01a0*/  IADD3 R12, R6, -0x3, RZ ;
/*01b0*/  IADD3 R15, R6.reuse, 0xb, RZ ;
/*01c0*/  IADD3 R14, R6.reuse, -0x4, RZ ;
/*01d0*/  IADD3 R17, R6.reuse, 0xc, RZ ;
/*01e0*/  IADD3 R16, R6.reuse, -0x5, RZ ;
/*01f0*/  IADD3 R19, R6.reuse, 0xd, RZ ;
/*0200*/  IADD3 R18, R6, -0x6, RZ ;
/*0210*/  IADD3 R21, R6.reuse, 0xe, RZ ;
/*0220*/  IADD3 R23, R6.reuse, -0x7, RZ ;
/*0230*/  IADD3 R20, R6, 0xf, RZ ;
/*0240*/  MOV R28, RZ ;
/*0250*/  MOV R29, R22.reuse ;
/*0260*/  MOV R27, R22 ;
/*0270*/  MOV R26, R22.reuse ;
/*0280*/  MOV R25, R22.reuse ;
/*0290*/  MOV R24, R22.reuse ;
/*02a0*/  MOV R7, R22.reuse ;
/*02b0*/  MOV R4, R22 ;
/*02c0*/  FFMA R22, R6, R22, R9 ;
/*02d0*/  FFMA R29, R8, R29, R11 ;
/*02e0*/  FFMA R27, R10, R27, R13 ;
/*02f0*/  FFMA R26, R12, R26, R15 ;
/*0300*/  FFMA R25, R14, R25, R17 ;
/*0310*/  FFMA R24, R16, R24, R19 ;
/*0320*/  FFMA R7, R18, R7, R21 ;
/*0330*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*0340*/  FFMA R22, R6, R22, R9 ;
/*0350*/  FFMA R29, R8, R29, R11 ;
/*0360*/  FFMA R27, R10, R27, R13 ;
/*0370*/  FFMA R26, R12, R26, R15 ;
/*0380*/  FFMA R25, R14, R25, R17 ;
/*0390*/  FFMA R24, R16, R24, R19 ;
/*03a0*/  FFMA R7, R18, R7, R21 ;
/*03b0*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*03c0*/  FFMA R22, R6, R22, R9 ;
/*03d0*/  FFMA R29, R8, R29, R11 ;
/*03e0*/  FFMA R27, R10, R27, R13 ;
/*03f0*/  FFMA R26, R12, R26, R15 ;
/*0400*/  FFMA R25, R14, R25, R17 ;
/*0410*/  FFMA R24, R16, R24, R19 ;
/*0420*/  FFMA R7, R18, R7, R21 ;
/*0430*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*0440*/  FFMA R22, R6, R22, R9 ;
/*0450*/  FFMA R29, R8, R29, R11 ;
/*0460*/  FFMA R27, R10, R27, R13 ;
/*0470*/  FFMA R26, R12, R26, R15 ;
/*0480*/  FFMA R25, R14, R25, R17 ;
/*0490*/  FFMA R24, R16, R24, R19 ;
/*04a0*/  FFMA R7, R18, R7, R21 ;
/*04b0*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*04c0*/  FFMA R22, R6, R22, R9 ;
/*04d0*/  FFMA R29, R8, R29, R11 ;
/*04e0*/  FFMA R27, R10, R27, R13 ;
/*04f0*/  FFMA R26, R12, R26, R15 ;
/*0500*/  FFMA R25, R14, R25, R17 ;
/*0510*/  FFMA R24, R16, R24, R19 ;
/*0520*/  FFMA R7, R18, R7, R21 ;
/*0530*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*0540*/  FFMA R22, R6, R22, R9 ;
/*0550*/  FFMA R29, R8, R29, R11 ;
/*0560*/  FFMA R27, R10, R27, R13 ;
/*0570*/  FFMA R26, R12, R26, R15 ;
/*0580*/  FFMA R25, R14, R25, R17 ;
/*0590*/  FFMA R24, R16, R24, R19 ;
/*05a0*/  FFMA R7, R18, R7, R21 ;
/*05b0*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*05c0*/  FFMA R22, R6, R22, R9 ;
/*05d0*/  FFMA R29, R8, R29, R11 ;
/*05e0*/  FFMA R27, R10, R27, R13 ;
/*05f0*/  FFMA R26, R12, R26, R15 ;
/*0600*/  FFMA R25, R14, R25, R17 ;
/*0610*/  FFMA R24, R16, R24, R19 ;
/*0620*/  FFMA R7, R18, R7, R21 ;
/*0630*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*0640*/  FFMA R22, R6, R22, R9 ;
/*0650*/  FFMA R29, R8, R29, R11 ;
/*0660*/  FFMA R27, R10, R27, R13 ;
/*0670*/  FFMA R26, R12, R26, R15 ;
/*0680*/  FFMA R25, R14, R25, R17 ;
/*0690*/  FFMA R24, R16, R24, R19 ;
/*06a0*/  FFMA R7, R18, R7, R21 ;
/*06b0*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*06c0*/  FFMA R22, R6, R22, R9 ;
/*06d0*/  FFMA R29, R8, R29, R11 ;
/*06e0*/  FFMA R27, R10, R27, R13 ;
/*06f0*/  FFMA R26, R12, R26, R15 ;
/*0700*/  FFMA R25, R14, R25, R17 ;
/*0710*/  FFMA R24, R16, R24, R19 ;
/*0720*/  FFMA R7, R18, R7, R21 ;
/*0730*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*0740*/  FFMA R22, R6, R22, R9 ;
/*0750*/  FFMA R29, R8, R29, R11 ;
/*0760*/  FFMA R27, R10, R27, R13 ;
/*0770*/  FFMA R26, R12, R26, R15 ;
/*0780*/  FFMA R25, R14, R25, R17 ;
/*0790*/  FFMA R24, R16, R24, R19 ;
/*07a0*/  FFMA R7, R18, R7, R21 ;
/*07b0*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*07c0*/  FFMA R22, R6, R22, R9 ;
/*07d0*/  FFMA R29, R8, R29, R11 ;
/*07e0*/  FFMA R27, R10, R27, R13 ;
/*07f0*/  FFMA R26, R12, R26, R15 ;
/*0800*/  FFMA R25, R14, R25, R17 ;
/*0810*/  FFMA R24, R16, R24, R19 ;
/*0820*/  FFMA R7, R18, R7, R21 ;
/*0830*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*0840*/  IADD3 R28, R28, 0x1, RZ ;
/*0850*/  FFMA R22, R6, R22, R9 ;
/*0860*/  FFMA R29, R8, R29, R11 ;
/*0870*/  FFMA R27, R10, R27, R13 ;
/*0880*/  FFMA R26, R12, R26, R15 ;
/*0890*/  FFMA R25, R14, R25, R17 ;
/*08a0*/  FFMA R24, R16, R24, R19 ;
/*08b0*/  FFMA R7, R18, R7, R21 ;
/*08c0*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*08d0*/  ISETP.NE.AND P1, PT, R28, 0x100, PT ;
/*08e0*/  FFMA R22, R6, R22, R9 ;
/*08f0*/  FFMA R29, R8, R29, R11 ;
/*0900*/  FFMA R27, R10, R27, R13 ;
/*0910*/  FFMA R26, R12, R26, R15 ;
/*0920*/  FFMA R25, R14, R25, R17 ;
/*0930*/  FFMA R24, R16, R24, R19 ;
/*0940*/  FFMA R7, R18, R7, R21 ;
/*0950*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*0960*/  FFMA R22, R6, R22, R9 ;
/*0970*/  FFMA R29, R8, R29, R11 ;
/*0980*/  FFMA R27, R10, R27, R13 ;
/*0990*/  FFMA R26, R12, R26, R15 ;
/*09a0*/  FFMA R25, R14, R25, R17 ;
/*09b0*/  FFMA R24, R16, R24, R19 ;
/*09c0*/  FFMA R7, R18, R7, R21 ;
/*09d0*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*09e0*/  FFMA R22, R6, R22, R9 ;
/*09f0*/  FFMA R29, R8, R29, R11 ;
/*0a00*/  FFMA R27, R10, R27, R13 ;
/*0a10*/  FFMA R26, R12, R26, R15 ;
/*0a20*/  FFMA R25, R14, R25, R17 ;
/*0a30*/  FFMA R24, R16, R24, R19 ;
/*0a40*/  FFMA R7, R18, R7, R21 ;
/*0a50*/  FFMA R4, R23.reuse, R4, R20.reuse ;
/*0a60*/  FFMA R22, R6, R22, R9 ;
/*0a70*/  FFMA R29, R8, R29, R11 ;
/*0a80*/  FFMA R27, R10, R27, R13 ;
/*0a90*/  FFMA R26, R12, R26, R15 ;
/*0aa0*/  FFMA R25, R14, R25, R17 ;
/*0ab0*/  FFMA R24, R16, R24, R19 ;
/*0ac0*/  FFMA R7, R18, R7, R21 ;
/*0ad0*/  FFMA R4, R23, R4, R20 ;
/*0ae0*/  @P1 BRA 0x2c0 ;
```

### shared memory bank conflict -- stride 1 word, conflict free

```
kernel              shared_bank_conflict_way01
mechanism           shared memory is 32 banks of 4 bytes and a warp's access serialises into as many phases as the largest group of lanes landing in one bank, so the cost of one load is the conflict degree once it exceeds the sub-core's own issue period
owning spec         spec-05 section 6
measured            cycles per shared-memory load issued by one warp = 4.330, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per shared-memory load issued by one warp = 4 [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            70948.0000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              84 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*01f0*/  SHF.L.U32 R7, R5, 0x2, RZ ;
/*0200*/  IMAD.MOV.U32 R6, RZ, RZ, RZ ;
/*0210*/  IADD3 R16, R7.reuse, 0x7000, RZ ;
/*0220*/  IADD3 R17, R7.reuse, 0x6000, RZ ;
/*0230*/  IADD3 R18, R7.reuse, 0x5000, RZ ;
/*0240*/  IADD3 R19, R7.reuse, 0x4000, RZ ;
/*0250*/  IADD3 R20, R7.reuse, 0x3000, RZ ;
/*0260*/  IADD3 R21, R7, 0x2000, RZ ;
/*0270*/  IADD3 R22, R7.reuse, 0x1000, RZ ;
/*0280*/  LOP3.LUT R7, R7, 0x7ffc, RZ, 0xc0, !PT ;
/*0290*/  LOP3.LUT R16, R16, 0x7ffc, RZ, 0xc0, !PT ;
/*02a0*/  LOP3.LUT R17, R17, 0x7ffc, RZ, 0xc0, !PT ;
/*02b0*/  LOP3.LUT R18, R18, 0x7ffc, RZ, 0xc0, !PT ;
/*02c0*/  LOP3.LUT R19, R19, 0x7ffc, RZ, 0xc0, !PT ;
/*02d0*/  LOP3.LUT R20, R20, 0x7ffc, RZ, 0xc0, !PT ;
/*02e0*/  LOP3.LUT R21, R21, 0x7ffc, RZ, 0xc0, !PT ;
/*02f0*/  LOP3.LUT R22, R22, 0x7ffc, RZ, 0xc0, !PT ;
/*0300*/  LDS R4, [R7] ;
/*0310*/  IADD3 R6, R6, 0x1, RZ ;
/*0320*/  LDS R8, [R22] ;
/*0330*/  ISETP.NE.AND P1, PT, R6, 0x100, PT ;
/*0340*/  LDS R9, [R21] ;
/*0350*/  LDS R10, [R20] ;
/*0360*/  LDS R11, [R19] ;
/*0370*/  LDS R12, [R18] ;
/*0380*/  LDS R13, [R17] ;
/*0390*/  LDS R14, [R16] ;
/*03a0*/  LDS R15, [R7] ;
/*03b0*/  LDS R24, [R22] ;
/*03c0*/  LDS R25, [R21] ;
/*03d0*/  LDS R26, [R20] ;
/*03e0*/  LDS R27, [R19] ;
/*03f0*/  LDS R28, [R18] ;
/*0400*/  LDS R29, [R17] ;
/*0410*/  LDS R30, [R16] ;
/*0420*/  LDS R31, [R7] ;
/*0430*/  LDS R32, [R22] ;
/*0440*/  LDS R33, [R21] ;
/*0450*/  LDS R34, [R20] ;
/*0460*/  LDS R35, [R19] ;
/*0470*/  LDS R36, [R18] ;
/*0480*/  LDS R37, [R17] ;
/*0490*/  LDS R4, [R16] ;
/*04a0*/  LDS R23, [R7] ;
/*04b0*/  LDS R30, [R22] ;
/*04c0*/  LDS R31, [R21] ;
/*04d0*/  LDS R32, [R20] ;
/*04e0*/  LDS R33, [R19] ;
/*04f0*/  LDS R34, [R18] ;
/*0500*/  LDS R35, [R17] ;
/*0510*/  LDS R36, [R16] ;
/*0520*/  LDS R37, [R7] ;
/*0530*/  LDS R8, [R22] ;
/*0540*/  LDS R9, [R21] ;
/*0550*/  LDS R10, [R20] ;
/*0560*/  LDS R11, [R19] ;
/*0570*/  LDS R12, [R18] ;
/*0580*/  LDS R13, [R17] ;
/*0590*/  LDS R14, [R16] ;
/*05a0*/  LDS R4, [R7] ;
/*05b0*/  LDS R8, [R22] ;
/*05c0*/  LDS R9, [R21] ;
/*05d0*/  LDS R10, [R20] ;
/*05e0*/  LDS R11, [R19] ;
/*05f0*/  LDS R12, [R18] ;
/*0600*/  LDS R13, [R17] ;
/*0610*/  LDS R14, [R16] ;
/*0620*/  LDS R23, [R7] ;
/*0630*/  LDS R24, [R22] ;
/*0640*/  LDS R25, [R21] ;
/*0650*/  LDS R26, [R20] ;
/*0660*/  LDS R27, [R19] ;
/*0670*/  LDS R28, [R18] ;
/*0680*/  LDS R29, [R17] ;
/*0690*/  LDS R15, [R16] ;
/*06a0*/  LDS R14, [R7] ;
/*06b0*/  LDS R13, [R22] ;
/*06c0*/  LDS R12, [R21] ;
/*06d0*/  LDS R11, [R20] ;
/*06e0*/  LDS R10, [R19] ;
/*06f0*/  LDS R9, [R18] ;
/*0700*/  LDS R8, [R17] ;
/*0710*/  LDS R4, [R16] ;
/*0720*/  @P1 BRA 0x300 ;
```

### shared memory bank conflict -- stride 8 words, 8 lanes per bank

```
kernel              shared_bank_conflict_way08
mechanism           shared memory is 32 banks of 4 bytes and a warp's access serialises into as many phases as the largest group of lanes landing in one bank, so the cost of one load is the conflict degree once it exceeds the sub-core's own issue period
owning spec         spec-05 section 6
measured            cycles per shared-memory load issued by one warp = 16.346, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per shared-memory load issued by one warp = 16 [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            267812.0000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              84 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*01f0*/  SHF.L.U32 R7, R5, 0x5, RZ ;
/*0200*/  IMAD.MOV.U32 R6, RZ, RZ, RZ ;
/*0210*/  IADD3 R16, R7.reuse, 0x7000, RZ ;
/*0220*/  IADD3 R17, R7.reuse, 0x6000, RZ ;
/*0230*/  IADD3 R18, R7.reuse, 0x5000, RZ ;
/*0240*/  IADD3 R19, R7.reuse, 0x4000, RZ ;
/*0250*/  IADD3 R20, R7.reuse, 0x3000, RZ ;
/*0260*/  IADD3 R21, R7, 0x2000, RZ ;
/*0270*/  IADD3 R22, R7.reuse, 0x1000, RZ ;
/*0280*/  LOP3.LUT R7, R7, 0x7fe0, RZ, 0xc0, !PT ;
/*0290*/  LOP3.LUT R16, R16, 0x7fe0, RZ, 0xc0, !PT ;
/*02a0*/  LOP3.LUT R17, R17, 0x7fe0, RZ, 0xc0, !PT ;
/*02b0*/  LOP3.LUT R18, R18, 0x7fe0, RZ, 0xc0, !PT ;
/*02c0*/  LOP3.LUT R19, R19, 0x7fe0, RZ, 0xc0, !PT ;
/*02d0*/  LOP3.LUT R20, R20, 0x7fe0, RZ, 0xc0, !PT ;
/*02e0*/  LOP3.LUT R21, R21, 0x7fe0, RZ, 0xc0, !PT ;
/*02f0*/  LOP3.LUT R22, R22, 0x7fe0, RZ, 0xc0, !PT ;
/*0300*/  LDS R4, [R7] ;
/*0310*/  IADD3 R6, R6, 0x1, RZ ;
/*0320*/  LDS R8, [R22] ;
/*0330*/  ISETP.NE.AND P1, PT, R6, 0x100, PT ;
/*0340*/  LDS R9, [R21] ;
/*0350*/  LDS R10, [R20] ;
/*0360*/  LDS R11, [R19] ;
/*0370*/  LDS R12, [R18] ;
/*0380*/  LDS R13, [R17] ;
/*0390*/  LDS R14, [R16] ;
/*03a0*/  LDS R15, [R7] ;
/*03b0*/  LDS R24, [R22] ;
/*03c0*/  LDS R25, [R21] ;
/*03d0*/  LDS R26, [R20] ;
/*03e0*/  LDS R27, [R19] ;
/*03f0*/  LDS R28, [R18] ;
/*0400*/  LDS R29, [R17] ;
/*0410*/  LDS R30, [R16] ;
/*0420*/  LDS R31, [R7] ;
/*0430*/  LDS R32, [R22] ;
/*0440*/  LDS R33, [R21] ;
/*0450*/  LDS R34, [R20] ;
/*0460*/  LDS R35, [R19] ;
/*0470*/  LDS R36, [R18] ;
/*0480*/  LDS R37, [R17] ;
/*0490*/  LDS R4, [R16] ;
/*04a0*/  LDS R23, [R7] ;
/*04b0*/  LDS R30, [R22] ;
/*04c0*/  LDS R31, [R21] ;
/*04d0*/  LDS R32, [R20] ;
/*04e0*/  LDS R33, [R19] ;
/*04f0*/  LDS R34, [R18] ;
/*0500*/  LDS R35, [R17] ;
/*0510*/  LDS R36, [R16] ;
/*0520*/  LDS R37, [R7] ;
/*0530*/  LDS R8, [R22] ;
/*0540*/  LDS R9, [R21] ;
/*0550*/  LDS R10, [R20] ;
/*0560*/  LDS R11, [R19] ;
/*0570*/  LDS R12, [R18] ;
/*0580*/  LDS R13, [R17] ;
/*0590*/  LDS R14, [R16] ;
/*05a0*/  LDS R4, [R7] ;
/*05b0*/  LDS R8, [R22] ;
/*05c0*/  LDS R9, [R21] ;
/*05d0*/  LDS R10, [R20] ;
/*05e0*/  LDS R11, [R19] ;
/*05f0*/  LDS R12, [R18] ;
/*0600*/  LDS R13, [R17] ;
/*0610*/  LDS R14, [R16] ;
/*0620*/  LDS R23, [R7] ;
/*0630*/  LDS R24, [R22] ;
/*0640*/  LDS R25, [R21] ;
/*0650*/  LDS R26, [R20] ;
/*0660*/  LDS R27, [R19] ;
/*0670*/  LDS R28, [R18] ;
/*0680*/  LDS R29, [R17] ;
/*0690*/  LDS R15, [R16] ;
/*06a0*/  LDS R14, [R7] ;
/*06b0*/  LDS R13, [R22] ;
/*06c0*/  LDS R12, [R21] ;
/*06d0*/  LDS R11, [R20] ;
/*06e0*/  LDS R10, [R19] ;
/*06f0*/  LDS R9, [R18] ;
/*0700*/  LDS R8, [R17] ;
/*0710*/  LDS R4, [R16] ;
/*0720*/  @P1 BRA 0x300 ;
```

### shared memory bank conflict -- stride 16 words, 16 lanes per bank

```
kernel              shared_bank_conflict_way16
mechanism           shared memory is 32 banks of 4 bytes and a warp's access serialises into as many phases as the largest group of lanes landing in one bank, so the cost of one load is the conflict degree once it exceeds the sub-core's own issue period
owning spec         spec-05 section 6
measured            cycles per shared-memory load issued by one warp = 32.346, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per shared-memory load issued by one warp = 32 [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            529956.0000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              84 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*01f0*/  SHF.L.U32 R7, R5, 0x6, RZ ;
/*0200*/  IMAD.MOV.U32 R6, RZ, RZ, RZ ;
/*0210*/  IADD3 R16, R7.reuse, 0x7000, RZ ;
/*0220*/  IADD3 R17, R7.reuse, 0x6000, RZ ;
/*0230*/  IADD3 R18, R7.reuse, 0x5000, RZ ;
/*0240*/  IADD3 R19, R7.reuse, 0x4000, RZ ;
/*0250*/  IADD3 R20, R7.reuse, 0x3000, RZ ;
/*0260*/  IADD3 R21, R7, 0x2000, RZ ;
/*0270*/  IADD3 R22, R7.reuse, 0x1000, RZ ;
/*0280*/  LOP3.LUT R7, R7, 0x7fc0, RZ, 0xc0, !PT ;
/*0290*/  LOP3.LUT R16, R16, 0x7fc0, RZ, 0xc0, !PT ;
/*02a0*/  LOP3.LUT R17, R17, 0x7fc0, RZ, 0xc0, !PT ;
/*02b0*/  LOP3.LUT R18, R18, 0x7fc0, RZ, 0xc0, !PT ;
/*02c0*/  LOP3.LUT R19, R19, 0x7fc0, RZ, 0xc0, !PT ;
/*02d0*/  LOP3.LUT R20, R20, 0x7fc0, RZ, 0xc0, !PT ;
/*02e0*/  LOP3.LUT R21, R21, 0x7fc0, RZ, 0xc0, !PT ;
/*02f0*/  LOP3.LUT R22, R22, 0x7fc0, RZ, 0xc0, !PT ;
/*0300*/  LDS R4, [R7] ;
/*0310*/  IADD3 R6, R6, 0x1, RZ ;
/*0320*/  LDS R8, [R22] ;
/*0330*/  ISETP.NE.AND P1, PT, R6, 0x100, PT ;
/*0340*/  LDS R9, [R21] ;
/*0350*/  LDS R10, [R20] ;
/*0360*/  LDS R11, [R19] ;
/*0370*/  LDS R12, [R18] ;
/*0380*/  LDS R13, [R17] ;
/*0390*/  LDS R14, [R16] ;
/*03a0*/  LDS R15, [R7] ;
/*03b0*/  LDS R24, [R22] ;
/*03c0*/  LDS R25, [R21] ;
/*03d0*/  LDS R26, [R20] ;
/*03e0*/  LDS R27, [R19] ;
/*03f0*/  LDS R28, [R18] ;
/*0400*/  LDS R29, [R17] ;
/*0410*/  LDS R30, [R16] ;
/*0420*/  LDS R31, [R7] ;
/*0430*/  LDS R32, [R22] ;
/*0440*/  LDS R33, [R21] ;
/*0450*/  LDS R34, [R20] ;
/*0460*/  LDS R35, [R19] ;
/*0470*/  LDS R36, [R18] ;
/*0480*/  LDS R37, [R17] ;
/*0490*/  LDS R4, [R16] ;
/*04a0*/  LDS R23, [R7] ;
/*04b0*/  LDS R30, [R22] ;
/*04c0*/  LDS R31, [R21] ;
/*04d0*/  LDS R32, [R20] ;
/*04e0*/  LDS R33, [R19] ;
/*04f0*/  LDS R34, [R18] ;
/*0500*/  LDS R35, [R17] ;
/*0510*/  LDS R36, [R16] ;
/*0520*/  LDS R37, [R7] ;
/*0530*/  LDS R8, [R22] ;
/*0540*/  LDS R9, [R21] ;
/*0550*/  LDS R10, [R20] ;
/*0560*/  LDS R11, [R19] ;
/*0570*/  LDS R12, [R18] ;
/*0580*/  LDS R13, [R17] ;
/*0590*/  LDS R14, [R16] ;
/*05a0*/  LDS R4, [R7] ;
/*05b0*/  LDS R8, [R22] ;
/*05c0*/  LDS R9, [R21] ;
/*05d0*/  LDS R10, [R20] ;
/*05e0*/  LDS R11, [R19] ;
/*05f0*/  LDS R12, [R18] ;
/*0600*/  LDS R13, [R17] ;
/*0610*/  LDS R14, [R16] ;
/*0620*/  LDS R23, [R7] ;
/*0630*/  LDS R24, [R22] ;
/*0640*/  LDS R25, [R21] ;
/*0650*/  LDS R26, [R20] ;
/*0660*/  LDS R27, [R19] ;
/*0670*/  LDS R28, [R18] ;
/*0680*/  LDS R29, [R17] ;
/*0690*/  LDS R15, [R16] ;
/*06a0*/  LDS R14, [R7] ;
/*06b0*/  LDS R13, [R22] ;
/*06c0*/  LDS R12, [R21] ;
/*06d0*/  LDS R11, [R20] ;
/*06e0*/  LDS R10, [R19] ;
/*06f0*/  LDS R9, [R18] ;
/*0700*/  LDS R8, [R17] ;
/*0710*/  LDS R4, [R16] ;
/*0720*/  @P1 BRA 0x300 ;
```

### shared memory bank conflict -- stride 32 words, 32 lanes in one bank

```
kernel              shared_bank_conflict_way32
mechanism           shared memory is 32 banks of 4 bytes and a warp's access serialises into as many phases as the largest group of lanes landing in one bank, so the cost of one load is the conflict degree once it exceeds the sub-core's own issue period
owning spec         spec-05 section 6
measured            cycles per shared-memory load issued by one warp = 64.346, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per shared-memory load issued by one warp = 64 [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            1054244.0000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              84 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*01f0*/  SHF.L.U32 R7, R5, 0x7, RZ ;
/*0200*/  IMAD.MOV.U32 R6, RZ, RZ, RZ ;
/*0210*/  IADD3 R16, R7.reuse, 0x7000, RZ ;
/*0220*/  IADD3 R17, R7.reuse, 0x6000, RZ ;
/*0230*/  IADD3 R18, R7.reuse, 0x5000, RZ ;
/*0240*/  IADD3 R19, R7.reuse, 0x4000, RZ ;
/*0250*/  IADD3 R20, R7.reuse, 0x3000, RZ ;
/*0260*/  IADD3 R21, R7, 0x2000, RZ ;
/*0270*/  IADD3 R22, R7.reuse, 0x1000, RZ ;
/*0280*/  LOP3.LUT R7, R7, 0x7f80, RZ, 0xc0, !PT ;
/*0290*/  LOP3.LUT R16, R16, 0x7f80, RZ, 0xc0, !PT ;
/*02a0*/  LOP3.LUT R17, R17, 0x7f80, RZ, 0xc0, !PT ;
/*02b0*/  LOP3.LUT R18, R18, 0x7f80, RZ, 0xc0, !PT ;
/*02c0*/  LOP3.LUT R19, R19, 0x7f80, RZ, 0xc0, !PT ;
/*02d0*/  LOP3.LUT R20, R20, 0x7f80, RZ, 0xc0, !PT ;
/*02e0*/  LOP3.LUT R21, R21, 0x7f80, RZ, 0xc0, !PT ;
/*02f0*/  LOP3.LUT R22, R22, 0x7f80, RZ, 0xc0, !PT ;
/*0300*/  LDS R4, [R7] ;
/*0310*/  IADD3 R6, R6, 0x1, RZ ;
/*0320*/  LDS R8, [R22] ;
/*0330*/  ISETP.NE.AND P1, PT, R6, 0x100, PT ;
/*0340*/  LDS R9, [R21] ;
/*0350*/  LDS R10, [R20] ;
/*0360*/  LDS R11, [R19] ;
/*0370*/  LDS R12, [R18] ;
/*0380*/  LDS R13, [R17] ;
/*0390*/  LDS R14, [R16] ;
/*03a0*/  LDS R15, [R7] ;
/*03b0*/  LDS R24, [R22] ;
/*03c0*/  LDS R25, [R21] ;
/*03d0*/  LDS R26, [R20] ;
/*03e0*/  LDS R27, [R19] ;
/*03f0*/  LDS R28, [R18] ;
/*0400*/  LDS R29, [R17] ;
/*0410*/  LDS R30, [R16] ;
/*0420*/  LDS R31, [R7] ;
/*0430*/  LDS R32, [R22] ;
/*0440*/  LDS R33, [R21] ;
/*0450*/  LDS R34, [R20] ;
/*0460*/  LDS R35, [R19] ;
/*0470*/  LDS R36, [R18] ;
/*0480*/  LDS R37, [R17] ;
/*0490*/  LDS R4, [R16] ;
/*04a0*/  LDS R23, [R7] ;
/*04b0*/  LDS R30, [R22] ;
/*04c0*/  LDS R31, [R21] ;
/*04d0*/  LDS R32, [R20] ;
/*04e0*/  LDS R33, [R19] ;
/*04f0*/  LDS R34, [R18] ;
/*0500*/  LDS R35, [R17] ;
/*0510*/  LDS R36, [R16] ;
/*0520*/  LDS R37, [R7] ;
/*0530*/  LDS R8, [R22] ;
/*0540*/  LDS R9, [R21] ;
/*0550*/  LDS R10, [R20] ;
/*0560*/  LDS R11, [R19] ;
/*0570*/  LDS R12, [R18] ;
/*0580*/  LDS R13, [R17] ;
/*0590*/  LDS R14, [R16] ;
/*05a0*/  LDS R4, [R7] ;
/*05b0*/  LDS R8, [R22] ;
/*05c0*/  LDS R9, [R21] ;
/*05d0*/  LDS R10, [R20] ;
/*05e0*/  LDS R11, [R19] ;
/*05f0*/  LDS R12, [R18] ;
/*0600*/  LDS R13, [R17] ;
/*0610*/  LDS R14, [R16] ;
/*0620*/  LDS R23, [R7] ;
/*0630*/  LDS R24, [R22] ;
/*0640*/  LDS R25, [R21] ;
/*0650*/  LDS R26, [R20] ;
/*0660*/  LDS R27, [R19] ;
/*0670*/  LDS R28, [R18] ;
/*0680*/  LDS R29, [R17] ;
/*0690*/  LDS R15, [R16] ;
/*06a0*/  LDS R14, [R7] ;
/*06b0*/  LDS R13, [R22] ;
/*06c0*/  LDS R12, [R21] ;
/*06d0*/  LDS R11, [R20] ;
/*06e0*/  LDS R10, [R19] ;
/*06f0*/  LDS R9, [R18] ;
/*0700*/  LDS R8, [R17] ;
/*0710*/  LDS R4, [R16] ;
/*0720*/  @P1 BRA 0x300 ;
```

### the spin loop -- the producer polls 32 times before releasing

```
kernel              spinloop_wait_k32
mechanism           a warp waiting on another CTA's device-scope release polls until the store is observable, so the iterations it runs are the wait divided by the period of its poll loop and the period is the loop's own serial cost
owning spec         spec-04 section 10.4
measured            cycles per iteration of a device-scope poll loop = 286.986, bound spread 0.5981 over 15 repetitions [ada-measured]
expected            cycles per iteration of a device-scope poll loop = 40 [sass-derived]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.5981
interval            9959.5000 cycles over 33 operations and 33 passes
co-residency        peak 4 CTA per SM, declared co-resident: the mechanism is one CTA observing a store another CTA made, so a single resident CTA has nobody to wait for and the row would time a loop that no release ever ends; every other row in the set fails on a second CTA because a co-tenant competes for the structure it measures, and this one fails without it
region              39 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0420*/  SHF.R.U32.HI R15, RZ, 0x1f, R13 ;
/*0430*/  IMAD.MOV.U32 R17, RZ, RZ, 0x20 ;
/*0440*/  ISETP.NE.AND P0, PT, R8, RZ, PT ;
/*0450*/  IMAD.MOV.U32 R10, RZ, RZ, RZ ;
/*0460*/  IMAD.MOV.U32 R9, RZ, RZ, RZ ;
/*0470*/  SEL R17, R17, 0x10000, !P0 ;
/*0480*/  IMAD.WIDE.U32 R14, R15, 0x4, R2 ;
/*0490*/  LDG.E.STRONG.GPU R13, [R14.64] ;
/*04a0*/  IADD3 R10, P0, R10, 0x1, RZ ;
/*04b0*/  IMAD.X R9, RZ, RZ, R9, P0 ;
/*04c0*/  ISETP.GE.U32.AND P0, PT, R10, R17, PT ;
/*04d0*/  ISETP.GE.U32.AND.EX P0, PT, R9, RZ, PT, P0 ;
/*04e0*/  ISETP.EQ.AND P2, PT, R13, R16, PT ;
/*04f0*/  @!P0 BRA P2, 0x490 ;
/*0500*/  LOP3.LUT P2, RZ, R8, R19, RZ, 0xfc, !PT ;
/*0510*/  BSSY B0, 0x610 ;
/*0520*/  ISETP.GT.U32.AND P0, PT, R10, 0xffff, PT ;
/*0530*/  ISETP.GT.U32.AND.EX P0, PT, R9, RZ, PT, P0 ;
/*0540*/  ISETP.NE.OR P0, PT, R13, R16, P0 ;
/*0550*/  @P2 BRA 0x600 ;
/*0560*/  LEA.HI R13, R9, 0x1, RZ, 0x1 ;
/*0570*/  MEMBAR.ALL.GPU ;
/*0580*/  S2R R8, SR_LANEID ;
/*0590*/  VOTEU.ANY UR4, UPT, PT ;
/*05a0*/  ERRBAR ;
/*05b0*/  UFLO.U32 UR5, UR4 ;
/*05c0*/  UPOPC UR4, UR4 ;
/*05d0*/  IMAD R13, R13, UR4, RZ ;
/*05e0*/  ISETP.EQ.U32.AND P2, PT, R8, UR5, PT ;
/*05f0*/  @P2 RED.E.ADD.STRONG.GPU [R2.64], R13 ;
/*0600*/  BSYNC B0 ;
/*0610*/  @P0 BRA 0x690 ;
/*0620*/  LDG.E.STRONG.GPU R3, [R14.64] ;
/*0630*/  IADD3 R10, P0, R10, 0x1, RZ ;
/*0640*/  IADD3.X R9, RZ, R9, RZ, P0, !PT ;
/*0650*/  ISETP.GE.U32.AND P0, PT, R10, 0x10000, PT ;
/*0660*/  ISETP.GE.U32.AND.EX P0, PT, R9, RZ, PT, P0 ;
/*0670*/  ISETP.EQ.AND P2, PT, R3, R16, PT ;
/*0680*/  @!P0 BRA P2, 0x620 ;
```

### the spin loop -- the producer polls 128 times before releasing

```
kernel              spinloop_wait_k128
mechanism           a warp waiting on another CTA's device-scope release polls until the store is observable, so the iterations it runs are the wait divided by the period of its poll loop and the period is the loop's own serial cost
owning spec         spec-04 section 10.4
measured            cycles per iteration of a device-scope poll loop = 283.733, bound spread 0.7321 over 15 repetitions [ada-measured]
expected            cycles per iteration of a device-scope poll loop = 40 [sass-derived]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.7321
interval            37096.0000 cycles over 129 operations and 129 passes
co-residency        peak 4 CTA per SM, declared co-resident: the mechanism is one CTA observing a store another CTA made, so a single resident CTA has nobody to wait for and the row would time a loop that no release ever ends; every other row in the set fails on a second CTA because a co-tenant competes for the structure it measures, and this one fails without it
region              39 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0420*/  SHF.R.U32.HI R15, RZ, 0x1f, R13 ;
/*0430*/  IMAD.MOV.U32 R17, RZ, RZ, 0x80 ;
/*0440*/  ISETP.NE.AND P0, PT, R8, RZ, PT ;
/*0450*/  IMAD.MOV.U32 R10, RZ, RZ, RZ ;
/*0460*/  IMAD.MOV.U32 R9, RZ, RZ, RZ ;
/*0470*/  SEL R17, R17, 0x10000, !P0 ;
/*0480*/  IMAD.WIDE.U32 R14, R15, 0x4, R2 ;
/*0490*/  LDG.E.STRONG.GPU R13, [R14.64] ;
/*04a0*/  IADD3 R10, P0, R10, 0x1, RZ ;
/*04b0*/  IMAD.X R9, RZ, RZ, R9, P0 ;
/*04c0*/  ISETP.GE.U32.AND P0, PT, R10, R17, PT ;
/*04d0*/  ISETP.GE.U32.AND.EX P0, PT, R9, RZ, PT, P0 ;
/*04e0*/  ISETP.EQ.AND P2, PT, R13, R16, PT ;
/*04f0*/  @!P0 BRA P2, 0x490 ;
/*0500*/  LOP3.LUT P2, RZ, R8, R19, RZ, 0xfc, !PT ;
/*0510*/  BSSY B0, 0x610 ;
/*0520*/  ISETP.GT.U32.AND P0, PT, R10, 0xffff, PT ;
/*0530*/  ISETP.GT.U32.AND.EX P0, PT, R9, RZ, PT, P0 ;
/*0540*/  ISETP.NE.OR P0, PT, R13, R16, P0 ;
/*0550*/  @P2 BRA 0x600 ;
/*0560*/  LEA.HI R13, R9, 0x1, RZ, 0x1 ;
/*0570*/  MEMBAR.ALL.GPU ;
/*0580*/  S2R R8, SR_LANEID ;
/*0590*/  VOTEU.ANY UR4, UPT, PT ;
/*05a0*/  ERRBAR ;
/*05b0*/  UFLO.U32 UR5, UR4 ;
/*05c0*/  UPOPC UR4, UR4 ;
/*05d0*/  IMAD R13, R13, UR4, RZ ;
/*05e0*/  ISETP.EQ.U32.AND P2, PT, R8, UR5, PT ;
/*05f0*/  @P2 RED.E.ADD.STRONG.GPU [R2.64], R13 ;
/*0600*/  BSYNC B0 ;
/*0610*/  @P0 BRA 0x690 ;
/*0620*/  LDG.E.STRONG.GPU R3, [R14.64] ;
/*0630*/  IADD3 R10, P0, R10, 0x1, RZ ;
/*0640*/  IADD3.X R9, RZ, R9, RZ, P0, !PT ;
/*0650*/  ISETP.GE.U32.AND P0, PT, R10, 0x10000, PT ;
/*0660*/  ISETP.GE.U32.AND.EX P0, PT, R9, RZ, PT, P0 ;
/*0670*/  ISETP.EQ.AND P2, PT, R3, R16, PT ;
/*0680*/  @!P0 BRA P2, 0x620 ;
```

### the spin loop -- 128 iterations, 16 dependent FFMA in the poll body

```
kernel              spinloop_body_k128
mechanism           a warp waiting on another CTA's device-scope release polls until the store is observable, so the iterations it runs are the wait divided by the period of its poll loop and the period is the loop's own serial cost
owning spec         spec-04 section 10.4
measured            cycles per iteration of a device-scope poll loop = 363.584, bound spread 0.8440 over 15 repetitions [ada-measured]
expected            cycles per iteration of a device-scope poll loop = 112 [sass-derived]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.8440
interval            47398.0000 cycles over 129 operations and 129 passes
co-residency        peak 4 CTA per SM, declared co-resident: the mechanism is one CTA observing a store another CTA made, so a single resident CTA has nobody to wait for and the row would time a loop that no release ever ends; every other row in the set fails on a second CTA because a co-tenant competes for the structure it measures, and this one fails without it
region              73 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0420*/  IMAD.MOV.U32 R21, RZ, RZ, 0x80 ;
/*0430*/  ISETP.NE.AND P0, PT, R10, RZ, PT ;
/*0440*/  MOV R12, RZ ;
/*0450*/  MOV R11, RZ ;
/*0460*/  SEL R21, R21, 0x10000, !P0 ;
/*0470*/  FFMA R18, R6, R17, R7 ;
/*0480*/  FFMA R18, R6, R18, R7 ;
/*0490*/  FFMA R18, R6, R18, R7 ;
/*04a0*/  FFMA R18, R6, R18, R7 ;
/*04b0*/  FFMA R18, R6, R18, R7 ;
/*04c0*/  FFMA R18, R6, R18, R7 ;
/*04d0*/  FFMA R18, R6, R18, R7 ;
/*04e0*/  FFMA R18, R6, R18, R7 ;
/*04f0*/  FFMA R18, R6, R18, R7 ;
/*0500*/  FFMA R18, R6, R18, R7 ;
/*0510*/  FFMA R18, R6, R18, R7 ;
/*0520*/  FFMA R18, R6, R18, R7 ;
/*0530*/  FFMA R18, R6, R18, R7 ;
/*0540*/  FFMA R18, R6, R18, R7 ;
/*0550*/  FFMA R18, R6, R18, R7 ;
/*0560*/  FFMA R17, R6, R18, R7 ;
/*0570*/  SHF.R.U32.HI R19, RZ, 0x1f, R17 ;
/*0580*/  IMAD.WIDE.U32 R18, R19, 0x4, R2 ;
/*0590*/  LDG.E.STRONG.GPU R19, [R18.64] ;
/*05a0*/  IADD3 R12, P0, R12, 0x1, RZ ;
/*05b0*/  IADD3.X R11, RZ, R11, RZ, P0, !PT ;
/*05c0*/  ISETP.GE.U32.AND P0, PT, R12, R21, PT ;
/*05d0*/  ISETP.GE.U32.AND.EX P0, PT, R11, RZ, PT, P0 ;
/*05e0*/  ISETP.EQ.AND P2, PT, R19, R16, PT ;
/*05f0*/  @!P0 BRA P2, 0x470 ;
/*0600*/  LOP3.LUT P2, RZ, R10, R15, RZ, 0xfc, !PT ;
/*0610*/  BSSY B0, 0x710 ;
/*0620*/  ISETP.GT.U32.AND P0, PT, R12, 0xffff, PT ;
/*0630*/  ISETP.GT.U32.AND.EX P0, PT, R11, RZ, PT, P0 ;
/*0640*/  ISETP.NE.OR P0, PT, R19, R16, P0 ;
/*0650*/  @P2 BRA 0x700 ;
/*0660*/  LEA.HI R19, R11, 0x1, RZ, 0x1 ;
/*0670*/  MEMBAR.ALL.GPU ;
/*0680*/  S2R R10, SR_LANEID ;
/*0690*/  VOTEU.ANY UR4, UPT, PT ;
/*06a0*/  ERRBAR ;
/*06b0*/  UFLO.U32 UR5, UR4 ;
/*06c0*/  UPOPC UR4, UR4 ;
/*06d0*/  IMAD R19, R19, UR4, RZ ;
/*06e0*/  ISETP.EQ.U32.AND P2, PT, R10, UR5, PT ;
/*06f0*/  @P2 RED.E.ADD.STRONG.GPU [R2.64], R19 ;
/*0700*/  BSYNC B0 ;
/*0710*/  @P0 BRA 0x8b0 ;
/*0720*/  FFMA R10, R6, R17, R7 ;
/*0730*/  FFMA R10, R6, R10, R7 ;
/*0740*/  FFMA R10, R6, R10, R7 ;
/*0750*/  FFMA R10, R6, R10, R7 ;
/*0760*/  FFMA R10, R6, R10, R7 ;
/*0770*/  FFMA R10, R6, R10, R7 ;
/*0780*/  FFMA R10, R6, R10, R7 ;
/*0790*/  FFMA R10, R6, R10, R7 ;
/*07a0*/  FFMA R10, R6, R10, R7 ;
/*07b0*/  FFMA R10, R6, R10, R7 ;
/*07c0*/  FFMA R10, R6, R10, R7 ;
/*07d0*/  FFMA R10, R6, R10, R7 ;
/*07e0*/  FFMA R10, R6, R10, R7 ;
/*07f0*/  FFMA R10, R6, R10, R7 ;
/*0800*/  FFMA R10, R6, R10, R7 ;
/*0810*/  FFMA R17, R6, R10, R7 ;
/*0820*/  SHF.R.U32.HI R19, RZ, 0x1f, R17 ;
/*0830*/  IMAD.WIDE.U32 R18, R19, 0x4, R2 ;
/*0840*/  LDG.E.STRONG.GPU R19, [R18.64] ;
/*0850*/  IADD3 R12, P0, R12, 0x1, RZ ;
/*0860*/  IMAD.X R11, RZ, RZ, R11, P0 ;
/*0870*/  ISETP.GE.U32.AND P0, PT, R12, 0x10000, PT ;
/*0880*/  ISETP.GE.U32.AND.EX P0, PT, R11, RZ, PT, P0 ;
/*0890*/  ISETP.EQ.AND P2, PT, R19, R16, PT ;
/*08a0*/  @!P0 BRA P2, 0x720 ;
```

### sub-core memory issue rate -- 1 active sub-core

```
kernel              subcore_memory_w1
mechanism           the sub-core sustains one memory instruction every four cycles through its own address calculation, and the structures the four sub-cores share accept one request every two cycles, so the period each sub-core sees depends on how many of them are active
owning spec         spec-04 section 9 with spec-05
measured            cycles per shared-memory load issued by one warp = 4.330, bound spread 0.0000 over 15 repetitions [ada-measured]
expected            cycles per shared-memory load issued by one warp = 4 [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0000
interval            70948.0000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              84 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*01f0*/  SHF.L.U32 R7, R5, 0x2, RZ ;
/*0200*/  IMAD.MOV.U32 R6, RZ, RZ, RZ ;
/*0210*/  IADD3 R16, R7.reuse, 0x380, RZ ;
/*0220*/  IADD3 R17, R7.reuse, 0x300, RZ ;
/*0230*/  IADD3 R18, R7.reuse, 0x280, RZ ;
/*0240*/  IADD3 R19, R7.reuse, 0x200, RZ ;
/*0250*/  IADD3 R20, R7.reuse, 0x180, RZ ;
/*0260*/  IADD3 R21, R7, 0x100, RZ ;
/*0270*/  IADD3 R22, R7.reuse, 0x80, RZ ;
/*0280*/  LOP3.LUT R7, R7, 0xffc, RZ, 0xc0, !PT ;
/*0290*/  LOP3.LUT R16, R16, 0xffc, RZ, 0xc0, !PT ;
/*02a0*/  LOP3.LUT R17, R17, 0xffc, RZ, 0xc0, !PT ;
/*02b0*/  LOP3.LUT R18, R18, 0xffc, RZ, 0xc0, !PT ;
/*02c0*/  LOP3.LUT R19, R19, 0xffc, RZ, 0xc0, !PT ;
/*02d0*/  LOP3.LUT R20, R20, 0xffc, RZ, 0xc0, !PT ;
/*02e0*/  LOP3.LUT R21, R21, 0xffc, RZ, 0xc0, !PT ;
/*02f0*/  LOP3.LUT R22, R22, 0xffc, RZ, 0xc0, !PT ;
/*0300*/  LDS R4, [R7] ;
/*0310*/  IADD3 R6, R6, 0x1, RZ ;
/*0320*/  LDS R8, [R22] ;
/*0330*/  ISETP.NE.AND P1, PT, R6, 0x100, PT ;
/*0340*/  LDS R9, [R21] ;
/*0350*/  LDS R10, [R20] ;
/*0360*/  LDS R11, [R19] ;
/*0370*/  LDS R12, [R18] ;
/*0380*/  LDS R13, [R17] ;
/*0390*/  LDS R14, [R16] ;
/*03a0*/  LDS R15, [R7] ;
/*03b0*/  LDS R24, [R22] ;
/*03c0*/  LDS R25, [R21] ;
/*03d0*/  LDS R26, [R20] ;
/*03e0*/  LDS R27, [R19] ;
/*03f0*/  LDS R28, [R18] ;
/*0400*/  LDS R29, [R17] ;
/*0410*/  LDS R30, [R16] ;
/*0420*/  LDS R31, [R7] ;
/*0430*/  LDS R32, [R22] ;
/*0440*/  LDS R33, [R21] ;
/*0450*/  LDS R34, [R20] ;
/*0460*/  LDS R35, [R19] ;
/*0470*/  LDS R36, [R18] ;
/*0480*/  LDS R37, [R17] ;
/*0490*/  LDS R4, [R16] ;
/*04a0*/  LDS R23, [R7] ;
/*04b0*/  LDS R30, [R22] ;
/*04c0*/  LDS R31, [R21] ;
/*04d0*/  LDS R32, [R20] ;
/*04e0*/  LDS R33, [R19] ;
/*04f0*/  LDS R34, [R18] ;
/*0500*/  LDS R35, [R17] ;
/*0510*/  LDS R36, [R16] ;
/*0520*/  LDS R37, [R7] ;
/*0530*/  LDS R8, [R22] ;
/*0540*/  LDS R9, [R21] ;
/*0550*/  LDS R10, [R20] ;
/*0560*/  LDS R11, [R19] ;
/*0570*/  LDS R12, [R18] ;
/*0580*/  LDS R13, [R17] ;
/*0590*/  LDS R14, [R16] ;
/*05a0*/  LDS R4, [R7] ;
/*05b0*/  LDS R8, [R22] ;
/*05c0*/  LDS R9, [R21] ;
/*05d0*/  LDS R10, [R20] ;
/*05e0*/  LDS R11, [R19] ;
/*05f0*/  LDS R12, [R18] ;
/*0600*/  LDS R13, [R17] ;
/*0610*/  LDS R14, [R16] ;
/*0620*/  LDS R23, [R7] ;
/*0630*/  LDS R24, [R22] ;
/*0640*/  LDS R25, [R21] ;
/*0650*/  LDS R26, [R20] ;
/*0660*/  LDS R27, [R19] ;
/*0670*/  LDS R28, [R18] ;
/*0680*/  LDS R29, [R17] ;
/*0690*/  LDS R15, [R16] ;
/*06a0*/  LDS R14, [R7] ;
/*06b0*/  LDS R13, [R22] ;
/*06c0*/  LDS R12, [R21] ;
/*06d0*/  LDS R11, [R20] ;
/*06e0*/  LDS R10, [R19] ;
/*06f0*/  LDS R9, [R18] ;
/*0700*/  LDS R8, [R17] ;
/*0710*/  LDS R4, [R16] ;
/*0720*/  @P1 BRA 0x300 ;
```

### sub-core memory issue rate -- 2 active sub-cores

```
kernel              subcore_memory_w2
mechanism           the sub-core sustains one memory instruction every four cycles through its own address calculation, and the structures the four sub-cores share accept one request every two cycles, so the period each sub-core sees depends on how many of them are active
owning spec         spec-04 section 9 with spec-05
measured            cycles per shared-memory load issued by one warp = 4.340, bound spread 0.0002 over 15 repetitions [ada-measured]
expected            cycles per shared-memory load issued by one warp = 4 [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0002
interval            71104.0000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              84 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*01f0*/  SHF.L.U32 R7, R5, 0x2, RZ ;
/*0200*/  IMAD.MOV.U32 R6, RZ, RZ, RZ ;
/*0210*/  IADD3 R16, R7.reuse, 0x380, RZ ;
/*0220*/  IADD3 R17, R7.reuse, 0x300, RZ ;
/*0230*/  IADD3 R18, R7.reuse, 0x280, RZ ;
/*0240*/  IADD3 R19, R7.reuse, 0x200, RZ ;
/*0250*/  IADD3 R20, R7.reuse, 0x180, RZ ;
/*0260*/  IADD3 R21, R7, 0x100, RZ ;
/*0270*/  IADD3 R22, R7.reuse, 0x80, RZ ;
/*0280*/  LOP3.LUT R7, R7, 0xffc, RZ, 0xc0, !PT ;
/*0290*/  LOP3.LUT R16, R16, 0xffc, RZ, 0xc0, !PT ;
/*02a0*/  LOP3.LUT R17, R17, 0xffc, RZ, 0xc0, !PT ;
/*02b0*/  LOP3.LUT R18, R18, 0xffc, RZ, 0xc0, !PT ;
/*02c0*/  LOP3.LUT R19, R19, 0xffc, RZ, 0xc0, !PT ;
/*02d0*/  LOP3.LUT R20, R20, 0xffc, RZ, 0xc0, !PT ;
/*02e0*/  LOP3.LUT R21, R21, 0xffc, RZ, 0xc0, !PT ;
/*02f0*/  LOP3.LUT R22, R22, 0xffc, RZ, 0xc0, !PT ;
/*0300*/  LDS R4, [R7] ;
/*0310*/  IADD3 R6, R6, 0x1, RZ ;
/*0320*/  LDS R8, [R22] ;
/*0330*/  ISETP.NE.AND P1, PT, R6, 0x100, PT ;
/*0340*/  LDS R9, [R21] ;
/*0350*/  LDS R10, [R20] ;
/*0360*/  LDS R11, [R19] ;
/*0370*/  LDS R12, [R18] ;
/*0380*/  LDS R13, [R17] ;
/*0390*/  LDS R14, [R16] ;
/*03a0*/  LDS R15, [R7] ;
/*03b0*/  LDS R24, [R22] ;
/*03c0*/  LDS R25, [R21] ;
/*03d0*/  LDS R26, [R20] ;
/*03e0*/  LDS R27, [R19] ;
/*03f0*/  LDS R28, [R18] ;
/*0400*/  LDS R29, [R17] ;
/*0410*/  LDS R30, [R16] ;
/*0420*/  LDS R31, [R7] ;
/*0430*/  LDS R32, [R22] ;
/*0440*/  LDS R33, [R21] ;
/*0450*/  LDS R34, [R20] ;
/*0460*/  LDS R35, [R19] ;
/*0470*/  LDS R36, [R18] ;
/*0480*/  LDS R37, [R17] ;
/*0490*/  LDS R4, [R16] ;
/*04a0*/  LDS R23, [R7] ;
/*04b0*/  LDS R30, [R22] ;
/*04c0*/  LDS R31, [R21] ;
/*04d0*/  LDS R32, [R20] ;
/*04e0*/  LDS R33, [R19] ;
/*04f0*/  LDS R34, [R18] ;
/*0500*/  LDS R35, [R17] ;
/*0510*/  LDS R36, [R16] ;
/*0520*/  LDS R37, [R7] ;
/*0530*/  LDS R8, [R22] ;
/*0540*/  LDS R9, [R21] ;
/*0550*/  LDS R10, [R20] ;
/*0560*/  LDS R11, [R19] ;
/*0570*/  LDS R12, [R18] ;
/*0580*/  LDS R13, [R17] ;
/*0590*/  LDS R14, [R16] ;
/*05a0*/  LDS R4, [R7] ;
/*05b0*/  LDS R8, [R22] ;
/*05c0*/  LDS R9, [R21] ;
/*05d0*/  LDS R10, [R20] ;
/*05e0*/  LDS R11, [R19] ;
/*05f0*/  LDS R12, [R18] ;
/*0600*/  LDS R13, [R17] ;
/*0610*/  LDS R14, [R16] ;
/*0620*/  LDS R23, [R7] ;
/*0630*/  LDS R24, [R22] ;
/*0640*/  LDS R25, [R21] ;
/*0650*/  LDS R26, [R20] ;
/*0660*/  LDS R27, [R19] ;
/*0670*/  LDS R28, [R18] ;
/*0680*/  LDS R29, [R17] ;
/*0690*/  LDS R15, [R16] ;
/*06a0*/  LDS R14, [R7] ;
/*06b0*/  LDS R13, [R22] ;
/*06c0*/  LDS R12, [R21] ;
/*06d0*/  LDS R11, [R20] ;
/*06e0*/  LDS R10, [R19] ;
/*06f0*/  LDS R9, [R18] ;
/*0700*/  LDS R8, [R17] ;
/*0710*/  LDS R4, [R16] ;
/*0720*/  @P1 BRA 0x300 ;
```

### sub-core memory issue rate -- 3 active sub-cores

```
kernel              subcore_memory_w3
mechanism           the sub-core sustains one memory instruction every four cycles through its own address calculation, and the structures the four sub-cores share accept one request every two cycles, so the period each sub-core sees depends on how many of them are active
owning spec         spec-04 section 9 with spec-05
measured            cycles per shared-memory load issued by one warp = 6.307, bound spread 0.0004 over 15 repetitions [ada-measured]
expected            cycles per shared-memory load issued by one warp = 6 [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0004
interval            103328.0000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              84 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*01f0*/  SHF.L.U32 R7, R5, 0x2, RZ ;
/*0200*/  IMAD.MOV.U32 R6, RZ, RZ, RZ ;
/*0210*/  IADD3 R16, R7.reuse, 0x380, RZ ;
/*0220*/  IADD3 R17, R7.reuse, 0x300, RZ ;
/*0230*/  IADD3 R18, R7.reuse, 0x280, RZ ;
/*0240*/  IADD3 R19, R7.reuse, 0x200, RZ ;
/*0250*/  IADD3 R20, R7.reuse, 0x180, RZ ;
/*0260*/  IADD3 R21, R7, 0x100, RZ ;
/*0270*/  IADD3 R22, R7.reuse, 0x80, RZ ;
/*0280*/  LOP3.LUT R7, R7, 0xffc, RZ, 0xc0, !PT ;
/*0290*/  LOP3.LUT R16, R16, 0xffc, RZ, 0xc0, !PT ;
/*02a0*/  LOP3.LUT R17, R17, 0xffc, RZ, 0xc0, !PT ;
/*02b0*/  LOP3.LUT R18, R18, 0xffc, RZ, 0xc0, !PT ;
/*02c0*/  LOP3.LUT R19, R19, 0xffc, RZ, 0xc0, !PT ;
/*02d0*/  LOP3.LUT R20, R20, 0xffc, RZ, 0xc0, !PT ;
/*02e0*/  LOP3.LUT R21, R21, 0xffc, RZ, 0xc0, !PT ;
/*02f0*/  LOP3.LUT R22, R22, 0xffc, RZ, 0xc0, !PT ;
/*0300*/  LDS R4, [R7] ;
/*0310*/  IADD3 R6, R6, 0x1, RZ ;
/*0320*/  LDS R8, [R22] ;
/*0330*/  ISETP.NE.AND P1, PT, R6, 0x100, PT ;
/*0340*/  LDS R9, [R21] ;
/*0350*/  LDS R10, [R20] ;
/*0360*/  LDS R11, [R19] ;
/*0370*/  LDS R12, [R18] ;
/*0380*/  LDS R13, [R17] ;
/*0390*/  LDS R14, [R16] ;
/*03a0*/  LDS R15, [R7] ;
/*03b0*/  LDS R24, [R22] ;
/*03c0*/  LDS R25, [R21] ;
/*03d0*/  LDS R26, [R20] ;
/*03e0*/  LDS R27, [R19] ;
/*03f0*/  LDS R28, [R18] ;
/*0400*/  LDS R29, [R17] ;
/*0410*/  LDS R30, [R16] ;
/*0420*/  LDS R31, [R7] ;
/*0430*/  LDS R32, [R22] ;
/*0440*/  LDS R33, [R21] ;
/*0450*/  LDS R34, [R20] ;
/*0460*/  LDS R35, [R19] ;
/*0470*/  LDS R36, [R18] ;
/*0480*/  LDS R37, [R17] ;
/*0490*/  LDS R4, [R16] ;
/*04a0*/  LDS R23, [R7] ;
/*04b0*/  LDS R30, [R22] ;
/*04c0*/  LDS R31, [R21] ;
/*04d0*/  LDS R32, [R20] ;
/*04e0*/  LDS R33, [R19] ;
/*04f0*/  LDS R34, [R18] ;
/*0500*/  LDS R35, [R17] ;
/*0510*/  LDS R36, [R16] ;
/*0520*/  LDS R37, [R7] ;
/*0530*/  LDS R8, [R22] ;
/*0540*/  LDS R9, [R21] ;
/*0550*/  LDS R10, [R20] ;
/*0560*/  LDS R11, [R19] ;
/*0570*/  LDS R12, [R18] ;
/*0580*/  LDS R13, [R17] ;
/*0590*/  LDS R14, [R16] ;
/*05a0*/  LDS R4, [R7] ;
/*05b0*/  LDS R8, [R22] ;
/*05c0*/  LDS R9, [R21] ;
/*05d0*/  LDS R10, [R20] ;
/*05e0*/  LDS R11, [R19] ;
/*05f0*/  LDS R12, [R18] ;
/*0600*/  LDS R13, [R17] ;
/*0610*/  LDS R14, [R16] ;
/*0620*/  LDS R23, [R7] ;
/*0630*/  LDS R24, [R22] ;
/*0640*/  LDS R25, [R21] ;
/*0650*/  LDS R26, [R20] ;
/*0660*/  LDS R27, [R19] ;
/*0670*/  LDS R28, [R18] ;
/*0680*/  LDS R29, [R17] ;
/*0690*/  LDS R15, [R16] ;
/*06a0*/  LDS R14, [R7] ;
/*06b0*/  LDS R13, [R22] ;
/*06c0*/  LDS R12, [R21] ;
/*06d0*/  LDS R11, [R20] ;
/*06e0*/  LDS R10, [R19] ;
/*06f0*/  LDS R9, [R18] ;
/*0700*/  LDS R8, [R17] ;
/*0710*/  LDS R4, [R16] ;
/*0720*/  @P1 BRA 0x300 ;
```

### sub-core memory issue rate -- 4 active sub-cores

```
kernel              subcore_memory_w4
mechanism           the sub-core sustains one memory instruction every four cycles through its own address calculation, and the structures the four sub-cores share accept one request every two cycles, so the period each sub-core sees depends on how many of them are active
owning spec         spec-04 section 9 with spec-05
measured            cycles per shared-memory load issued by one warp = 8.239, bound spread 0.0002 over 15 repetitions [ada-measured]
expected            cycles per shared-memory load issued by one warp = 8 [paper-quoted]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0002
interval            134988.0000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              84 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*01f0*/  SHF.L.U32 R7, R5, 0x2, RZ ;
/*0200*/  IMAD.MOV.U32 R6, RZ, RZ, RZ ;
/*0210*/  IADD3 R16, R7.reuse, 0x380, RZ ;
/*0220*/  IADD3 R17, R7.reuse, 0x300, RZ ;
/*0230*/  IADD3 R18, R7.reuse, 0x280, RZ ;
/*0240*/  IADD3 R19, R7.reuse, 0x200, RZ ;
/*0250*/  IADD3 R20, R7.reuse, 0x180, RZ ;
/*0260*/  IADD3 R21, R7, 0x100, RZ ;
/*0270*/  IADD3 R22, R7.reuse, 0x80, RZ ;
/*0280*/  LOP3.LUT R7, R7, 0xffc, RZ, 0xc0, !PT ;
/*0290*/  LOP3.LUT R16, R16, 0xffc, RZ, 0xc0, !PT ;
/*02a0*/  LOP3.LUT R17, R17, 0xffc, RZ, 0xc0, !PT ;
/*02b0*/  LOP3.LUT R18, R18, 0xffc, RZ, 0xc0, !PT ;
/*02c0*/  LOP3.LUT R19, R19, 0xffc, RZ, 0xc0, !PT ;
/*02d0*/  LOP3.LUT R20, R20, 0xffc, RZ, 0xc0, !PT ;
/*02e0*/  LOP3.LUT R21, R21, 0xffc, RZ, 0xc0, !PT ;
/*02f0*/  LOP3.LUT R22, R22, 0xffc, RZ, 0xc0, !PT ;
/*0300*/  LDS R4, [R7] ;
/*0310*/  IADD3 R6, R6, 0x1, RZ ;
/*0320*/  LDS R8, [R22] ;
/*0330*/  ISETP.NE.AND P1, PT, R6, 0x100, PT ;
/*0340*/  LDS R9, [R21] ;
/*0350*/  LDS R10, [R20] ;
/*0360*/  LDS R11, [R19] ;
/*0370*/  LDS R12, [R18] ;
/*0380*/  LDS R13, [R17] ;
/*0390*/  LDS R14, [R16] ;
/*03a0*/  LDS R15, [R7] ;
/*03b0*/  LDS R24, [R22] ;
/*03c0*/  LDS R25, [R21] ;
/*03d0*/  LDS R26, [R20] ;
/*03e0*/  LDS R27, [R19] ;
/*03f0*/  LDS R28, [R18] ;
/*0400*/  LDS R29, [R17] ;
/*0410*/  LDS R30, [R16] ;
/*0420*/  LDS R31, [R7] ;
/*0430*/  LDS R32, [R22] ;
/*0440*/  LDS R33, [R21] ;
/*0450*/  LDS R34, [R20] ;
/*0460*/  LDS R35, [R19] ;
/*0470*/  LDS R36, [R18] ;
/*0480*/  LDS R37, [R17] ;
/*0490*/  LDS R4, [R16] ;
/*04a0*/  LDS R23, [R7] ;
/*04b0*/  LDS R30, [R22] ;
/*04c0*/  LDS R31, [R21] ;
/*04d0*/  LDS R32, [R20] ;
/*04e0*/  LDS R33, [R19] ;
/*04f0*/  LDS R34, [R18] ;
/*0500*/  LDS R35, [R17] ;
/*0510*/  LDS R36, [R16] ;
/*0520*/  LDS R37, [R7] ;
/*0530*/  LDS R8, [R22] ;
/*0540*/  LDS R9, [R21] ;
/*0550*/  LDS R10, [R20] ;
/*0560*/  LDS R11, [R19] ;
/*0570*/  LDS R12, [R18] ;
/*0580*/  LDS R13, [R17] ;
/*0590*/  LDS R14, [R16] ;
/*05a0*/  LDS R4, [R7] ;
/*05b0*/  LDS R8, [R22] ;
/*05c0*/  LDS R9, [R21] ;
/*05d0*/  LDS R10, [R20] ;
/*05e0*/  LDS R11, [R19] ;
/*05f0*/  LDS R12, [R18] ;
/*0600*/  LDS R13, [R17] ;
/*0610*/  LDS R14, [R16] ;
/*0620*/  LDS R23, [R7] ;
/*0630*/  LDS R24, [R22] ;
/*0640*/  LDS R25, [R21] ;
/*0650*/  LDS R26, [R20] ;
/*0660*/  LDS R27, [R19] ;
/*0670*/  LDS R28, [R18] ;
/*0680*/  LDS R29, [R17] ;
/*0690*/  LDS R15, [R16] ;
/*06a0*/  LDS R14, [R7] ;
/*06b0*/  LDS R13, [R22] ;
/*06c0*/  LDS R12, [R21] ;
/*06d0*/  LDS R11, [R20] ;
/*06e0*/  LDS R10, [R19] ;
/*06f0*/  LDS R9, [R18] ;
/*0700*/  LDS R8, [R17] ;
/*0710*/  LDS R4, [R16] ;
/*0720*/  @P1 BRA 0x300 ;
```

### warp scheduling policy -- 1 warp per sub-core

```
kernel              warp_scheduling_w1
mechanism           a sub-core issues one instruction per cycle from one of its eligible warps, so a warp's own instruction rate is what one instruction occupies the sub-core for multiplied by the number of warps competing for those slots, until that product is shorter than the dependence it is waiting on
owning spec         spec-04 section 4
measured            cycles per FFMA issued by one warp of a dependent chain, by warps per sub-core = 4.146, bound spread 0.0001 over 15 repetitions [ada-measured]
expected            cycles per FFMA issued by one warp of a dependent chain, by warps per sub-core = 4.14 [ada-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0001
interval            67923.0000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              69 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  MOV R8, RZ ;
/*0160*/  MOV R17, R5 ;
/*0170*/  FFMA R7, R5, R17, R6 ;
/*0180*/  IADD3 R8, R8, 0x1, RZ ;
/*0190*/  FFMA R7, R5, R7, R6 ;
/*01a0*/  ISETP.NE.AND P1, PT, R8, 0x100, PT ;
/*01b0*/  FFMA R7, R5, R7, R6 ;
/*01c0*/  FFMA R7, R5, R7, R6 ;
/*01d0*/  FFMA R7, R5, R7, R6 ;
/*01e0*/  FFMA R7, R5, R7, R6 ;
/*01f0*/  FFMA R7, R5, R7, R6 ;
/*0200*/  FFMA R7, R5, R7, R6 ;
/*0210*/  FFMA R7, R5, R7, R6 ;
/*0220*/  FFMA R7, R5, R7, R6 ;
/*0230*/  FFMA R7, R5, R7, R6 ;
/*0240*/  FFMA R7, R5, R7, R6 ;
/*0250*/  FFMA R7, R5, R7, R6 ;
/*0260*/  FFMA R7, R5, R7, R6 ;
/*0270*/  FFMA R7, R5, R7, R6 ;
/*0280*/  FFMA R7, R5, R7, R6 ;
/*0290*/  FFMA R7, R5, R7, R6 ;
/*02a0*/  FFMA R7, R5, R7, R6 ;
/*02b0*/  FFMA R7, R5, R7, R6 ;
/*02c0*/  FFMA R7, R5, R7, R6 ;
/*02d0*/  FFMA R7, R5, R7, R6 ;
/*02e0*/  FFMA R7, R5, R7, R6 ;
/*02f0*/  FFMA R7, R5, R7, R6 ;
/*0300*/  FFMA R7, R5, R7, R6 ;
/*0310*/  FFMA R7, R5, R7, R6 ;
/*0320*/  FFMA R7, R5, R7, R6 ;
/*0330*/  FFMA R7, R5, R7, R6 ;
/*0340*/  FFMA R7, R5, R7, R6 ;
/*0350*/  FFMA R7, R5, R7, R6 ;
/*0360*/  FFMA R7, R5, R7, R6 ;
/*0370*/  FFMA R7, R5, R7, R6 ;
/*0380*/  FFMA R7, R5, R7, R6 ;
/*0390*/  FFMA R7, R5, R7, R6 ;
/*03a0*/  FFMA R7, R5, R7, R6 ;
/*03b0*/  FFMA R7, R5, R7, R6 ;
/*03c0*/  FFMA R7, R5, R7, R6 ;
/*03d0*/  FFMA R7, R5, R7, R6 ;
/*03e0*/  FFMA R7, R5, R7, R6 ;
/*03f0*/  FFMA R7, R5, R7, R6 ;
/*0400*/  FFMA R7, R5, R7, R6 ;
/*0410*/  FFMA R7, R5, R7, R6 ;
/*0420*/  FFMA R7, R5, R7, R6 ;
/*0430*/  FFMA R7, R5, R7, R6 ;
/*0440*/  FFMA R7, R5, R7, R6 ;
/*0450*/  FFMA R7, R5, R7, R6 ;
/*0460*/  FFMA R7, R5, R7, R6 ;
/*0470*/  FFMA R7, R5, R7, R6 ;
/*0480*/  FFMA R7, R5, R7, R6 ;
/*0490*/  FFMA R7, R5, R7, R6 ;
/*04a0*/  FFMA R7, R5, R7, R6 ;
/*04b0*/  FFMA R7, R5, R7, R6 ;
/*04c0*/  FFMA R7, R5, R7, R6 ;
/*04d0*/  FFMA R7, R5, R7, R6 ;
/*04e0*/  FFMA R7, R5, R7, R6 ;
/*04f0*/  FFMA R7, R5, R7, R6 ;
/*0500*/  FFMA R7, R5, R7, R6 ;
/*0510*/  FFMA R7, R5, R7, R6 ;
/*0520*/  FFMA R7, R5, R7, R6 ;
/*0530*/  FFMA R7, R5, R7, R6 ;
/*0540*/  FFMA R7, R5, R7, R6 ;
/*0550*/  FFMA R7, R5, R7, R6 ;
/*0560*/  FFMA R7, R5, R7, R6 ;
/*0570*/  FFMA R7, R5, R7, R6 ;
/*0580*/  FFMA R17, R5, R7, R6 ;
/*0590*/  @P1 BRA 0x170 ;
```

### warp scheduling policy -- 2 warps per sub-core

```
kernel              warp_scheduling_w2
mechanism           a sub-core issues one instruction per cycle from one of its eligible warps, so a warp's own instruction rate is what one instruction occupies the sub-core for multiplied by the number of warps competing for those slots, until that product is shorter than the dependence it is waiting on
owning spec         spec-04 section 4
measured            cycles per FFMA issued by one warp of a dependent chain, by warps per sub-core = 4.182, bound spread 0.0007 over 15 repetitions [ada-measured]
expected            cycles per FFMA issued by one warp of a dependent chain, by warps per sub-core = 4.14 [ada-measured]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0007
interval            68515.5000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              69 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  MOV R8, RZ ;
/*0160*/  MOV R17, R5 ;
/*0170*/  FFMA R7, R5, R17, R6 ;
/*0180*/  IADD3 R8, R8, 0x1, RZ ;
/*0190*/  FFMA R7, R5, R7, R6 ;
/*01a0*/  ISETP.NE.AND P1, PT, R8, 0x100, PT ;
/*01b0*/  FFMA R7, R5, R7, R6 ;
/*01c0*/  FFMA R7, R5, R7, R6 ;
/*01d0*/  FFMA R7, R5, R7, R6 ;
/*01e0*/  FFMA R7, R5, R7, R6 ;
/*01f0*/  FFMA R7, R5, R7, R6 ;
/*0200*/  FFMA R7, R5, R7, R6 ;
/*0210*/  FFMA R7, R5, R7, R6 ;
/*0220*/  FFMA R7, R5, R7, R6 ;
/*0230*/  FFMA R7, R5, R7, R6 ;
/*0240*/  FFMA R7, R5, R7, R6 ;
/*0250*/  FFMA R7, R5, R7, R6 ;
/*0260*/  FFMA R7, R5, R7, R6 ;
/*0270*/  FFMA R7, R5, R7, R6 ;
/*0280*/  FFMA R7, R5, R7, R6 ;
/*0290*/  FFMA R7, R5, R7, R6 ;
/*02a0*/  FFMA R7, R5, R7, R6 ;
/*02b0*/  FFMA R7, R5, R7, R6 ;
/*02c0*/  FFMA R7, R5, R7, R6 ;
/*02d0*/  FFMA R7, R5, R7, R6 ;
/*02e0*/  FFMA R7, R5, R7, R6 ;
/*02f0*/  FFMA R7, R5, R7, R6 ;
/*0300*/  FFMA R7, R5, R7, R6 ;
/*0310*/  FFMA R7, R5, R7, R6 ;
/*0320*/  FFMA R7, R5, R7, R6 ;
/*0330*/  FFMA R7, R5, R7, R6 ;
/*0340*/  FFMA R7, R5, R7, R6 ;
/*0350*/  FFMA R7, R5, R7, R6 ;
/*0360*/  FFMA R7, R5, R7, R6 ;
/*0370*/  FFMA R7, R5, R7, R6 ;
/*0380*/  FFMA R7, R5, R7, R6 ;
/*0390*/  FFMA R7, R5, R7, R6 ;
/*03a0*/  FFMA R7, R5, R7, R6 ;
/*03b0*/  FFMA R7, R5, R7, R6 ;
/*03c0*/  FFMA R7, R5, R7, R6 ;
/*03d0*/  FFMA R7, R5, R7, R6 ;
/*03e0*/  FFMA R7, R5, R7, R6 ;
/*03f0*/  FFMA R7, R5, R7, R6 ;
/*0400*/  FFMA R7, R5, R7, R6 ;
/*0410*/  FFMA R7, R5, R7, R6 ;
/*0420*/  FFMA R7, R5, R7, R6 ;
/*0430*/  FFMA R7, R5, R7, R6 ;
/*0440*/  FFMA R7, R5, R7, R6 ;
/*0450*/  FFMA R7, R5, R7, R6 ;
/*0460*/  FFMA R7, R5, R7, R6 ;
/*0470*/  FFMA R7, R5, R7, R6 ;
/*0480*/  FFMA R7, R5, R7, R6 ;
/*0490*/  FFMA R7, R5, R7, R6 ;
/*04a0*/  FFMA R7, R5, R7, R6 ;
/*04b0*/  FFMA R7, R5, R7, R6 ;
/*04c0*/  FFMA R7, R5, R7, R6 ;
/*04d0*/  FFMA R7, R5, R7, R6 ;
/*04e0*/  FFMA R7, R5, R7, R6 ;
/*04f0*/  FFMA R7, R5, R7, R6 ;
/*0500*/  FFMA R7, R5, R7, R6 ;
/*0510*/  FFMA R7, R5, R7, R6 ;
/*0520*/  FFMA R7, R5, R7, R6 ;
/*0530*/  FFMA R7, R5, R7, R6 ;
/*0540*/  FFMA R7, R5, R7, R6 ;
/*0550*/  FFMA R7, R5, R7, R6 ;
/*0560*/  FFMA R7, R5, R7, R6 ;
/*0570*/  FFMA R7, R5, R7, R6 ;
/*0580*/  FFMA R17, R5, R7, R6 ;
/*0590*/  @P1 BRA 0x170 ;
```

### warp scheduling policy -- 4 warps per sub-core

```
kernel              warp_scheduling_w4
mechanism           a sub-core issues one instruction per cycle from one of its eligible warps, so a warp's own instruction rate is what one instruction occupies the sub-core for multiplied by the number of warps competing for those slots, until that product is shorter than the dependence it is waiting on
owning spec         spec-04 section 4
measured            cycles per FFMA issued by one warp of a dependent chain, by warps per sub-core = 7.992, bound spread 0.0008 over 15 repetitions [ada-measured]
expected            cycles per FFMA issued by one warp of a dependent chain, by warps per sub-core = 8 [sass-derived]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0008
interval            130938.5000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              69 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  MOV R8, RZ ;
/*0160*/  MOV R17, R5 ;
/*0170*/  FFMA R7, R5, R17, R6 ;
/*0180*/  IADD3 R8, R8, 0x1, RZ ;
/*0190*/  FFMA R7, R5, R7, R6 ;
/*01a0*/  ISETP.NE.AND P1, PT, R8, 0x100, PT ;
/*01b0*/  FFMA R7, R5, R7, R6 ;
/*01c0*/  FFMA R7, R5, R7, R6 ;
/*01d0*/  FFMA R7, R5, R7, R6 ;
/*01e0*/  FFMA R7, R5, R7, R6 ;
/*01f0*/  FFMA R7, R5, R7, R6 ;
/*0200*/  FFMA R7, R5, R7, R6 ;
/*0210*/  FFMA R7, R5, R7, R6 ;
/*0220*/  FFMA R7, R5, R7, R6 ;
/*0230*/  FFMA R7, R5, R7, R6 ;
/*0240*/  FFMA R7, R5, R7, R6 ;
/*0250*/  FFMA R7, R5, R7, R6 ;
/*0260*/  FFMA R7, R5, R7, R6 ;
/*0270*/  FFMA R7, R5, R7, R6 ;
/*0280*/  FFMA R7, R5, R7, R6 ;
/*0290*/  FFMA R7, R5, R7, R6 ;
/*02a0*/  FFMA R7, R5, R7, R6 ;
/*02b0*/  FFMA R7, R5, R7, R6 ;
/*02c0*/  FFMA R7, R5, R7, R6 ;
/*02d0*/  FFMA R7, R5, R7, R6 ;
/*02e0*/  FFMA R7, R5, R7, R6 ;
/*02f0*/  FFMA R7, R5, R7, R6 ;
/*0300*/  FFMA R7, R5, R7, R6 ;
/*0310*/  FFMA R7, R5, R7, R6 ;
/*0320*/  FFMA R7, R5, R7, R6 ;
/*0330*/  FFMA R7, R5, R7, R6 ;
/*0340*/  FFMA R7, R5, R7, R6 ;
/*0350*/  FFMA R7, R5, R7, R6 ;
/*0360*/  FFMA R7, R5, R7, R6 ;
/*0370*/  FFMA R7, R5, R7, R6 ;
/*0380*/  FFMA R7, R5, R7, R6 ;
/*0390*/  FFMA R7, R5, R7, R6 ;
/*03a0*/  FFMA R7, R5, R7, R6 ;
/*03b0*/  FFMA R7, R5, R7, R6 ;
/*03c0*/  FFMA R7, R5, R7, R6 ;
/*03d0*/  FFMA R7, R5, R7, R6 ;
/*03e0*/  FFMA R7, R5, R7, R6 ;
/*03f0*/  FFMA R7, R5, R7, R6 ;
/*0400*/  FFMA R7, R5, R7, R6 ;
/*0410*/  FFMA R7, R5, R7, R6 ;
/*0420*/  FFMA R7, R5, R7, R6 ;
/*0430*/  FFMA R7, R5, R7, R6 ;
/*0440*/  FFMA R7, R5, R7, R6 ;
/*0450*/  FFMA R7, R5, R7, R6 ;
/*0460*/  FFMA R7, R5, R7, R6 ;
/*0470*/  FFMA R7, R5, R7, R6 ;
/*0480*/  FFMA R7, R5, R7, R6 ;
/*0490*/  FFMA R7, R5, R7, R6 ;
/*04a0*/  FFMA R7, R5, R7, R6 ;
/*04b0*/  FFMA R7, R5, R7, R6 ;
/*04c0*/  FFMA R7, R5, R7, R6 ;
/*04d0*/  FFMA R7, R5, R7, R6 ;
/*04e0*/  FFMA R7, R5, R7, R6 ;
/*04f0*/  FFMA R7, R5, R7, R6 ;
/*0500*/  FFMA R7, R5, R7, R6 ;
/*0510*/  FFMA R7, R5, R7, R6 ;
/*0520*/  FFMA R7, R5, R7, R6 ;
/*0530*/  FFMA R7, R5, R7, R6 ;
/*0540*/  FFMA R7, R5, R7, R6 ;
/*0550*/  FFMA R7, R5, R7, R6 ;
/*0560*/  FFMA R7, R5, R7, R6 ;
/*0570*/  FFMA R7, R5, R7, R6 ;
/*0580*/  FFMA R17, R5, R7, R6 ;
/*0590*/  @P1 BRA 0x170 ;
```

### warp scheduling policy -- 8 warps per sub-core

```
kernel              warp_scheduling_w8
mechanism           a sub-core issues one instruction per cycle from one of its eligible warps, so a warp's own instruction rate is what one instruction occupies the sub-core for multiplied by the number of warps competing for those slots, until that product is shorter than the dependence it is waiting on
owning spec         spec-04 section 4
measured            cycles per FFMA issued by one warp of a dependent chain, by warps per sub-core = 15.930, bound spread 0.0022 over 15 repetitions [ada-measured]
expected            cycles per FFMA issued by one warp of a dependent chain, by warps per sub-core = 16 [sass-derived]
repetitions         15 kept, 0 discarded on clock movement
dispersion          0.0022
interval            260996.0000 cycles over 16384 operations and 256 passes
co-residency        peak 1 CTA per SM, declared one-cta
region              69 instructions between the two clock reads
```

Region SASS as read from the binary this run executed:

```
/*0150*/  MOV R8, RZ ;
/*0160*/  MOV R17, R5 ;
/*0170*/  FFMA R7, R5, R17, R6 ;
/*0180*/  IADD3 R8, R8, 0x1, RZ ;
/*0190*/  FFMA R7, R5, R7, R6 ;
/*01a0*/  ISETP.NE.AND P1, PT, R8, 0x100, PT ;
/*01b0*/  FFMA R7, R5, R7, R6 ;
/*01c0*/  FFMA R7, R5, R7, R6 ;
/*01d0*/  FFMA R7, R5, R7, R6 ;
/*01e0*/  FFMA R7, R5, R7, R6 ;
/*01f0*/  FFMA R7, R5, R7, R6 ;
/*0200*/  FFMA R7, R5, R7, R6 ;
/*0210*/  FFMA R7, R5, R7, R6 ;
/*0220*/  FFMA R7, R5, R7, R6 ;
/*0230*/  FFMA R7, R5, R7, R6 ;
/*0240*/  FFMA R7, R5, R7, R6 ;
/*0250*/  FFMA R7, R5, R7, R6 ;
/*0260*/  FFMA R7, R5, R7, R6 ;
/*0270*/  FFMA R7, R5, R7, R6 ;
/*0280*/  FFMA R7, R5, R7, R6 ;
/*0290*/  FFMA R7, R5, R7, R6 ;
/*02a0*/  FFMA R7, R5, R7, R6 ;
/*02b0*/  FFMA R7, R5, R7, R6 ;
/*02c0*/  FFMA R7, R5, R7, R6 ;
/*02d0*/  FFMA R7, R5, R7, R6 ;
/*02e0*/  FFMA R7, R5, R7, R6 ;
/*02f0*/  FFMA R7, R5, R7, R6 ;
/*0300*/  FFMA R7, R5, R7, R6 ;
/*0310*/  FFMA R7, R5, R7, R6 ;
/*0320*/  FFMA R7, R5, R7, R6 ;
/*0330*/  FFMA R7, R5, R7, R6 ;
/*0340*/  FFMA R7, R5, R7, R6 ;
/*0350*/  FFMA R7, R5, R7, R6 ;
/*0360*/  FFMA R7, R5, R7, R6 ;
/*0370*/  FFMA R7, R5, R7, R6 ;
/*0380*/  FFMA R7, R5, R7, R6 ;
/*0390*/  FFMA R7, R5, R7, R6 ;
/*03a0*/  FFMA R7, R5, R7, R6 ;
/*03b0*/  FFMA R7, R5, R7, R6 ;
/*03c0*/  FFMA R7, R5, R7, R6 ;
/*03d0*/  FFMA R7, R5, R7, R6 ;
/*03e0*/  FFMA R7, R5, R7, R6 ;
/*03f0*/  FFMA R7, R5, R7, R6 ;
/*0400*/  FFMA R7, R5, R7, R6 ;
/*0410*/  FFMA R7, R5, R7, R6 ;
/*0420*/  FFMA R7, R5, R7, R6 ;
/*0430*/  FFMA R7, R5, R7, R6 ;
/*0440*/  FFMA R7, R5, R7, R6 ;
/*0450*/  FFMA R7, R5, R7, R6 ;
/*0460*/  FFMA R7, R5, R7, R6 ;
/*0470*/  FFMA R7, R5, R7, R6 ;
/*0480*/  FFMA R7, R5, R7, R6 ;
/*0490*/  FFMA R7, R5, R7, R6 ;
/*04a0*/  FFMA R7, R5, R7, R6 ;
/*04b0*/  FFMA R7, R5, R7, R6 ;
/*04c0*/  FFMA R7, R5, R7, R6 ;
/*04d0*/  FFMA R7, R5, R7, R6 ;
/*04e0*/  FFMA R7, R5, R7, R6 ;
/*04f0*/  FFMA R7, R5, R7, R6 ;
/*0500*/  FFMA R7, R5, R7, R6 ;
/*0510*/  FFMA R7, R5, R7, R6 ;
/*0520*/  FFMA R7, R5, R7, R6 ;
/*0530*/  FFMA R7, R5, R7, R6 ;
/*0540*/  FFMA R7, R5, R7, R6 ;
/*0550*/  FFMA R7, R5, R7, R6 ;
/*0560*/  FFMA R7, R5, R7, R6 ;
/*0570*/  FFMA R7, R5, R7, R6 ;
/*0580*/  FFMA R17, R5, R7, R6 ;
/*0590*/  @P1 BRA 0x170 ;
```

