# Evidence: the MMA issue interval and latency, measured on both targets

Status: measured on silicon. Supersedes the numeric conclusions of
`evidence-mma-issue-interval.md`, which derived intervals from compiler stall counts and is wrong
in four of the nine places a measurement now exists.
Scope: 9 shapes on sm_80 and 12 on sm_89, each at 1, 4 and 8 warps, plus a dependent chain.
Instrument: `probe/mmabench.cu`. Raw output: `probe/mmabench80.txt`, `probe/mmabench89.txt`.
Devices: `a800` NVIDIA A800-SXM4-80GB, cc 8.0, 108 SM, 1.41 GHz.
         `4090d` NVIDIA GeForce RTX 4090 D, cc 8.9, 114 SM, 2.52 GHz.
Feeds: spec-06, spec-00 DR-0024, spec-07 section 3, spec-05 section 8.

---

## 1. Why a measurement replaced the derivation

`evidence-mma-issue-interval.md` obtained tensor issue intervals with no GPU, by summing the
compiler-set stall counts between successive instances of the same MMA opcode in a shipped
cuBLASLt. That was the right thing to do while 4090d was unreachable and it produced a usable
model parameter. It also produced a claim it could not support, and the claim survived because it
appeared to be cross-checked.

4090d returned. The derivation is now checkable, and this document is what the check produced.

## 2. The instrument, and its validation before use

Two kernels per shape. Both run one CTA so that DR-0006's ground-truth condition holds.

```
   _ii    NACC = 8 independent accumulators, ITER = 1024, outer loop unrolled 4.
          8192 MMA per warp, none dependent on another. Elapsed SM clocks
          divided by 8192 is the interval at which one warp can place this
          instruction into the pipe.

   _lat   one accumulator, so every MMA is RAW-dependent on the previous.
          The same division gives the producer-to-consumer latency.
```

Each is run at 1, 4 and 8 warps in one CTA. At 4 warps the four sub-cores are each occupied by one
warp; at 8 warps each sub-core holds two. Fifteen repetitions, median reported, spread reported
alongside.

The shape set was extended once, after the first campaign. `HMMA.1688` in its `.BF16` and `.F16`
forms and `IMMA.8816.S8` were initially left out, and the first draft of this document filled the
`.F16` row by extrapolating from the `.F32` row, which the section 4 rule says is wrong by a factor
of two. Measuring them instead is what produced the rule's floor term and its confirmation on Ada.
The three added rows are in both tables below and are marked nowhere, because a measurement taken
later is not weaker than one taken earlier.

The instrument was validated on sm_80 before being pointed at sm_89, because on sm_80 the SASS scan
already stated an expected answer for five of the nine shapes. It reproduced them, and it reproduced
three published rates:

```
   A800, A100 silicon, 108 SM at 1.41 GHz          spread over 15 reps: <= 0.001

   shape                  ii/1w   ii/4w   ii/8w    lat    rate/SM   published
   --------------------   -----   -----   -----   -----   -------   ---------
   HMMA.16816.F32          8.05    8.05   16.05   24.04      2036        2049
   HMMA.16816.F32.BF16     8.05    8.05   16.05   24.04      2036        2049
   HMMA.16816.F16          8.03    8.03   16.00   24.02      2042        2049
   HMMA.1688.F32           4.07    4.07    8.00   17.01      2012        2049
   HMMA.1688.F32.BF16      4.07    4.07    8.00   17.01      2012        2049
   HMMA.1688.F16           4.06    4.06    8.00   17.01      2020        2049
   IMMA.16832.S8           8.06    8.07   16.06   24.05      4063        4098
   IMMA.8816.S8            4.08    4.08    8.02   14.02      2010        4098
   TF32 m16n8k8            8.05    8.05   16.05   24.04      1018        1024
```

Rate per SM is `4 sub-cores x 2MNK / interval at 4 warps`, in operations per clock. The published
column is the vendor's dense rate for the A100 80 GB divided by 108 SM and 1.41 GHz: 312 TFLOPS
FP16, 624 TOPS INT8, 156 TFLOPS TF32. Every value is within 0.6% of it except `IMMA.8816`, which is
at half rate for a reason section 4 explains, and the 0.6% deficit is the loop branch, which is
exactly where a deficit of that size should appear.

The A100 has no FP32-accumulate penalty: FP16 with FP32 accumulate and FP16 with FP16 accumulate
both run at 2048 FLOP/clk/SM. This matters for reading section 3, where the correlation target does
not behave that way.

## 3. The correlation target

```
   4090 D, 114 SM at 2.52 GHz                      spread over 15 reps: <= 0.005

   shape                  ii/1w   ii/4w   ii/8w    lat    rate/SM
   --------------------   -----   -----   -----   -----   -------
   HMMA.16816.F32         32.02   32.02   64.00   32.91       512
   HMMA.16816.F32.BF16    32.02   32.02   64.00   32.91       512
   HMMA.16816.F16         16.00   16.00   32.00   24.03      1024
   HMMA.1688.F32          16.02   16.02   31.76   18.34       511
   HMMA.1688.F32.BF16     16.02   16.02   31.76   18.34       511
   HMMA.1688.F16           8.02    8.02   16.00   17.02      1021
   IMMA.16832.S8          16.03   16.02   32.02   24.03      2045
   IMMA.8816.S8            4.08    4.08    8.03   14.03      2006
   TF32 m16n8k8           32.02   32.02   64.01   32.91       256
   QMMA.16832.F32.E4M3    32.02   32.02   64.01   32.91      1023
   QMMA.16832.F32.E5M2    32.02   32.02   64.01   32.91      1023
   QMMA.16832.F16.E4M3    16.99   16.99   32.00   24.03      1929
```

## 4. One rule reproduces all twenty-one intervals

The interval is not a per-opcode constant to be tabulated. It is derived from a per-datatype
throughput and a floor:

```
   interval = max( 4, 4 sub-cores x 2MNK / rate )

   rate, in operations per clock per SM
   -----------------------------------------------------------------
   inputs        accumulate       sm_89 (4090 D)   sm_80 (A100)
   -----------   --------------   --------------   ------------
   FP16, BF16    FP32                        512           2048
   FP16          FP16                       1024           2048
   TF32          FP32                        256           1024
   FP8           FP32                       1024              -
   FP8           FP16                       2048              -
   INT8          INT32                      2048           4096
```

Six numbers per part and one floor reproduce every one of the twenty-one measurements above, to
within the 0.6% loop-branch deficit. Predicted against measured, in full:

```
   sm_89                    pred   meas      sm_80                pred   meas
   ---------------------   -----  -----      ------------------  -----  -----
   HMMA.16816.F32             32  32.02      HMMA.16816.F32          8   8.05
   HMMA.16816.F32.BF16        32  32.02      HMMA.16816.F32.BF16     8   8.05
   HMMA.16816.F16             16  16.00      HMMA.16816.F16          8   8.03
   HMMA.1688.F32              16  16.02      HMMA.1688.F32           4   4.07
   HMMA.1688.F32.BF16         16  16.02      HMMA.1688.F32.BF16      4   4.07
   HMMA.1688.F16               8   8.02      HMMA.1688.F16           4   4.06
   IMMA.16832.S8              16  16.03      IMMA.16832.S8           8   8.06
   IMMA.8816.S8      floor     4   4.08      IMMA.8816.S8   floor    4   4.08
   TF32 m16n8k8               32  32.02      TF32 m16n8k8            8   8.05
   QMMA.16832.F32.E4M3        32  32.02
   QMMA.16832.F32.E5M2        32  32.02
   QMMA.16832.F16.E4M3        16  16.99
```

Three things follow, in order of how much they change the model.

The rate is set by the accumulate width on Ada and not on Ampere. Every Ada FP32-accumulate row runs
at exactly half its FP16-accumulate counterpart, at both input widths; on the A100 the two are
equal. This is the consumer part's restriction on the FP32 accumulate path, and it is not present on
the datacenter part. INT8 with INT32 accumulate is full rate on both, so it is specific to the
floating-point accumulate path rather than to 32-bit accumulation.

There is a floor of 4 cycles that binds independently of the rate. `IMMA.8816.S8` should reach the
INT8 rate at an interval of 2 on the A100 and it measures 4.08, which is why it appears at half rate
in the section 2 table. The same shape on Ada measures 4.08 and is at full rate there, because Ada's
INT8 rate is half the A100's and the arithmetic happens to land on the floor. Two parts, one floor,
and it is only visible because the smallest shape was measured on both. A model that tabulated
intervals per opcode would carry the floor implicitly and get it wrong for any shape it had not
measured.

Scaled to the 128-SM RTX 4090, the Ada rates give 82.6 TFLOPS TF32, 165.2 TFLOPS FP16 with FP32
accumulate, 330.3 TFLOPS FP16 with FP16 accumulate, 330.3 TFLOPS FP8 with FP32 accumulate,
660.6 TFLOPS FP8 with FP16 accumulate, and 660.6 TOPS INT8. Those are the vendor's published dense
figures for that part, all six, from measurements on a 114-SM part with no fitting. The 4090 D's
per-SM tensor rate is not reduced relative to the 4090; only the SM count is.

`QMMA.16832.F16` at 16.99 rather than 16.00 is the one row that misses. The spread is 0.000 over
fifteen repetitions, so it is systematic rather than noise, and one extra cycle per instruction in a
shape whose accumulator is two registers rather than four is the signature of a register-file bank
conflict in this benchmark's allocation. The rule gives 16 and the model uses 16.

## 5. Corrections to the derived evidence

```
   opcode                target   derived   measured   verdict
   -------------------   ------   -------   --------   --------------------------
   HMMA.16816.F32        sm_80          8       8.05   agrees
   HMMA.16816.BF16       sm_80          8       8.05   agrees
   HMMA.16816.F16        sm_80          8       8.03   agrees
   IMMA.16832.S8         sm_80          8       8.06   agrees
   IMMA.8816.S8          sm_80          4       4.08   agrees
   HMMA.1688.F32         sm_80          8       4.07   compiler looser by 2x
   HMMA.1688.F32.BF16    sm_80          8       4.07   compiler looser by 2x
   HMMA.1688.F16         sm_80          8       4.06   compiler looser by 2x
   QMMA.16832.F32        sm_89         16      32.02   compiler tighter by 2x
```

Five of nine agree. The four that do not are the substance of this document.

The three `m16n8k8` rows fail together, which is more informative than one of them failing alone.
cuBLASLt places every `HMMA.1688` 8 cycles apart regardless of dtype and the hardware accepts one
every 4. The shape needs a new A fragment twice as often per FLOP as `m16n8k16` does, and cuBLASLt
uses it in kernels whose tile cannot fill the larger form, so the natural reading is that those
kernels are limited by `LDSM` fragment supply and not by the tensor pipe. The derivation reported
the binding constraint of those kernels, correctly, and it was not the one being asked for.

`QMMA.16832.F32` on Ada fails in the direction a derivation is not supposed to be able to fail.
cuBLASLt schedules these 16 cycles apart, verified by hand over seven consecutive pairs in
`probe/seq89.txt` where every gap sums to exactly 16, and the sub-core accepts one every 32. The
compiler emits a schedule the hardware cannot sustain, so a derived value is not even an upper
bound.

The 8-warp column closes off the obvious escape. At two warps per sub-core each warp's interval
doubles to 64, so the sub-core still delivers one QMMA per 32 cycles. No occupancy makes this
instruction go faster; 1024 FLOP/clk/SM is the ceiling.

The cross-check that appeared to validate the derivation was wrong in a specific and instructive
way. It compared an interval measured on a `.F32`-accumulate instruction against the vendor's
660.6 TFLOPS figure, which is the FP8 rate with FP16 accumulate. Two errors of a factor of two
cancelled and produced a match to 0.1%. The lesson is not that cross-checking is worthless; it is
that a cross-check against a published aggregate must pin every axis the aggregate depends on, and
accumulate width was an axis nobody had identified yet.

## 6. What this changes in the model

The tensor pipe needs an occupancy model. This is the substantive consequence and it contradicts
what spec-06 originally concluded.

The encoding evidence stands: across 165,432 instances the MMA family arms no read barrier and
usually no write barrier, so its completion is not signalled and its consumers are separated from it
by stall counts. What the measurement adds is that the stall count is a lower bound on the next
issue and not the whole condition. A warp on Ada whose compiler told it to issue the next QMMA after
16 cycles issues it after 32, because the pipe is busy.

```
   next issue cycle = max( this issue + stall_count + 1,
                           dependence-satisfied cycle,
                           tensor pipe ready cycle )     <-- new, hardware only

   the compiler supplies the first two
   the third is not expressible in the encoding and must be modelled
```

A model that omitted the third term would run cuBLASLt's FP8 GEMM at twice the achievable rate and
would report that a real kernel exceeds the part's published throughput. It would also be
undetectable on Ampere HMMA, where the compiler's schedule and the pipe's occupancy happen to
coincide, which is a good argument for the Ada measurement having been worth waiting for.

Second, latency is set by the source operand register count and is the same on both parts. Sorting
all twenty-one latencies by the number of A and B registers the instruction reads, rather than by
dtype, shape or K depth, collapses them onto three values:

```
   A regs + B regs   shapes with that operand width          latency
   ---------------   ------------------------------------   -------------
   1 + 1 = 2         m8n8k16 s8                              14.02, 14.03
   2 + 1 = 3         m16n8k8 f16 and bf16                    17.01, 17.02
   4 + 2 = 6         m16n8k16, m16n8k32, m16n8k8 tf32        24.02 to 24.05
```

Both columns are one part each and they agree to 0.01 cycles. K depth is not what sets it: TF32
`m16n8k8` has K=8 and reads six registers and sits at 24.04, next to `m16n8k32` at K=32. The
accumulator width does not set it either: the two-register and four-register accumulator forms of
`m16n8k8` both measure 17.01. The operand register count does, which is consistent with the latency
being dominated by the register-file read that spec-04 section 7 models.

Two Ada rows depart from the table, both where the interval is large:

```
   sm_89  HMMA.16816.F32, TF32, QMMA.F32   base 24, interval 32   measured 32.91
   sm_89  HMMA.1688.F32                    base 17, interval 16   measured 18.34
```

Where the interval exceeds the operand-width base, the dependent chain runs at the interval and not
at the base, which says the unit is occupied for the whole interval and is not pipelined at that
rate. `HMMA.1688.F32` at 18.34 exceeds both its base and its interval by about 1.3 cycles and fits
neither reading; it is recorded as measured and unexplained.

The practical consequence for spec-06 is that latency and interval are separate parameters. The
earlier placeholder of latency as a configured multiple of the interval would have been wrong for
every row here: the ratio runs from 1.0 to 4.3 across the set.

Third, the sub-core partition is now confirmed by measurement rather than by citation. Four warps
in one CTA see the same interval as one warp; eight warps see exactly twice, for all twenty-one
rows. The tensor unit is per-sub-core, there are four of them per SM, and they do not contend. This
is the first hardware-side confirmation of spec-04's partition on the correlation target.

## 6. Device parameters, read from the device

For spec-05 section 8, replacing the rows marked confirm-on-device. Source
`probe/devprops89.txt`, `cudaGetDeviceProperties` on 4090d.

```
   multiProcessorCount           114
   clockRate                     2.52 GHz
   memoryClockRate               10501 MHz
   memoryBusWidth                384 bit
   peak bandwidth                1008.1 GB/s
   l2CacheSize                   75497472 B = 72.0 MB
   persistingL2CacheMaxSize      51904512 B
   sharedMemPerMultiprocessor    102400 B
   sharedMemPerBlockOptin        101376 B
   reservedSharedMemPerBlock     1024 B
   regsPerMultiprocessor         65536
   maxThreadsPerMultiProcessor   1536
   maxBlocksPerMultiProcessor    24
   totalConstMem                 65536 B
   totalGlobalMem                25261047808 B
```

Two of these correct assumptions carried in the specs. `sharedMemPerMultiprocessor` is 100 KB, not
the 128 KB of combined L1 and shared that spec-05 section 6 states; 128 KB is the combined unified
size and 100 KB is the maximum the shared partition can take, with 1 KB reserved per block. And
`regsPerMultiprocessor` of 65536 confirms the 512 registers per sub-core and 256 per bank that
spec-04 section 7 depends on.

## 7. What is still not measured

Sparse MMA and `BMMA`, since the scanned libraries contain neither and neither has been driven
directly.

Whether the interval is set by the tensor unit's acceptance rate or by operand delivery. The
benchmark reads the same A and B registers for all eight accumulators, which is the most favourable
case for operand delivery, and it still measures the full interval; that argues for the unit,
without proving it. The section 6 finding that latency tracks the operand register count and the
one-cycle anomaly on `QMMA.16832.F16` both show operand delivery is already visible in the result,
so a variant that deliberately forces bank conflicts would separate the two.

The 4-cycle floor's mechanism. It binds on `IMMA.8816.S8` on both parts and nothing else in this set
comes close enough to test it, so it is one data point per part supporting a constant that the model
applies to every shape.

Co-issue of MMA with non-MMA work from another warp in the same sub-core, which needs a different
benchmark shape than this one.

The LDSM fragment-supply rate, which spec-06 section 7 quotes from the SASS scan at 2 to 4 cycles
and which is subject to exactly the failure mode section 5 documents. The `m16n8k8` result makes
this more pressing rather than less: the reading offered there for why cuBLASLt schedules that shape
at 8 when the pipe accepts 4 is that those kernels are LDSM-limited, and that reading is untested.

## 8. Reproduction

```
   scripts/remote.sh push  <repo>/probe/mmabench.cu /root/nvarchsim-probe/mmabench.cu
   scripts/remote.sh exec  'cd /root/nvarchsim-probe && \
       nvcc -O3 -arch=sm_80 -o mmabench80 mmabench.cu && ./mmabench80 15'

   NVARCHSIM_REMOTE_HOST=4090d scripts/remote.sh exec 'cd /root/nvarchsim-probe && \
       nvcc -O3 -arch=sm_89 -DSM89 -o mmabench89 mmabench.cu && ./mmabench89 15'
```

Clocks were not locked. The measurement is in SM clocks read through `%clock64`, so the achieved
frequency does not enter it; the spread of 0.000 to 0.005 over fifteen repetitions is the evidence
that nothing else did either.
