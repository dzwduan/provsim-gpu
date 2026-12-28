// Row: execution-pipe issue-to-write-back latency. spec-04 section 8.
//
// One warp, one sub-core, one instruction class per point, and every instruction
// in the class dependent on the one before it. A warp with nothing else to issue
// cannot start the next instruction until the previous one's result is
// available, so the region's cycles divided by its instruction count is the
// class's latency and nothing else:
//
//     acc = op(acc, x)      the next op cannot start until this one wrote back
//     acc = op(acc, x)
//     ...
//
// This is a different mechanism from the control-bit row beside it, which sweeps
// how much independent work the compiler can place between a producer and its
// consumer at one instruction class. Here the independent work is always zero
// and the class is what sweeps, so what the number reports is the execution
// latency spec-04 section 8 declares to be configuration.
//
// The expected values are the normative source's own, so the Ampere host checks
// the instrument before the correlation target is asked anything:
//
//     FADD    4 cycles     ref-micro2025-core.md section 8.4, p.3 and p.8
//     FFMA    4 cycles     ref-micro2025-core.md section 8.4, p.8
//     HADD2   5 cycles     ref-micro2025-core.md section 8.4, p.8
//     IADD3   not published anywhere this project can cite
//     DADD    pre-measurement pipe fallback was assumed
//     MUFU    pipe-wide fallback is assumed
//
// The IADD3, DADD and MUFU expectations preserve the assumptions these points
// were added to test. An assumed expectation checks nothing about the
// instrument; the published FFMA and FADD points above are its anchors.
//
// Every accumulator is seeded from out.input, which the host writes, so no
// operand is a compile-time constant; the seeds are chosen so that the chain
// neither overflows nor reaches a denormal over the trip count. The FFMA
// multiplier is one and its addend zero, the FADD addend is zero, and the half
// point adds a pair of half zeroes to a pair of half ones.
//
// One point does not emit one SASS instruction per source operation. ptxas
// contracts two adjacent `add.s32` into the three-input form of IADD3, so the
// integer point's sixty-four source adds are thirty-two instructions in the
// region and its operation count says thirty-two. That contraction is not a
// guess: the region holds 37 instructions where an uncontracted chain would hold
// 69, and the instruction count in the manifest is what fails the run if a
// toolkit stops contracting and the divisor stops being right.

#include "../harness.cuh"
#include "../row.h"

#define ALU_LATENCY_ITER 256
#define ALU_LATENCY_UNROLL 64

// One body per class. The accumulator is named `acc` in every one of them and is
// both the destination and a source, which is what makes the chain dependent;
// nothing else in the body varies between passes. SOURCE_OPS_PER_INSTRUCTION is
// how many bodies ptxas contracts into one SASS instruction, which is one
// everywhere except the integer point.
#define ALU_LATENCY_ROW(NAME, TYPE, SOURCE_OPS_PER_INSTRUCTION, INIT, BODY, SINK)          \
  extern "C" __global__ void NAME(RegionOutput out) {                                       \
    const unsigned raw0 = out.input[0];                                                      \
    const unsigned raw1 = out.input[1];                                                      \
    const unsigned raw2 = out.input[2];                                                      \
    TYPE acc = (INIT);                                                                       \
    NVARCHSIM_REGION_BEGIN(out);                                                             \
    _Pragma("unroll 1") for (int pass = 0; pass < ALU_LATENCY_ITER; ++pass) {                 \
      _Pragma("unroll") for (int r = 0; r < ALU_LATENCY_UNROLL; ++r) {                        \
        BODY;                                                                                \
      }                                                                                      \
    }                                                                                        \
    NVARCHSIM_REGION_END(out,                                                                \
                         static_cast<unsigned long long>(ALU_LATENCY_ITER) *                 \
                             static_cast<unsigned long long>(ALU_LATENCY_UNROLL) /           \
                             static_cast<unsigned long long>(SOURCE_OPS_PER_INSTRUCTION),    \
                         static_cast<unsigned long long>(ALU_LATENCY_ITER));                 \
    out.sink[blockIdx.x * blockDim.x + threadIdx.x] = (SINK);                                 \
    (void)raw0;                                                                               \
    (void)raw1;                                                                               \
    (void)raw2;                                                                               \
  }                                                                                           \
  static cudaError_t NAME##_launch(const BenchLaunch& launch, const RegionOutput& out) {      \
    return nvarchsim_launch(NAME, launch, out);                                               \
  }

ALU_LATENCY_ROW(alu_latency_ffma, float, 1, __uint_as_float(raw0),
                asm volatile("fma.rn.f32 %0, %0, %1, %2;"
                             : "+f"(acc)
                             : "f"(__uint_as_float(raw0)), "f"(__uint_as_float(raw1))),
                acc)

ALU_LATENCY_ROW(alu_latency_fadd, float, 1, __uint_as_float(raw0),
                asm volatile("add.f32 %0, %0, %1;" : "+f"(acc) : "f"(__uint_as_float(raw1))), acc)

// raw2 is a pair of half ones and raw1 a pair of half zeroes, so the pair stays
// normal for the whole trip count. The half pipe is reached through the f16x2
// form because that is the form the compiler emits for half arithmetic and the
// form HADD2 is.
//
// This point does not produce a chain of one opcode and no PTX this project
// tried produces one. ptxas alternates HADD2 with HFMA2.MMA, one for one, over
// the whole region -- 32 and 33 of them in a 68-instruction region -- and it
// does so for `add.f16x2`, for `sub.f16x2` (where the second operand carries the
// negation) and for `fma.rn.f16x2` (where it alternates HFMA2 with HFMA2.MMA
// instead). The only half body that stayed one opcode was `max.f16x2`, 64 pure
// HMNMX2, and no source this project can cite publishes a latency for HMNMX2, so
// choosing it would have traded a point that checks the instrument for a point
// that reports an unanchored number. What is measured here is therefore the half
// pipe reached the way the compiler reaches it, and the label says so.
ALU_LATENCY_ROW(alu_latency_hadd2, unsigned, 1, raw2,
                asm volatile("add.f16x2 %0, %0, %1;" : "+r"(acc) : "r"(raw1)),
                static_cast<float>(acc & 1u))

ALU_LATENCY_ROW(alu_latency_iadd3, unsigned, 2, raw1,
                asm volatile("add.s32 %0, %0, %1;" : "+r"(acc) : "r"(raw1)),
                static_cast<float>(acc & 1u))

// The accumulator seed is formed from runtime input before the measured region.
// The addend is runtime zero; ptxas places its one-time construction in the
// region preheader, and the manifest enforces the total row count including
// that setup. The retained region listing contains 64 DADD sites with no helper
// interleaved in the chain.
ALU_LATENCY_ROW(
    alu_latency_dadd, double, 1,
    __longlong_as_double(static_cast<long long>((static_cast<unsigned long long>(raw0) << 32) |
                                                static_cast<unsigned long long>(raw1))),
    asm volatile(
        "add.rn.f64 %0, %0, %1;"
        : "+d"(acc)
        : "d"(__longlong_as_double(static_cast<long long>(
              (static_cast<unsigned long long>(raw1) << 32) |
              static_cast<unsigned long long>(raw1))))),
    static_cast<float>(acc))

// The multiplier and addend are formed from runtime input before the measured
// region. Under the harness seeds they are 1.0 and 0.0, so the dependent chain
// remains finite without giving ptxas compile-time constants it could fold.
// The retained region listing must contain 64 DFMA sites with no helper or
// spill instruction interleaved in the chain before this point can supply a
// latency configuration value.
extern "C" __global__ void alu_latency_dfma(RegionOutput out) {
  const float raw_multiplier = __uint_as_float(out.input[0]);
  const float raw_addend = __uint_as_float(out.input[1]);
  const double multiplier = static_cast<double>(raw_multiplier);
  const double addend = static_cast<double>(raw_addend);
  double acc = multiplier;
  NVARCHSIM_REGION_BEGIN(out);
  _Pragma("unroll 1") for (int pass = 0; pass < ALU_LATENCY_ITER; ++pass) {
    _Pragma("unroll") for (int operation = 0; operation < ALU_LATENCY_UNROLL; ++operation) {
      asm volatile("fma.rn.f64 %0, %0, %1, %2;"
                   : "+d"(acc)
                   : "d"(multiplier), "d"(addend));
    }
  }
  NVARCHSIM_REGION_END(out,
                       static_cast<unsigned long long>(ALU_LATENCY_ITER) *
                           static_cast<unsigned long long>(ALU_LATENCY_UNROLL),
                       static_cast<unsigned long long>(ALU_LATENCY_ITER));
  out.sink[blockIdx.x * blockDim.x + threadIdx.x] = static_cast<float>(acc);
}

static cudaError_t alu_latency_dfma_launch(const BenchLaunch& launch,
                                           const RegionOutput& out) {
  return nvarchsim_launch(alu_latency_dfma, launch, out);
}

// Repeated inverse square root of the runtime 1.0f seed remains normal and
// equal to one. The explicit ftz PTX form is a single MUFU.RSQ rather than an
// operation surrounded by denormal-rescale instructions. RCP is not used here:
// ptxas eliminates an even-length reciprocal chain as reciprocal pairs.
ALU_LATENCY_ROW(alu_latency_mufu_rsq, float, 1, __uint_as_float(raw0),
                asm volatile("rsqrt.approx.ftz.f32 %0, %0;" : "+f"(acc)), acc)

// ptxas removes an unpredicated even-length RCP chain as reciprocal pairs. Two
// independent runtime predicates prevent that rewrite; both are true under the
// harness seeds, so all 64 operations execute. The identical RSQ point is the
// control for predicate setup and the loop boundary. Its raw value is compared
// with RCP, while the unpredicated RSQ point above supplies the absolute 17-cycle
// latency.
#define PREDICATED_MUFU_LATENCY_ROW(NAME, OP)                                      \
  extern "C" __global__ void NAME(RegionOutput out) {                              \
    const unsigned raw0 = out.input[0];                                             \
    const unsigned raw2 = out.input[2];                                             \
    const bool guard0 = raw0 != 0;                                                  \
    const bool guard1 = raw2 != 0;                                                  \
    float acc = __uint_as_float(raw0);                                              \
    NVARCHSIM_REGION_BEGIN(out);                                                    \
    _Pragma("unroll 1") for (int pass = 0; pass < ALU_LATENCY_ITER; ++pass) {       \
      _Pragma("unroll") for (int pair = 0; pair < ALU_LATENCY_UNROLL / 2; ++pair) { \
        if (guard0) {                                                               \
          asm volatile(OP " %0, %0;" : "+f"(acc));                                 \
        }                                                                           \
        if (guard1) {                                                               \
          asm volatile(OP " %0, %0;" : "+f"(acc));                                 \
        }                                                                           \
      }                                                                             \
    }                                                                               \
    NVARCHSIM_REGION_END(out,                                                       \
                         guard0 && guard1                                           \
                             ? static_cast<unsigned long long>(ALU_LATENCY_ITER) *  \
                                   static_cast<unsigned long long>(ALU_LATENCY_UNROLL) \
                             : 0ull,                                                \
                         static_cast<unsigned long long>(ALU_LATENCY_ITER));        \
    out.sink[blockIdx.x * blockDim.x + threadIdx.x] = acc;                           \
  }                                                                                 \
  static cudaError_t NAME##_launch(const BenchLaunch& launch, const RegionOutput& out) { \
    return nvarchsim_launch(NAME, launch, out);                                     \
  }

PREDICATED_MUFU_LATENCY_ROW(alu_latency_predicated_mufu_rcp, "rcp.approx.ftz.f32")
PREDICATED_MUFU_LATENCY_ROW(alu_latency_predicated_mufu_rsq, "rsqrt.approx.ftz.f32")

// F32->F64 and F64->F32 cannot each form a numerical chain by themselves. The
// pair point alternates the two directions. The direction points keep only one
// F2F form in SASS: upconvert feeds its F64 high word back as the next F32
// input, while downconvert uses the previous F32 result as the low word of a
// runtime-high-word F64 input. PTX register packing creates the dependence but
// no execution instruction; the region listing is the check of that claim.
extern "C" __global__ void alu_latency_f2f_f64_pair(RegionOutput out) {
  const unsigned raw0 = out.input[0];
  float narrow = __uint_as_float(raw0);
  double wide = 0.0;
  NVARCHSIM_REGION_BEGIN(out);
  _Pragma("unroll 1") for (int pass = 0; pass < ALU_LATENCY_ITER; ++pass) {
    _Pragma("unroll") for (int pair = 0; pair < ALU_LATENCY_UNROLL / 2; ++pair) {
      asm volatile("cvt.f64.f32 %0, %1;" : "=d"(wide) : "f"(narrow));
      asm volatile("cvt.rn.f32.f64 %0, %1;" : "=f"(narrow) : "d"(wide));
    }
  }
  NVARCHSIM_REGION_END(out,
                       static_cast<unsigned long long>(ALU_LATENCY_ITER) *
                           static_cast<unsigned long long>(ALU_LATENCY_UNROLL),
                       static_cast<unsigned long long>(ALU_LATENCY_ITER));
  out.sink[blockIdx.x * blockDim.x + threadIdx.x] = narrow;
}

static cudaError_t alu_latency_f2f_f64_pair_launch(const BenchLaunch& launch,
                                                   const RegionOutput& out) {
  return nvarchsim_launch(alu_latency_f2f_f64_pair, launch, out);
}

extern "C" __global__ void alu_latency_f2f_f64_up(RegionOutput out) {
  const unsigned raw0 = out.input[0];
  float narrow = __uint_as_float(raw0);
  NVARCHSIM_REGION_BEGIN(out);
  _Pragma("unroll 1") for (int pass = 0; pass < ALU_LATENCY_ITER; ++pass) {
    _Pragma("unroll") for (int operation = 0; operation < ALU_LATENCY_UNROLL; ++operation) {
      unsigned low;
      unsigned high;
      asm volatile("{ .reg .f64 wide; cvt.f64.f32 wide, %2; mov.b64 {%0, %1}, wide; }"
                   : "=r"(low), "=r"(high)
                   : "f"(narrow));
      asm volatile("" : : "r"(low));
      narrow = __uint_as_float(high);
    }
  }
  NVARCHSIM_REGION_END(out,
                       static_cast<unsigned long long>(ALU_LATENCY_ITER) *
                           static_cast<unsigned long long>(ALU_LATENCY_UNROLL),
                       static_cast<unsigned long long>(ALU_LATENCY_ITER));
  out.sink[blockIdx.x * blockDim.x + threadIdx.x] = narrow;
}

static cudaError_t alu_latency_f2f_f64_up_launch(const BenchLaunch& launch,
                                                 const RegionOutput& out) {
  return nvarchsim_launch(alu_latency_f2f_f64_up, launch, out);
}

extern "C" __global__ void alu_latency_f2f_f64_down(RegionOutput out) {
  const unsigned raw0 = out.input[0];
  const unsigned high = raw0;
  float narrow = __uint_as_float(raw0);
  NVARCHSIM_REGION_BEGIN(out);
  _Pragma("unroll 1") for (int pass = 0; pass < ALU_LATENCY_ITER; ++pass) {
    _Pragma("unroll") for (int operation = 0; operation < ALU_LATENCY_UNROLL; ++operation) {
      const unsigned low = __float_as_uint(narrow);
      asm volatile("{ .reg .b64 wide; mov.b64 wide, {%1, %2}; cvt.rn.f32.f64 %0, wide; }"
                   : "=f"(narrow)
                   : "r"(low), "r"(high));
    }
  }
  NVARCHSIM_REGION_END(out,
                       static_cast<unsigned long long>(ALU_LATENCY_ITER) *
                           static_cast<unsigned long long>(ALU_LATENCY_UNROLL),
                       static_cast<unsigned long long>(ALU_LATENCY_ITER));
  out.sink[blockIdx.x * blockDim.x + threadIdx.x] = narrow;
}

static cudaError_t alu_latency_f2f_f64_down_launch(const BenchLaunch& launch,
                                                   const RegionOutput& out) {
  return nvarchsim_launch(alu_latency_f2f_f64_down, launch, out);
}

static const BenchPointCode kPoints[] = {
    {"alu_latency_ffma", alu_latency_ffma_launch},
    {"alu_latency_fadd", alu_latency_fadd_launch},
    {"alu_latency_hadd2", alu_latency_hadd2_launch},
    {"alu_latency_iadd3", alu_latency_iadd3_launch},
    {"alu_latency_dadd", alu_latency_dadd_launch},
    {"alu_latency_dfma", alu_latency_dfma_launch},
    {"alu_latency_mufu_rsq", alu_latency_mufu_rsq_launch},
    {"alu_latency_predicated_mufu_rcp", alu_latency_predicated_mufu_rcp_launch},
    {"alu_latency_predicated_mufu_rsq", alu_latency_predicated_mufu_rsq_launch},
    {"alu_latency_f2f_f64_pair", alu_latency_f2f_f64_pair_launch},
    {"alu_latency_f2f_f64_up", alu_latency_f2f_f64_up_launch},
    {"alu_latency_f2f_f64_down", alu_latency_f2f_f64_down_launch},
};

const BenchPointCode* alu_latency_points(unsigned* count) {
  *count = sizeof(kPoints) / sizeof(kPoints[0]);
  return kPoints;
}
