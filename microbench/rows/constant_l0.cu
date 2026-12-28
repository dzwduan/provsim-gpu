// Row: the two constant L0 caches, spec-05 section 7.
//
// spec-05 section 7 models two L0 constant caches per sub-core and not one: the
// one an LDC fills, and the one that serves a constant operand carried inside a
// fixed-latency instruction. config/memory_structure.txt states the consequence
// as memory.constant.l0_miss_penalty_cycles = 79, which is the paper's
// measurement of exactly this: an address warmed through LDC and then referenced
// as an immediate constant operand was delayed, so the second reference did not
// find what the first left behind.
//
// One model, two caches:
//
//     LDC path         warm ---> [ L0 for LDC ]  ---+
//                                                   +--> L1 constant --> L2
//     immediate path   read ---> [ L0 for c[b][i] ]-+
//
// The two points differ in one thing, what warmed the lines, and share the
// region instruction for instruction:
//
//     ldc_warm    32 runtime-indexed reads before the region, so the LDC cache
//                 holds all 32 lines and the immediate cache holds none
//     imm_warm    the same 32 lines read as immediate operands before the
//                 region, so the immediate cache holds them
//
// The region is then 32 dependent IADD3, each carrying a different line of the
// table as its constant operand. Under one shared cache both points read the ALU
// latency of 4. Under spec-05 section 7's two caches ldc_warm misses every line
// and reads 4 + 79, and the difference between the points is the 79 itself.
//
// The region runs once and does not loop. A loop would warm the immediate cache
// on its first pass and measure the second, which is the imm_warm point, and
// there is no way to un-warm a cache from inside the region. That is why the
// operation count is 32 and the pass count is 1, and why the clock read overhead
// is amortised over 32 operations rather than over thousands: it is about one
// cycle per operation and the two points carry the same one.
//
// The warm-up is consumed before the region begins. The value the LDC reads flow
// into is exclusive-ored into the accumulator above NVARCHSIM_REGION_BEGIN, so
// the warp stalls on the loads outside the interval; if the consumer were the
// region's first instruction, the region would hold the LDC latency as well.
//
// The table is 2 KB, which is memory.constant.l0_lines * memory.constant.
// line_bytes, so a point that misses is missing on account of which cache holds
// the line and not on account of capacity. The capacity is the constant_set
// row's question and this row keeps its working set inside every capacity in the
// file.

#include "../harness.cuh"
#include "../row.h"

#define CONSTANT_L0_LINE_WORDS 16  // memory.constant.line_bytes / 4
#define CONSTANT_L0_LINES 32       // memory.constant.l0_lines

__constant__ unsigned constant_l0_table[CONSTANT_L0_LINES * CONSTANT_L0_LINE_WORDS];

// One reference per line, as an immediate constant operand of an ALU
// instruction: the index is a compile-time constant in every unrolled copy,
// which is what makes ptxas carry the value in the instruction as
// c[bank][offset] rather than load it.
//
// The far sweep is 32 references over 32 lines, which is the whole declared L0.
// The near sweep is 32 references over the two lines at the front of the same
// table, so it cannot be the capacity that decides what it costs.
#define CONSTANT_L0_FAR(ACC)                                                     \
  _Pragma("unroll") for (int k = 0; k < CONSTANT_L0_LINES; ++k) {                 \
    (ACC) += constant_l0_table[k * CONSTANT_L0_LINE_WORDS];                       \
  }

#define CONSTANT_L0_NEAR(ACC)                                                    \
  _Pragma("unroll") for (int k = 0; k < CONSTANT_L0_LINES; ++k) {                 \
    (ACC) += constant_l0_table[k];                                                \
  }

// The warm-up leaves the region through a volatile store and not through the
// accumulator. A chain of ALU instructions whose result the region consumes is
// still free to be scheduled inside the region -- the first listing of this row
// put the whole imm_warm sweep there, 65 instructions where 32 were declared --
// because nothing orders register arithmetic against the clock read. A volatile
// store cannot cross the clock read's memory clobber, and the sweep that
// produces the stored value cannot cross it either.
#define CONSTANT_L0_PIN(out, VALUE)                                                     \
  reinterpret_cast<volatile float*>(out.sink)[blockIdx.x * blockDim.x + threadIdx.x] =  \
      static_cast<float>(VALUE)

extern "C" __global__ void constant_l0_ldc_warm(RegionOutput out) {
  // A runtime index, so every one of these is an LDC and none of them can be a
  // constant operand of the instruction that consumes it.
  const unsigned index = out.input[1];
  unsigned warm = 0u;
#pragma unroll
  for (int k = 0; k < CONSTANT_L0_LINES; ++k) {
    warm += constant_l0_table[index + k * CONSTANT_L0_LINE_WORDS];
  }
  CONSTANT_L0_PIN(out, warm);
  unsigned accumulator = out.input[0];
  NVARCHSIM_REGION_BEGIN(out);
  CONSTANT_L0_FAR(accumulator);
  NVARCHSIM_REGION_END(out, static_cast<unsigned long long>(CONSTANT_L0_LINES), 1ull);
  out.sink[blockIdx.x * blockDim.x + threadIdx.x] = static_cast<float>(accumulator);
}

extern "C" __global__ void constant_l0_imm_warm(RegionOutput out) {
  // The same 32 lines, read the way the region reads them.
  unsigned warm = out.input[1];
  CONSTANT_L0_FAR(warm);
  CONSTANT_L0_PIN(out, warm);
  unsigned accumulator = out.input[0];
  NVARCHSIM_REGION_BEGIN(out);
  CONSTANT_L0_FAR(accumulator);
  NVARCHSIM_REGION_END(out, static_cast<unsigned long long>(CONSTANT_L0_LINES), 1ull);
  out.sink[blockIdx.x * blockDim.x + threadIdx.x] = static_cast<float>(accumulator);
}

extern "C" __global__ void constant_l0_near(RegionOutput out) {
  // 32 references over two lines: whatever the capacity is, it holds two lines.
  unsigned warm = out.input[1];
  CONSTANT_L0_NEAR(warm);
  CONSTANT_L0_PIN(out, warm);
  unsigned accumulator = out.input[0];
  NVARCHSIM_REGION_BEGIN(out);
  CONSTANT_L0_NEAR(accumulator);
  NVARCHSIM_REGION_END(out, static_cast<unsigned long long>(CONSTANT_L0_LINES), 1ull);
  out.sink[blockIdx.x * blockDim.x + threadIdx.x] = static_cast<float>(accumulator);
}

static cudaError_t constant_l0_ldc_warm_launch(const BenchLaunch& launch, const RegionOutput& out) {
  return nvarchsim_launch(constant_l0_ldc_warm, launch, out);
}

static cudaError_t constant_l0_imm_warm_launch(const BenchLaunch& launch, const RegionOutput& out) {
  return nvarchsim_launch(constant_l0_imm_warm, launch, out);
}

static cudaError_t constant_l0_near_launch(const BenchLaunch& launch, const RegionOutput& out) {
  return nvarchsim_launch(constant_l0_near, launch, out);
}

static const BenchPointCode kPoints[] = {
    {"constant_l0_ldc_warm", constant_l0_ldc_warm_launch},
    {"constant_l0_imm_warm", constant_l0_imm_warm_launch},
    {"constant_l0_near", constant_l0_near_launch},
};

const BenchPointCode* constant_l0_points(unsigned* count) {
  *count = sizeof(kPoints) / sizeof(kPoints[0]);
  return kPoints;
}
