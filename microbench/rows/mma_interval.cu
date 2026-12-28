// Row: the HMMA.16816.F32 initiation interval at one warp. spec-06.
//
// This row is a regression and not a discovery. docs/evidence/
// evidence-mma-measured.md records 8.05 cycles on sm_80 and 32.02 on sm_89 for
// this shape at one warp, measured with probe/mmabench.cu, and the expected
// values in the manifest are those two numbers. The row exists so that the
// harness is checked against a result taken by a different instrument on the
// same hardware: if this harness reproduces them, its clock reads, its region
// delimitation and its occupancy control are sound on both parts, and the other
// two rows can be believed. If it does not, the harness is wrong and says so
// before anything new is measured with it.
//
// The kernel shape is mmabench.cu's `_ii` kernel: eight independent
// accumulators so that no MMA waits for another, the same A and B registers for
// all eight so that operand delivery is in its most favourable case, and the
// same 8192 MMA per warp. Reproducing a number means reproducing the conditions
// it was taken under, and the condition that matters after the accumulator count
// is how many MMA one taken branch is amortised over, because that is the whole
// of the recorded value's 0.6% excess over 8.00.
//
// The probe wrote `unroll 4` and got 128 MMA per SASS loop body: ptxas unrolled
// its 32-MMA body four times more. It did not do that here, and the first run of
// this row read 8.223 rather than 8.05 -- the same 6 to 7 cycles of loop control
// per body, over a quarter as many MMA. The unroll factor below is therefore
// stated in the terms that decide the number, 128 MMA between branches, and is
// checked by reading the listing rather than by trusting the pragma.
//
// What is added here and was not in the probe is the harness itself: the region
// is delimited by the two clock reads the harness inserts, the SASS between them
// is stored with the result, and the CTA asserts that it was alone on its SM
// rather than the launch being trusted to have made it so.

#include "../harness.cuh"
#include "../row.h"

#define MMA_INTERVAL_ITER 1024
#define MMA_INTERVAL_ACCUMULATORS 8
// The unroll factor is written twice, as the literal in the pragma below and as
// this constant in the pass count, because a pragma operand is not
// macro-expanded. They must agree: the pass count is what a stall-count
// prediction would divide by, and the region-elimination check states the
// instruction count that follows from it.
#define MMA_INTERVAL_UNROLL 16

extern "C" __global__ void mma_interval_16816_f32_w1(RegionOutput out) {
  // Four A registers and two B registers, the m16n8k16 fragment shape. The
  // values come from memory so that neither operand can be folded.
  const unsigned a0 = out.input[2];
  const unsigned a1 = out.input[3];
  const unsigned a2 = out.input[4];
  const unsigned a3 = out.input[5];
  const unsigned b0 = out.input[6];
  const unsigned b1 = out.input[7];

  float d[MMA_INTERVAL_ACCUMULATORS][4];
#pragma unroll
  for (int i = 0; i < MMA_INTERVAL_ACCUMULATORS; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      d[i][j] = static_cast<float>(threadIdx.x + static_cast<unsigned>(i * 4 + j));
    }
  }

  NVARCHSIM_REGION_BEGIN(out);
#pragma unroll 16
  for (int pass = 0; pass < MMA_INTERVAL_ITER; ++pass) {
#pragma unroll
    for (int i = 0; i < MMA_INTERVAL_ACCUMULATORS; ++i) {
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(d[i][0]), "+f"(d[i][1]), "+f"(d[i][2]), "+f"(d[i][3])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
  }
  NVARCHSIM_REGION_END(out,
                       static_cast<unsigned long long>(MMA_INTERVAL_ITER) *
                           static_cast<unsigned long long>(MMA_INTERVAL_ACCUMULATORS),
                       static_cast<unsigned long long>(MMA_INTERVAL_ITER) /
                           static_cast<unsigned long long>(MMA_INTERVAL_UNROLL));

  float total = 0.f;
#pragma unroll
  for (int i = 0; i < MMA_INTERVAL_ACCUMULATORS; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      total += d[i][j];
    }
  }
  out.sink[blockIdx.x * blockDim.x + threadIdx.x] = total;
}

static cudaError_t mma_interval_16816_f32_w1_launch(const BenchLaunch& launch,
                                                    const RegionOutput& out) {
  return nvarchsim_launch(mma_interval_16816_f32_w1, launch, out);
}

static const BenchPointCode kPoints[] = {
    {"mma_interval_16816_f32_w1", mma_interval_16816_f32_w1_launch},
};

const BenchPointCode* mma_interval_points(unsigned* count) {
  *count = sizeof(kPoints) / sizeof(kPoints[0]);
  return kPoints;
}
