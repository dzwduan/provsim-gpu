// Row: what sets a matrix instruction's initiation interval, spec-06 section 5.
//
// The interval is not a per-opcode constant. spec-06 derives every one of them
// from the shape and from one rate per datatype and accumulate class,
//
//     interval = max(4, 4 sub-cores * 2MNK / rate)
//
// and the two points here are the two ways to move that expression while holding
// the other one fixed. The row beside them, mma_interval, holds
// HMMA.16816.F32 on both parts and is the third corner.
//
//     point                shape moved            rate moved
//     hmma_16816_f16       no: m16n8k16 as well   yes: FP16 accumulate
//     hmma_1688_f32        yes: half the K        no: FP32 accumulate
//
// What each is expected to do follows from the table of rates and from nothing
// about the opcode:
//
//                            sm_80                        sm_89
//     HMMA.16816.F32   16384/2048 = 8         16384/512  = 32   (mma_interval)
//     HMMA.16816.F16   16384/2048 = 8         16384/1024 = 16
//     HMMA.1688.F32     8192/2048 = 4          8192/512  = 16
//
// The accumulate class is an axis on the correlation target and is not one on
// the Ampere host: 8 and 8 against 32 and 16. A model that read the interval off
// the opcode would need two tables and would still be unable to say why one part
// has an axis the other does not. The shape axis moves both parts at once, and
// on sm_80 it moves the second point onto the floor: 8192/2048 is 4, which is
// the floor itself, so that number is the floor being reached rather than the
// rate rule alone.
//
// Both expected values are measurements taken with a different instrument on the
// same two machines -- probe/mmabench.cu, recorded in
// docs/evidence/evidence-mma-measured.md sections 2 and 3 -- so this row is a
// reproduction and not a discovery, and a disagreement is this harness being
// wrong before it is the part being surprising.
//
// The construction is mma_interval's: eight independent accumulators so that no
// MMA waits for another, one A and one B fragment shared by all eight so that
// operand delivery is in its most favourable case, and 128 MMA between two taken
// branches so that the loop control is a tenth of a percent of the number rather
// than a percent of it.

#include "../harness.cuh"
#include "../row.h"

#define INTERVAL_SOURCE_ITER 1024
#define INTERVAL_SOURCE_ACCUMULATORS 8
// The unroll factor is written twice, as the literal in each pragma below and as
// this constant in the pass count, because a pragma operand is not
// macro-expanded.
#define INTERVAL_SOURCE_UNROLL 16

// m16n8k16 with FP16 accumulate: four A registers, two B registers, and an
// accumulator of two registers rather than four, because a half accumulator
// holds two values per register.
extern "C" __global__ void interval_source_16816_f16(RegionOutput out) {
  const unsigned a0 = out.input[2];
  const unsigned a1 = out.input[3];
  const unsigned a2 = out.input[4];
  const unsigned a3 = out.input[5];
  const unsigned b0 = out.input[6];
  const unsigned b1 = out.input[7];

  unsigned d[INTERVAL_SOURCE_ACCUMULATORS][2];
#pragma unroll
  for (int i = 0; i < INTERVAL_SOURCE_ACCUMULATORS; ++i) {
    d[i][0] = out.input[1];
    d[i][1] = out.input[1];
  }

  NVARCHSIM_REGION_BEGIN(out);
#pragma unroll 16
  for (int pass = 0; pass < INTERVAL_SOURCE_ITER; ++pass) {
#pragma unroll
    for (int i = 0; i < INTERVAL_SOURCE_ACCUMULATORS; ++i) {
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
          "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
          : "+r"(d[i][0]), "+r"(d[i][1])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
  }
  NVARCHSIM_REGION_END(out,
                       static_cast<unsigned long long>(INTERVAL_SOURCE_ITER) *
                           static_cast<unsigned long long>(INTERVAL_SOURCE_ACCUMULATORS),
                       static_cast<unsigned long long>(INTERVAL_SOURCE_ITER) /
                           static_cast<unsigned long long>(INTERVAL_SOURCE_UNROLL));

  unsigned total = 0;
#pragma unroll
  for (int i = 0; i < INTERVAL_SOURCE_ACCUMULATORS; ++i) {
    total += d[i][0] + d[i][1];
  }
  out.sink[blockIdx.x * blockDim.x + threadIdx.x] = static_cast<float>(total);
}

// m16n8k8 with FP32 accumulate: two A registers, one B register, four
// accumulator registers. Half the K of the row above at the same rate.
extern "C" __global__ void interval_source_1688_f32(RegionOutput out) {
  const unsigned a0 = out.input[2];
  const unsigned a1 = out.input[3];
  const unsigned b0 = out.input[6];

  float d[INTERVAL_SOURCE_ACCUMULATORS][4];
#pragma unroll
  for (int i = 0; i < INTERVAL_SOURCE_ACCUMULATORS; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      d[i][j] = static_cast<float>(threadIdx.x + static_cast<unsigned>(i * 4 + j));
    }
  }

  NVARCHSIM_REGION_BEGIN(out);
#pragma unroll 16
  for (int pass = 0; pass < INTERVAL_SOURCE_ITER; ++pass) {
#pragma unroll
    for (int i = 0; i < INTERVAL_SOURCE_ACCUMULATORS; ++i) {
      asm volatile(
          "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
          "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
          : "+f"(d[i][0]), "+f"(d[i][1]), "+f"(d[i][2]), "+f"(d[i][3])
          : "r"(a0), "r"(a1), "r"(b0));
    }
  }
  NVARCHSIM_REGION_END(out,
                       static_cast<unsigned long long>(INTERVAL_SOURCE_ITER) *
                           static_cast<unsigned long long>(INTERVAL_SOURCE_ACCUMULATORS),
                       static_cast<unsigned long long>(INTERVAL_SOURCE_ITER) /
                           static_cast<unsigned long long>(INTERVAL_SOURCE_UNROLL));

  float total = 0.f;
#pragma unroll
  for (int i = 0; i < INTERVAL_SOURCE_ACCUMULATORS; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      total += d[i][j];
    }
  }
  out.sink[blockIdx.x * blockDim.x + threadIdx.x] = total;
}

static cudaError_t interval_source_16816_f16_launch(const BenchLaunch& launch,
                                                    const RegionOutput& out) {
  return nvarchsim_launch(interval_source_16816_f16, launch, out);
}

static cudaError_t interval_source_1688_f32_launch(const BenchLaunch& launch,
                                                   const RegionOutput& out) {
  return nvarchsim_launch(interval_source_1688_f32, launch, out);
}

static const BenchPointCode kPoints[] = {
    {"interval_source_16816_f16", interval_source_16816_f16_launch},
    {"interval_source_1688_f32", interval_source_1688_f32_launch},
};

const BenchPointCode* interval_source_points(unsigned* count) {
  *count = sizeof(kPoints) / sizeof(kPoints[0]);
  return kPoints;
}
