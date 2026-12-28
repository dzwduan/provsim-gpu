// Row: dependence through the barriers, spec-04 section 5.4 with spec-05
// section 4.
//
// A variable-latency instruction carries no stall count. The compiler gives it a
// dependence counter -- one of the six barriers -- and its consumer waits on
// that counter, so a chain of loads in which each load's address is the value
// the previous load returned issues at exactly the rate the barrier is released,
// and at nothing else. That rate is the RAW latency spec-05 section 4 tabulates.
//
//     LDS  R0, [R0]      the address of the next load is this load's result,
//     LDS  R0, [R0]      so the barrier release is the only thing between them
//     ...
//
// The chase stores addresses and not indices on purpose. An index would need an
// address computation between the load and its consumer, and the region would
// then report the RAW latency plus that computation. Storing the address makes
// the loaded value the next load's address operand, so one SASS instruction is
// one operation and the number is the release and nothing else.
//
// The expected values are spec-05 section 4's Ampere table, which is the paper's
// measurement on an Ampere part:
//
//     Load shared 32 bit, regular address register      RAW 24
//     Load global 64 bit, regular address register      RAW 34
//
// That makes the Ampere host the one that checks the instrument: a800 is an
// Ampere part and the table is an Ampere measurement, so a number far from 24 or
// 34 there is the instrument being wrong and not the part being different. The
// same two points on 4090d are then a measurement of Ada against an Ampere
// starting configuration, which is what spec-05 section 4's last paragraph says
// spec-07 owes.
//
// The two points are widths and spaces, not one mechanism each: both measure the
// same barrier release, once where the shared-memory path serves it and once
// where the global path does. A row measuring only one of them would leave the
// other's configured latency unchecked, and both are in the same table.

#include "../harness.cuh"
#include "../row.h"

#define BARRIER_DEPENDENCE_ITER 256
#define BARRIER_DEPENDENCE_UNROLL 32

// The shared chase: 1024 words, and lane i walks i, i+32, i+64, ... so every
// lane is in a different bank at every step and no step of the chase is a bank
// conflict. What is measured is the barrier release, so anything that adds
// serialisation to the access would be measured with it.
#define BARRIER_DEPENDENCE_SHARED_WORDS 1024

extern __shared__ unsigned barrier_dependence_shared[];

extern "C" __global__ void barrier_dependence_shared_32(RegionOutput out) {
  for (unsigned i = threadIdx.x; i < BARRIER_DEPENDENCE_SHARED_WORDS; i += blockDim.x) {
    const unsigned next = (i + 32u) % BARRIER_DEPENDENCE_SHARED_WORDS;
    barrier_dependence_shared[i] =
        static_cast<unsigned>(__cvta_generic_to_shared(&barrier_dependence_shared[next]));
  }
  unsigned address =
      static_cast<unsigned>(__cvta_generic_to_shared(&barrier_dependence_shared[threadIdx.x & 31u]));

  NVARCHSIM_REGION_BEGIN(out);
  _Pragma("unroll 1") for (int pass = 0; pass < BARRIER_DEPENDENCE_ITER; ++pass) {
    _Pragma("unroll") for (int r = 0; r < BARRIER_DEPENDENCE_UNROLL; ++r) {
      asm volatile("ld.shared.u32 %0, [%0];" : "+r"(address));
    }
  }
  NVARCHSIM_REGION_END(out,
                       static_cast<unsigned long long>(BARRIER_DEPENDENCE_ITER) *
                           static_cast<unsigned long long>(BARRIER_DEPENDENCE_UNROLL),
                       static_cast<unsigned long long>(BARRIER_DEPENDENCE_ITER));
  out.sink[blockIdx.x * blockDim.x + threadIdx.x] = static_cast<float>(address & 1u);
}

// The global chase lives in this block's own slice of the sink buffer, which is
// blockDim.x floats wide and is written only by this block, so 216 blocks
// chasing at once do not touch each other's memory. Sixteen 64-bit slots is 128
// bytes, one cache line, so every load of the chase is an L1 hit and the number
// is the hit latency the table measured. All lanes walk the same cycle from the
// same slot: the address register is a regular register either way, which is
// what the table's row says, and a broadcast keeps the access one request so
// nothing but the barrier is in the interval.
#define BARRIER_DEPENDENCE_GLOBAL_SLOTS 16

extern "C" __global__ void barrier_dependence_global_64(RegionOutput out) {
  unsigned long long* chase =
      reinterpret_cast<unsigned long long*>(out.sink + blockIdx.x * blockDim.x);
  if (threadIdx.x < BARRIER_DEPENDENCE_GLOBAL_SLOTS) {
    const unsigned next = (threadIdx.x + 1u) % BARRIER_DEPENDENCE_GLOBAL_SLOTS;
    chase[threadIdx.x] = reinterpret_cast<unsigned long long>(&chase[next]);
  }
  unsigned long long address = reinterpret_cast<unsigned long long>(&chase[0]);

  NVARCHSIM_REGION_BEGIN(out);
  _Pragma("unroll 1") for (int pass = 0; pass < BARRIER_DEPENDENCE_ITER; ++pass) {
    _Pragma("unroll") for (int r = 0; r < BARRIER_DEPENDENCE_UNROLL; ++r) {
      asm volatile("ld.global.u64 %0, [%0];" : "+l"(address));
    }
  }
  NVARCHSIM_REGION_END(out,
                       static_cast<unsigned long long>(BARRIER_DEPENDENCE_ITER) *
                           static_cast<unsigned long long>(BARRIER_DEPENDENCE_UNROLL),
                       static_cast<unsigned long long>(BARRIER_DEPENDENCE_ITER));
  out.sink[blockIdx.x * blockDim.x + threadIdx.x] = static_cast<float>(address & 1ull);
}

static cudaError_t barrier_dependence_shared_32_launch(const BenchLaunch& launch,
                                                       const RegionOutput& out) {
  return nvarchsim_launch(barrier_dependence_shared_32, launch, out);
}

static cudaError_t barrier_dependence_global_64_launch(const BenchLaunch& launch,
                                                       const RegionOutput& out) {
  return nvarchsim_launch(barrier_dependence_global_64, launch, out);
}

static const BenchPointCode kPoints[] = {
    {"barrier_dependence_shared_32", barrier_dependence_shared_32_launch},
    {"barrier_dependence_global_64", barrier_dependence_global_64_launch},
};

const BenchPointCode* barrier_dependence_points(unsigned* count) {
  *count = sizeof(kPoints) / sizeof(kPoints[0]);
  return kPoints;
}
