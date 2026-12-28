// Row: the shared memory bank conflict, spec-05 section 6.
//
// Shared memory is 32 banks of 4 bytes. A warp's lanes are grouped by
// (offset / 4) % 32, and an access serialises into as many phases as the largest
// group holds. One warp, one sub-core, one stride per point, and the stride is
// what decides how many lanes land in the same bank:
//
//     stride (words)    lanes per bank    banks touched
//     1                 1                 32
//     8                 8                 4
//     16                16                2
//     32                32                1
//
// The loads are independent of each other, so nothing between them but the
// serialisation and the sub-core's own issue period is measurable. The row
// beside this one measures that period with a conflict-free access and one
// active sub-core and reports about 4 cycles, which is what makes the expected
// value here max(4, lanes per bank): below four the sub-core is what binds, above
// it the banks are.
//
// The address pattern, the destination registers and the volatile form are the
// sub-core row's, deliberately, so that the two rows differ in the one thing this
// row is about. Sixteen destination registers alternating per group keep a load
// from waiting on the one that last wrote its register; a plain ld.shared whose
// result nothing reads is deleted by ptxas, which is why every access here is
// ld.volatile.shared.

#include "../harness.cuh"
#include "../row.h"

#define SHARED_BANK_CONFLICT_ITER 256
#define SHARED_BANK_CONFLICT_ADDRESSES 8
#define SHARED_BANK_CONFLICT_GROUPS 8
// 8192 words is 32 KB, which fits the exclusive reservation on both parts: half
// of the 164 KB an A100 SM holds and half of the 100 KB an AD102 SM holds are
// both larger, and the row touches no more than it needs to place 32 lanes at a
// stride of 32 words eight times over.
#define SHARED_BANK_CONFLICT_SLOTS 8192
#define SHARED_BANK_CONFLICT_GROUP_STRIDE 1024

extern __shared__ float shared_bank_conflict_shared[];

#define SHARED_BANK_CONFLICT_ROW(NAME, STRIDE)                                            \
  extern "C" __global__ void NAME(RegionOutput out) {                                      \
    for (unsigned i = threadIdx.x; i < SHARED_BANK_CONFLICT_SLOTS; i += blockDim.x) {      \
      shared_bank_conflict_shared[i] = static_cast<float>(i + out.input[0]);               \
    }                                                                                      \
    unsigned address[SHARED_BANK_CONFLICT_ADDRESSES];                                      \
    _Pragma("unroll") for (int k = 0; k < SHARED_BANK_CONFLICT_ADDRESSES; ++k) {            \
      const unsigned slot = (threadIdx.x * (STRIDE) +                                      \
                             static_cast<unsigned>(k) * SHARED_BANK_CONFLICT_GROUP_STRIDE) \
                            % SHARED_BANK_CONFLICT_SLOTS;                                  \
      address[k] = static_cast<unsigned>(                                                  \
          __cvta_generic_to_shared(&shared_bank_conflict_shared[slot]));                    \
    }                                                                                      \
    float value[2 * SHARED_BANK_CONFLICT_ADDRESSES];                                       \
    _Pragma("unroll") for (int k = 0; k < 2 * SHARED_BANK_CONFLICT_ADDRESSES; ++k) {        \
      value[k] = 0.f;                                                                      \
    }                                                                                      \
    NVARCHSIM_REGION_BEGIN(out);                                                           \
    _Pragma("unroll 1") for (int pass = 0; pass < SHARED_BANK_CONFLICT_ITER; ++pass) {      \
      _Pragma("unroll") for (int g = 0; g < SHARED_BANK_CONFLICT_GROUPS; ++g) {             \
        _Pragma("unroll") for (int k = 0; k < SHARED_BANK_CONFLICT_ADDRESSES; ++k) {        \
          asm volatile("ld.volatile.shared.f32 %0, [%1];"                                  \
                       : "=f"(value[(g & 1) * SHARED_BANK_CONFLICT_ADDRESSES + k])         \
                       : "r"(address[k]));                                                 \
        }                                                                                  \
      }                                                                                    \
    }                                                                                      \
    NVARCHSIM_REGION_END(out,                                                              \
                         static_cast<unsigned long long>(SHARED_BANK_CONFLICT_ITER) *      \
                             static_cast<unsigned long long>(SHARED_BANK_CONFLICT_GROUPS) *\
                             static_cast<unsigned long long>(                              \
                                 SHARED_BANK_CONFLICT_ADDRESSES),                          \
                         static_cast<unsigned long long>(SHARED_BANK_CONFLICT_ITER));      \
    float total = 0.f;                                                                     \
    _Pragma("unroll") for (int k = 0; k < 2 * SHARED_BANK_CONFLICT_ADDRESSES; ++k) {        \
      total += value[k];                                                                   \
    }                                                                                      \
    out.sink[blockIdx.x * blockDim.x + threadIdx.x] = total;                                \
  }                                                                                         \
  static cudaError_t NAME##_launch(const BenchLaunch& launch, const RegionOutput& out) {    \
    return nvarchsim_launch(NAME, launch, out);                                             \
  }

SHARED_BANK_CONFLICT_ROW(shared_bank_conflict_way01, 1u)
SHARED_BANK_CONFLICT_ROW(shared_bank_conflict_way08, 8u)
SHARED_BANK_CONFLICT_ROW(shared_bank_conflict_way16, 16u)
SHARED_BANK_CONFLICT_ROW(shared_bank_conflict_way32, 32u)

static const BenchPointCode kPoints[] = {
    {"shared_bank_conflict_way01", shared_bank_conflict_way01_launch},
    {"shared_bank_conflict_way08", shared_bank_conflict_way08_launch},
    {"shared_bank_conflict_way16", shared_bank_conflict_way16_launch},
    {"shared_bank_conflict_way32", shared_bank_conflict_way32_launch},
};

const BenchPointCode* shared_bank_conflict_points(unsigned* count) {
  *count = sizeof(kPoints) / sizeof(kPoints[0]);
  return kPoints;
}
