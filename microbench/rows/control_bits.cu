// Row: the control bits set the issue cadence. spec-04 section 5.
//
// The region is one loop whose body is N independent FFMA chains, N sweeping 1
// to 4. Nothing else changes between the four points: same loop, same trip
// count, same one warp on one sub-core. What changes is how much independent
// work the compiler can put between a producer and its consumer, and the only
// place that shows up is the stall counter in the control bits.
//
//     N = 1     acc0 = acc0 * m + a          the next FFMA cannot start until
//               acc0 = acc0 * m + a          the previous one has written back,
//               ...                          so the compiler sets the full
//                                            producer latency in the stall field
//
//     N = 4     acc0 = acc0 * m + a          three independent FFMA separate
//               acc1 = acc1 * m + a          each producer from its consumer, so
//               acc2 = acc2 * m + a          the compiler sets a stall of one or
//               acc3 = acc3 * m + a          two and the chain is issue limited
//
// The expected value is therefore not a number written down here. It is the sum
// of the effective stalls the compiler encoded in this binary's own control
// bits, read back out of the SASS by validate/sass_region.h and turned into
// cycles by model::effective_stall, which is spec-04 section 5's rule. The row
// passes when the machine runs at the cadence its own control bits state, and it
// is a test of the decode, the rule and the hardware's obedience to the encoding
// at once. A number typed into the manifest would test none of them.
//
// The body is unrolled CONTROL_BITS_UNROLL times per chain because the loop's
// own instructions are not the mechanism. At one FFMA per chain per pass the
// SASS loop body is three loop instructions and one to four FFMA, and the
// measurement it produces is dominated by the taken branch: the first version of
// this row read 29.0 cycles per FFMA at one chain and 6.75 at four, which is one
// constant near 28 cycles per pass divided by one to four, and says nothing
// about the stall field. At 64 FFMA per chain per pass the branch is under three
// percent of the pass and what remains is the cadence the stall counters state.
//
// The loop's instructions stay inside the prediction rather than being taken out
// of it: the predicted value is the sum of the effective stalls over the whole
// SASS loop body, branch included, and the residual between it and the
// measurement is the part of a taken branch the encoding does not carry.

#include "../harness.cuh"
#include "../row.h"

#define CONTROL_BITS_ITER 256
#define CONTROL_BITS_UNROLL 64

// input[0] is the bit pattern of 1.0f and input[1] of 0.0f, so the chain
// multiplies by one and adds zero: the accumulator neither overflows nor
// denormalises over the trip count, and neither operand can be constant folded
// because both arrive from memory.
#define CONTROL_BITS_ROW(NAME, CHAINS)                                                \
  extern "C" __global__ void NAME(RegionOutput out) {                                 \
    const float multiplier = __uint_as_float(out.input[0]);                           \
    const float addend = __uint_as_float(out.input[1]);                               \
    float accumulator[CHAINS];                                                        \
    _Pragma("unroll") for (int i = 0; i < CHAINS; ++i) {                               \
      accumulator[i] = static_cast<float>(threadIdx.x + static_cast<unsigned>(i));     \
    }                                                                                 \
    NVARCHSIM_REGION_BEGIN(out);                                                      \
    _Pragma("unroll 1") for (int pass = 0; pass < CONTROL_BITS_ITER; ++pass) {         \
      _Pragma("unroll") for (int r = 0; r < CONTROL_BITS_UNROLL; ++r) {                 \
        _Pragma("unroll") for (int i = 0; i < CHAINS; ++i) {                            \
          asm volatile("fma.rn.f32 %0, %0, %1, %2;"                                     \
                       : "+f"(accumulator[i])                                           \
                       : "f"(multiplier), "f"(addend));                                 \
        }                                                                              \
      }                                                                               \
    }                                                                                 \
    NVARCHSIM_REGION_END(out, static_cast<unsigned long long>(CONTROL_BITS_ITER) *     \
                                  static_cast<unsigned long long>(CONTROL_BITS_UNROLL) * \
                                  static_cast<unsigned long long>(CHAINS),             \
                         static_cast<unsigned long long>(CONTROL_BITS_ITER));          \
    float total = 0.f;                                                                \
    _Pragma("unroll") for (int i = 0; i < CHAINS; ++i) { total += accumulator[i]; }     \
    out.sink[blockIdx.x * blockDim.x + threadIdx.x] = total;                           \
  }                                                                                   \
  static cudaError_t NAME##_launch(const BenchLaunch& launch, const RegionOutput& out) { \
    return nvarchsim_launch(NAME, launch, out);                                        \
  }

CONTROL_BITS_ROW(control_bits_chain1, 1)
CONTROL_BITS_ROW(control_bits_chain2, 2)
CONTROL_BITS_ROW(control_bits_chain3, 3)
CONTROL_BITS_ROW(control_bits_chain4, 4)

static const BenchPointCode kPoints[] = {
    {"control_bits_chain1", control_bits_chain1_launch},
    {"control_bits_chain2", control_bits_chain2_launch},
    {"control_bits_chain3", control_bits_chain3_launch},
    {"control_bits_chain4", control_bits_chain4_launch},
};

const BenchPointCode* control_bits_points(unsigned* count) {
  *count = sizeof(kPoints) / sizeof(kPoints[0]);
  return kPoints;
}
