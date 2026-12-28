// Row: the capacity of the two constant caches, spec-05 section 7.
//
// The row before this one asks which cache holds a line. This one asks how many
// lines a cache holds, on the immediate path, by sweeping a working set past
// each declared capacity and reading what the sweep costs per reference:
//
//     point     lines   bytes    against config/memory_structure.txt
//     inside     16     1 KB     inside l0_lines = 32, so every reference hits
//     edge24     24     1.5 KB   still inside it
//     edge32     32     2 KB     exactly it
//     between    96     6 KB     past l0_lines, inside l1_lines = 128
//     outside   256    16 KB     past both
//
// and the expected values follow from the two penalties in the same file, added
// to the ALU latency of 4 that the reference's own instruction costs:
//
//     inside     4                       nothing missed
//     edge24     4                       nothing missed
//     edge32     4                       nothing missed
//     between    4 + 79    =  83         l0_miss_penalty_cycles
//     outside    4 + 200   = 204         l1_miss_penalty_cycles
//
// The two edge points are there because the capacity is what the three sizes
// below 2 KB bracket. A cyclic sweep amplifies eviction by revisiting the same
// working set on every pass; its exact miss fraction above capacity depends on
// replacement. Three points at 16, 24 and 32 lines say which side of each the
// part is on, and that is as fine as this row gets. The focused
// constant_l0_capacity_probe uses the same sweep at 31--34 lines and an
// equal-instruction-footprint control to locate the exact edge.
//
// This row originally tested assumed capacities. Its 32-to-96-line bracket led
// to the focused probe that measured the L0 at 32 lines; the larger sweep still
// supplies the measured floor for L1 capacity. The row before this one measures
// the L0 miss penalty directly.
//
// The sweep is cyclic and each pass reads every line of the set in address
// order. Crossing capacity therefore produces evictions on later passes, but
// the fraction of references that miss is a property of the replacement policy
// and cannot be read as an independent miss-latency measurement.
//
// The inside point reads six words of each of its 16 lines rather than one word
// six times, and that is not cosmetic. Reading the same 16 addresses six times
// per pass gave a region of 21 instructions where 96 were intended: the repeated
// references are the same expression and the compiler kept one copy, which would
// have divided the measured value by six against an operation count that still
// said 96. Six distinct words of the same line are six distinct references to
// one line, so the working set stays 1 KB and no two instructions are the same.
//
// The reference is an ALU instruction's constant operand and not an LDC: the
// index is a compile-time constant in every unrolled copy, which is what puts
// the value in the instruction as c[bank][offset]. The chain is dependent
// through the accumulator, so a miss cannot be overlapped with the reference
// behind it and the interval is the sum of the misses rather than the deepest
// one.
//
// The chain alternates addition and exclusive-or, one instruction per reference
// either way. A chain of additions is affine in the accumulator, so its whole
// sweep is one constant plus the accumulator and ptxas hoists the sweep out of
// the loop and leaves the loop adding the precomputed sum: the first listing did
// exactly that, the back edge covered three instructions of the 101 the region
// declares, and the row read 0.556 cycles per reference. Alternating the two
// operations makes the sweep a function of the accumulator that is not affine,
// so there is nothing to precompute and the loop must execute it. The region
// instruction count cannot catch this on its own -- it counts the instructions
// between the two clock reads and not which of them the back edge covers -- so
// the guard is the inside point reading the ALU latency rather than a fraction
// of it.

#include "../harness.cuh"
#include "../row.h"

#define CONSTANT_SET_LINE_WORDS 16  // memory.constant.line_bytes / 4
#define CONSTANT_SET_LINES 256      // 16 KB, past both declared capacities
#define CONSTANT_SET_ITER 64

__constant__ unsigned constant_set_table[CONSTANT_SET_LINES * CONSTANT_SET_LINE_WORDS];

#define CONSTANT_SET_ROW(NAME, LINES, WORDS_PER_LINE)                                    \
  extern "C" __global__ void NAME(RegionOutput out) {                                    \
    unsigned accumulator = out.input[0];                                                 \
    NVARCHSIM_REGION_BEGIN(out);                                                         \
    _Pragma("unroll 1") for (int pass = 0; pass < CONSTANT_SET_ITER; ++pass) {            \
      _Pragma("unroll") for (int word = 0; word < (WORDS_PER_LINE); ++word) {             \
        _Pragma("unroll") for (int line = 0; line < (LINES); ++line) {                    \
          const unsigned value = constant_set_table[line * CONSTANT_SET_LINE_WORDS + word]; \
          if (((line + word) & 1) == 0) {                                                \
            accumulator += value;                                                        \
          } else {                                                                       \
            accumulator ^= value;                                                        \
          }                                                                              \
        }                                                                                \
      }                                                                                  \
    }                                                                                    \
    NVARCHSIM_REGION_END(out,                                                            \
                         static_cast<unsigned long long>(CONSTANT_SET_ITER) *            \
                             static_cast<unsigned long long>(LINES) *                    \
                             static_cast<unsigned long long>(WORDS_PER_LINE),             \
                         static_cast<unsigned long long>(CONSTANT_SET_ITER));            \
    out.sink[blockIdx.x * blockDim.x + threadIdx.x] = static_cast<float>(accumulator);    \
  }                                                                                      \
  static cudaError_t NAME##_launch(const BenchLaunch& launch, const RegionOutput& out) {  \
    return nvarchsim_launch(NAME, launch, out);                                           \
  }

CONSTANT_SET_ROW(constant_set_inside, 16, 6)
CONSTANT_SET_ROW(constant_set_edge24, 24, 4)
CONSTANT_SET_ROW(constant_set_edge32, 32, 3)
CONSTANT_SET_ROW(constant_set_between, 96, 1)
CONSTANT_SET_ROW(constant_set_outside, 256, 1)

static const BenchPointCode kPoints[] = {
    {"constant_set_inside", constant_set_inside_launch},
    {"constant_set_edge24", constant_set_edge24_launch},
    {"constant_set_edge32", constant_set_edge32_launch},
    {"constant_set_between", constant_set_between_launch},
    {"constant_set_outside", constant_set_outside_launch},
};

const BenchPointCode* constant_set_points(unsigned* count) {
  *count = sizeof(kPoints) / sizeof(kPoints[0]);
  return kPoints;
}
