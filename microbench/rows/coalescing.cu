// Row: coalescing, spec-05 section 3.
//
// One warp-level global access becomes as many requests as it touches lines.
// spec-05 section 3 forms the line from the logical allocation offset under
// assumption A1, and memory.line_bytes is 128, so 32 lanes reading 4 bytes each
// at a stride of S words touch S lines for S up to 32:
//
//     stride (words)   bytes spanned   lines   requests
//     1                128             1       1
//     8                1024            8       8
//     32               4096            32      32
//
// Each request occupies the L1 port, which spec-05 section 6 gives 64 bytes per
// cycle, so a 128-byte line-sized request holds it for two cycles; that is the
// same one-request-every-two-cycles the shared side of spec-04 section 9 states
// and the same number the shared bank conflict row measures. Below two requests
// the sub-core's own address calculation rate of one per four cycles binds. The
// expected value is therefore max(4, 2 * requests) and the row is the coalescer
// alone: the working set is 8 KB, every access after the first pass is an L1
// hit, and no load in the region waits for anything the region loads.
//
// Four things about the shape of the region, three of which are what ptxas does
// to a loop of loads nothing consumes.
//
// The buffer is the harness's dedicated 16 KB input allocation and not the
// sink. Every block reads it and no block writes it, so the 216 or 432 blocks of
// a launch cannot invalidate each other's lines in the middle of a measurement;
// a per-block slice of the sink is 128 bytes, which is one line and cannot hold
// a 32-line access at all. A runtime allocation also gives the trace the
// identity it needs to encode each lane as (allocation, offset).
//
// The loads carry their group offset as a PTX immediate rather than in a
// register, so one pass is 32 loads and no address arithmetic. The offsets are
// multiples of the line size, so shifting from one to the next moves the whole
// warp to the next line and never splits an access that would otherwise be one
// request.
//
// The base register is exclusive-ored with a runtime zero once per pass. Without
// it the 32 loads are loop-invariant -- same addresses, no store in the loop --
// and ptxas hoists them out, which is what it did to the first listing of the
// sub-core memory row.
//
// Each pass consumes the values the previous pass loaded before it issues its
// own, which is what keeps the loads in the loop. A destination register that is
// overwritten on the next iteration and read nowhere else is dead in every
// iteration but the last, and ptxas sinks such a load past the back edge: the
// first listing of this row measured 0.86 cycles per load because all 32 loads
// stood after the loop and the loop held nothing but the exclusive-or. Reading
// the values one pass after they arrive makes every load live across the back
// edge and puts no load's latency in the interval, because the consumer of a
// pass's loads issues a whole pass later.
//
// The consumer is 16 fused multiply-adds rather than 32 additions: one FFMA
// takes two of the loaded values as its multiplicands, so 16 instructions retire
// all 32 registers, and the eight accumulators keep the consumer from becoming a
// dependent chain of its own. Halving it did not change what the row reads --
// a800 measured 5.083, 17.123 and 65.114 with 32 additions and 5.206, 17.124 and
// 65.109 with 16 fused multiply-adds -- which locates the residue every point
// carries. It is about 36 cycles per pass, it is the same 36 whether the pass
// issues 32 requests or 1024, and it is therefore the loop and not the loads:
// the row's differences, 11.92 and 47.99 against 12 and 48, do not carry it.

#include "../harness.cuh"
#include "../row.h"

#define COALESCING_ITER 256
#define COALESCING_LOADS 32
#define COALESCING_ACCUMULATORS 8

#define COALESCING_LOAD(DST, BASE, OFFSET) \
  asm volatile("ld.global.f32 %0, [%1 + " #OFFSET "];" : "=f"(DST) : "l"(BASE))

#define COALESCING_PASS(BASE, VALUE)         \
  COALESCING_LOAD(VALUE[0], BASE, 0);        \
  COALESCING_LOAD(VALUE[1], BASE, 128);      \
  COALESCING_LOAD(VALUE[2], BASE, 256);      \
  COALESCING_LOAD(VALUE[3], BASE, 384);      \
  COALESCING_LOAD(VALUE[4], BASE, 512);      \
  COALESCING_LOAD(VALUE[5], BASE, 640);      \
  COALESCING_LOAD(VALUE[6], BASE, 768);      \
  COALESCING_LOAD(VALUE[7], BASE, 896);      \
  COALESCING_LOAD(VALUE[8], BASE, 1024);     \
  COALESCING_LOAD(VALUE[9], BASE, 1152);     \
  COALESCING_LOAD(VALUE[10], BASE, 1280);    \
  COALESCING_LOAD(VALUE[11], BASE, 1408);    \
  COALESCING_LOAD(VALUE[12], BASE, 1536);    \
  COALESCING_LOAD(VALUE[13], BASE, 1664);    \
  COALESCING_LOAD(VALUE[14], BASE, 1792);    \
  COALESCING_LOAD(VALUE[15], BASE, 1920);    \
  COALESCING_LOAD(VALUE[16], BASE, 2048);    \
  COALESCING_LOAD(VALUE[17], BASE, 2176);    \
  COALESCING_LOAD(VALUE[18], BASE, 2304);    \
  COALESCING_LOAD(VALUE[19], BASE, 2432);    \
  COALESCING_LOAD(VALUE[20], BASE, 2560);    \
  COALESCING_LOAD(VALUE[21], BASE, 2688);    \
  COALESCING_LOAD(VALUE[22], BASE, 2816);    \
  COALESCING_LOAD(VALUE[23], BASE, 2944);    \
  COALESCING_LOAD(VALUE[24], BASE, 3072);    \
  COALESCING_LOAD(VALUE[25], BASE, 3200);    \
  COALESCING_LOAD(VALUE[26], BASE, 3328);    \
  COALESCING_LOAD(VALUE[27], BASE, 3456);    \
  COALESCING_LOAD(VALUE[28], BASE, 3584);    \
  COALESCING_LOAD(VALUE[29], BASE, 3712);    \
  COALESCING_LOAD(VALUE[30], BASE, 3840);    \
  COALESCING_LOAD(VALUE[31], BASE, 3968)

#define COALESCING_ROW(NAME, STRIDE)                                                  \
  extern "C" __global__ void NAME(RegionOutput out) {                                  \
    const unsigned long long zero = out.input[1];                                      \
    unsigned long long base = reinterpret_cast<unsigned long long>(                    \
        &out.input[(threadIdx.x & 31u) * (STRIDE)]);                                   \
    float value[COALESCING_LOADS];                                                     \
    _Pragma("unroll") for (int k = 0; k < COALESCING_LOADS; ++k) { value[k] = 0.f; }   \
    float total[COALESCING_ACCUMULATORS];                                              \
    _Pragma("unroll") for (int k = 0; k < COALESCING_ACCUMULATORS; ++k) {               \
      total[k] = 0.f;                                                                  \
    }                                                                                  \
    NVARCHSIM_REGION_BEGIN(out);                                                       \
    _Pragma("unroll 1") for (int pass = 0; pass < COALESCING_ITER; ++pass) {            \
      _Pragma("unroll") for (int k = 0; k < COALESCING_LOADS / 2; ++k) {                \
        total[k & (COALESCING_ACCUMULATORS - 1)] =                                      \
            fmaf(value[2 * k], value[2 * k + 1],                                        \
                 total[k & (COALESCING_ACCUMULATORS - 1)]);                             \
      }                                                                                \
      asm volatile("xor.b64 %0, %0, %1;" : "+l"(base) : "l"(zero));                     \
      COALESCING_PASS(base, value);                                                    \
    }                                                                                  \
    NVARCHSIM_REGION_END(out,                                                          \
                         static_cast<unsigned long long>(COALESCING_ITER) *            \
                             static_cast<unsigned long long>(COALESCING_LOADS),        \
                         static_cast<unsigned long long>(COALESCING_ITER));            \
    float sum = 0.f;                                                                   \
    _Pragma("unroll") for (int k = 0; k < COALESCING_ACCUMULATORS; ++k) {                \
      sum += total[k];                                                                 \
    }                                                                                  \
    out.sink[blockIdx.x * blockDim.x + threadIdx.x] = sum;                              \
  }                                                                                    \
  static cudaError_t NAME##_launch(const BenchLaunch& launch, const RegionOutput& out) { \
    return nvarchsim_launch(NAME, launch, out);                                         \
  }

COALESCING_ROW(coalescing_line01, 1u)
COALESCING_ROW(coalescing_line08, 8u)
COALESCING_ROW(coalescing_line32, 32u)

static const BenchPointCode kPoints[] = {
    {"coalescing_line01", coalescing_line01_launch},
    {"coalescing_line08", coalescing_line08_launch},
    {"coalescing_line32", coalescing_line32_launch},
};

const BenchPointCode* coalescing_points(unsigned* count) {
  *count = sizeof(kPoints) / sizeof(kPoints[0]);
  return kPoints;
}
