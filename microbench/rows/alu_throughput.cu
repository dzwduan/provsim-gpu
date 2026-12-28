// Row: the fixed-latency pipes' initiation interval. spec-04 section 8.
//
// The row beside this one removes every source of delay except the producer's
// latency. This one removes the latency: eight accumulators per point, each
// instruction independent of the seven before it, so by the time a chain is
// reached again its previous instruction has long written back and the only
// thing left that can hold the warp is the pipe refusing to accept another
// instruction. Cycles divided by instructions is then the interval.
//
//     acc0 = op(acc0, x)     none of these eight wait for each other,
//     acc1 = op(acc1, x)     so what spaces them is the pipe
//     ...                    accepting one every N cycles
//     acc7 = op(acc7, x)
//     acc0 = op(acc0, x)     latency 4 has expired several times over
//
// spec-04 section 8 derives the interval from the unit's width -- one cycle if
// the unit is a full warp wide, two if it is half a warp wide -- so the expected
// value for each point is that rule applied to the lane count the part
// publishes, and the same derivation config/sm_core.txt states in its own
// comments:
//
//     point    A100 (sm_80)                    AD102 (sm_89)
//     ffma     64 FP32/SM = 16/sub-core -> 2   128 FP32/SM = 32/sub-core -> 1
//     iadd3    64 INT32/SM = 16/sub-core -> 2  64 INT32/SM = 16/sub-core -> 2
//     mufu     4/sub-core, outside the rule    4/sub-core, outside the rule
//
// The FP32 point is the one that separates the two parts, and the Ampere host
// checks the instrument before the correlation target is asked: the control-bit
// row's three- and four-chain points already report about 2.03 cycles per FFMA
// on sm_80 with a different kernel, so a number near 2 here is the instrument
// agreeing with itself and with the rule, and a number near 1 on sm_89 is the
// part differing from the Ampere part exactly where the published width says it
// should.
//
// The transcendental point has no expectation of that strength. Its unit is four
// lanes per sub-core, which is narrower than the width rule covers -- section 8
// states the rule never yields more than 2 -- so config/sm_core.txt carries 8 as
// configuration tagged assumed, and this row is what spec-07 owes against it.
// The point is kept and its expectation is tagged assumed, which is the truthful
// tag for a number nobody measured. The two points beside it are what say the
// instrument was working when it reported this one.
//
// Two details of the emitted code are the reason the source reads as it does.
// `rsqrt.approx.f32` is not one instruction: it is MUFU.RSQ wrapped in a
// denormal rescale, three extra instructions per operation inside the region,
// which would make the transcendental point report the rescale and not the unit.
// The ftz form is the one that is MUFU.RSQ alone. And ptxas contracts two
// adjacent `add.s32` into the three-input form of IADD3, so the integer point's
// sixty-four source adds are thirty-two instructions and its operation count
// says thirty-two; the manifest's region instruction count is what fails the run
// if a toolkit stops contracting.

#include "../harness.cuh"
#include "../row.h"

#define ALU_THROUGHPUT_ITER 256
#define ALU_THROUGHPUT_CHAINS 8
#define ALU_THROUGHPUT_ROUNDS 16

// Eight chains, eight rounds, so a chain's own previous instruction is 8 slots
// back: at an interval of 2 that is 16 cycles, four times the longest
// fixed-latency the paper publishes. The seeds differ per chain and are integer
// arithmetic on a value the host wrote, so the region carries no conversion.
#define ALU_THROUGHPUT_ROW(NAME, TYPE, SOURCE_OPS_PER_INSTRUCTION, INIT, BODY, SINK)      \
  extern "C" __global__ void NAME(RegionOutput out) {                                     \
    const unsigned raw0 = out.input[0];                                                    \
    const unsigned raw1 = out.input[1];                                                    \
    TYPE acc[ALU_THROUGHPUT_CHAINS];                                                       \
    _Pragma("unroll") for (unsigned i = 0; i < ALU_THROUGHPUT_CHAINS; ++i) {                \
      acc[i] = (INIT);                                                                     \
    }                                                                                      \
    NVARCHSIM_REGION_BEGIN(out);                                                           \
    _Pragma("unroll 1") for (int pass = 0; pass < ALU_THROUGHPUT_ITER; ++pass) {            \
      _Pragma("unroll") for (int r = 0; r < ALU_THROUGHPUT_ROUNDS; ++r) {                   \
        _Pragma("unroll") for (int i = 0; i < ALU_THROUGHPUT_CHAINS; ++i) {                 \
          BODY;                                                                            \
        }                                                                                  \
      }                                                                                    \
    }                                                                                      \
    NVARCHSIM_REGION_END(out,                                                              \
                         static_cast<unsigned long long>(ALU_THROUGHPUT_ITER) *            \
                             static_cast<unsigned long long>(ALU_THROUGHPUT_ROUNDS) *      \
                             static_cast<unsigned long long>(ALU_THROUGHPUT_CHAINS) /      \
                             static_cast<unsigned long long>(SOURCE_OPS_PER_INSTRUCTION),  \
                         static_cast<unsigned long long>(ALU_THROUGHPUT_ITER));            \
    TYPE folded = acc[0];                                                                   \
    _Pragma("unroll") for (int i = 1; i < ALU_THROUGHPUT_CHAINS; ++i) {                     \
      folded = static_cast<TYPE>(folded + acc[i]);                                          \
    }                                                                                       \
    out.sink[blockIdx.x * blockDim.x + threadIdx.x] = (SINK);                                \
    (void)raw0;                                                                             \
    (void)raw1;                                                                             \
  }                                                                                         \
  static cudaError_t NAME##_launch(const BenchLaunch& launch, const RegionOutput& out) {     \
    return nvarchsim_launch(NAME, launch, out);                                             \
  }

ALU_THROUGHPUT_ROW(alu_throughput_ffma, float, 1, __uint_as_float(raw0 + i),
                   asm volatile("fma.rn.f32 %0, %0, %1, %2;"
                                : "+f"(acc[i])
                                : "f"(__uint_as_float(raw0)), "f"(__uint_as_float(raw1))),
                   folded)

ALU_THROUGHPUT_ROW(alu_throughput_iadd3, unsigned, 2, raw1 + i,
                   asm volatile("add.s32 %0, %0, %1;" : "+r"(acc[i]) : "r"(raw1)),
                   static_cast<float>(folded & 1u))

// The seed is one unit in the last place above 1.0f per chain, and repeated
// inverse square roots of a value near one stay near one, so no operation of
// this point runs at a denormal rate.
ALU_THROUGHPUT_ROW(alu_throughput_mufu, float, 1, __uint_as_float(raw0 + i),
                   asm volatile("rsqrt.approx.ftz.f32 %0, %0;" : "+f"(acc[i])), folded)

static const BenchPointCode kPoints[] = {
    {"alu_throughput_ffma", alu_throughput_ffma_launch},
    {"alu_throughput_iadd3", alu_throughput_iadd3_launch},
    {"alu_throughput_mufu", alu_throughput_mufu_launch},
};

const BenchPointCode* alu_throughput_points(unsigned* count) {
  *count = sizeof(kPoints) / sizeof(kPoints[0]);
  return kPoints;
}
