// Row: the register file's banks, spec-04 section 7.
//
// The file is two banks with one read port each, and the bank of a register is
// its index modulo two. Two source operands of one instruction that land in the
// same bank cannot be read in the same cycle, so the operand read of a row costs
// as many cycles as the busiest bank owes it, and a warp issuing such rows back
// to back is spaced by that cost once it exceeds the pipe's own interval:
//
//     bank 0   R6      R8              one read each: the two ports work in
//     bank 1   R7                      parallel and the row costs one cycle
//
//     bank 0   R6  R8  R10             three reads, one port: three cycles,
//     bank 1   --                      and the pipe sees a row every three
//
// What this row sweeps is the number of distinct registers one instruction
// reads, from one to three, with the reuse cache defeated in every point so that
// every source operand reaches the file. The cache is defeated by rotating eight
// chains whose multiplier and addend registers differ per chain: no two adjacent
// instructions present the same register at the same operand position, which is
// the condition ptxas sets a reuse flag under. The row beside this one sweeps
// that flag instead and holds the operand count fixed.
//
// The expectation is the busiest bank's read count, floored by the pipe's
// interval, and it is computed per architecture from the register numbers in the
// stored region listing rather than assumed: which registers ptxas picks is its
// decision, the listing is stored with every measurement, and the bank of a
// register is the one structural rule this row rests on.
//
//     point           reads          sm_80                    sm_89
//     one_register    R,R,R          max(2, banks) = 2        max(1, banks)
//     two_registers   R,M,R          max(2, banks) = 2        max(1, banks)
//     three_registers R,M,A          max(2, banks) = 2        max(1, banks)
//
// The Ampere host cannot see this mechanism and the row says so rather than
// pretending otherwise: the FMA pipe there accepts one instruction every two
// cycles, which is at least what any bank distribution over three reads costs,
// so all three points are predicted at the interval and what they check is the
// instrument. The correlation target accepts one every cycle, so the port limit
// is what remains when the interval is gone, and that is where the number this
// row exists for is read.
//
// Every point issues the same instruction class from eight independent chains,
// so nothing here waits for a result: the eight are far enough apart that a
// chain's previous instruction wrote back long before the chain is reached
// again, which is the same construction the fixed-latency throughput row uses
// and for the same reason.

#include "../harness.cuh"
#include "../row.h"

#define RF_BANK_ITER 256
#define RF_BANK_CHAINS 8
#define RF_BANK_ROUNDS 16

// The multiplier of chain i is i units in the last place below 1.0f and its
// addend is i + 8 above it, both derived inside the kernel from a word the host
// wrote, so neither is a compile-time constant and neither can be folded into an
// immediate. The two ranges are disjoint, which is what makes the three-register
// point read three distinct registers on every one of the eight chains rather
// than on seven of them. A chain seeded at zero and multiplied by a value near
// one stays at zero; a chain that also adds grows by about one per operation and
// reaches 32768 over the region, so no point overflows and none reaches a
// denormal.
#define RF_BANK_ROW(NAME, BODY)                                                            \
  extern "C" __global__ void NAME(RegionOutput out) {                                      \
    const unsigned raw0 = out.input[0];                                                    \
    const unsigned raw1 = out.input[1];                                                    \
    float acc[RF_BANK_CHAINS];                                                             \
    float mul[RF_BANK_CHAINS];                                                             \
    float add[RF_BANK_CHAINS];                                                             \
    _Pragma("unroll") for (unsigned i = 0; i < RF_BANK_CHAINS; ++i) {                       \
      acc[i] = __uint_as_float(raw1);                                                      \
      mul[i] = __uint_as_float(raw0 - i);                                                  \
      add[i] = __uint_as_float(raw0 + i + RF_BANK_CHAINS);                                 \
    }                                                                                      \
    NVARCHSIM_REGION_BEGIN(out);                                                           \
    _Pragma("unroll 1") for (int pass = 0; pass < RF_BANK_ITER; ++pass) {                   \
      _Pragma("unroll") for (int r = 0; r < RF_BANK_ROUNDS; ++r) {                          \
        _Pragma("unroll") for (int i = 0; i < RF_BANK_CHAINS; ++i) {                        \
          BODY;                                                                            \
        }                                                                                  \
      }                                                                                    \
    }                                                                                      \
    NVARCHSIM_REGION_END(out,                                                              \
                         static_cast<unsigned long long>(RF_BANK_ITER) *                   \
                             static_cast<unsigned long long>(RF_BANK_ROUNDS) *             \
                             static_cast<unsigned long long>(RF_BANK_CHAINS),              \
                         static_cast<unsigned long long>(RF_BANK_ITER));                   \
    float folded = acc[0];                                                                 \
    _Pragma("unroll") for (int i = 1; i < RF_BANK_CHAINS; ++i) {                            \
      folded += acc[i];                                                                    \
    }                                                                                      \
    out.sink[blockIdx.x * blockDim.x + threadIdx.x] = folded;                               \
  }                                                                                         \
  static cudaError_t NAME##_launch(const BenchLaunch& launch, const RegionOutput& out) {    \
    return nvarchsim_launch(NAME, launch, out);                                             \
  }

// One register in three operand positions. Whether that is one read of one bank
// or three is what this point asks: the file sees one register, the operand
// collector this part does not have would have seen three requests.
RF_BANK_ROW(rf_bank_one_register, asm volatile("fma.rn.f32 %0, %0, %0, %0;" : "+f"(acc[i])))

// Two registers, the accumulator twice and the multiplier once.
RF_BANK_ROW(rf_bank_two_registers,
            asm volatile("fma.rn.f32 %0, %0, %1, %0;" : "+f"(acc[i]) : "f"(mul[i])))

// Three registers, one per operand position, none of them shared with the
// instruction before or after.
RF_BANK_ROW(rf_bank_three_registers, asm volatile("fma.rn.f32 %0, %0, %1, %2;"
                                                  : "+f"(acc[i])
                                                  : "f"(mul[i]), "f"(add[i])))

static const BenchPointCode kPoints[] = {
    {"rf_bank_one_register", rf_bank_one_register_launch},
    {"rf_bank_two_registers", rf_bank_two_registers_launch},
    {"rf_bank_three_registers", rf_bank_three_registers_launch},
};

const BenchPointCode* rf_bank_conflict_points(unsigned* count) {
  *count = sizeof(kPoints) / sizeof(kPoints[0]);
  return kPoints;
}
