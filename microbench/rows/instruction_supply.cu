// Row: instruction supply, spec-04 section 3.
//
// A warp cannot issue an instruction the front end has not delivered. spec-04
// section 3 gives the delivery two cache levels and a stream buffer ahead of
// them, and config/sm_core.txt sizes them: 128-byte lines of eight 16-byte
// instructions, an L0 of 16 sets by 4 ways per sub-core, which is 8 KB, and a
// shared L1 of 64 sets by 8 ways, which is 64 KB. The stream buffer is the one
// structure the paper fixes and the one whose depth spec-04 section 11 sweeps,
// because a sequential stream that it covers costs nothing at all and the same
// stream without it costs a line fill every eight instructions.
//
// The row sweeps the static footprint a warp walks through and reports what one
// instruction of it costs. The body is independent FFMA over eight accumulators
// so that the rate is the issue rate and not a dependence chain: whatever the
// supply cannot deliver shows up directly, and a footprint that the supply
// covers reads the FMA pipe's acceptance interval, which the alu_throughput row
// measures on both parts.
//
//     point       blocks   footprint   what it exceeds under spec-04
//     1_block        1      8.3 KB     nothing
//     4_blocks       4     33.1 KB     the L0, not the L1
//     5_blocks       5     41.4 KB     the L0, not the L1
//     6_blocks       6     49.7 KB     the L0, not the L1
//     7_blocks       7     58.0 KB     the L0, not the L1
//     8_blocks       8     66.3 KB     the L0, and the L1 by four per cent
//     12_blocks     12     99.4 KB     both, by half again
//     16_blocks     16    132.5 KB     both, the L1 by twice
//     32_blocks     32    265.0 KB     both, the L1 by four times
//
// The 41.4, 49.7 and 58.0 KB points refine the interval between the earlier
// 33.1 KB point and the first footprint past the configured 64 KB L1. They read
// whether the front end still supplies the FMA issue interval; they do not by
// themselves distinguish cache capacity from the stream buffer ahead of it.
//
// The footprint is built out of separate functions rather than out of one long
// straight line, and that is what keeps the row readable in the record. A
// region is stored in full in docs/validation, so a quarter of a megabyte of
// straight-line code would be a quarter of a million lines of stored listing
// per host; here the region is the loop and its calls, twenty-odd
// instructions, and the code the fetch walks lives in the called functions.
// What the region measures is unchanged by that -- the calls are inside it, the
// warp walks every instruction of every block it calls -- and the cost of the
// call itself is two instructions in five hundred and twenty.
//
// The blocks are called in the same order every pass, so a level that cannot
// hold the whole footprint misses on every line of it: a cyclic walk of a
// working set larger than a capacity evicts exactly what it is about to want
// next. That is what makes the step sharp rather than gradual, and it is why
// the sweep multiplies the footprint rather than growing it.
//
// The blocks are textually distinct -- each opens with an add of its own
// constant -- because thirty-two identical functions are thirty-two chances for
// the toolchain to emit one and call it thirty-two times, which would leave the
// row measuring an 8 KB footprint at every point while still producing a
// number. The manifest records the count of block functions the listing holds
// as well as the region's instruction count.

#include "../harness.cuh"
#include "../row.h"

// Passes and calls are chosen together so that every point executes about the
// same number of instructions: the small footprint goes round its one block a
// thousand times and the large one goes round its thirty-two blocks thirty-two
// times. A point that ran fewer instructions would carry more of the first,
// cold pass in its value. A block count that does not divide the budget runs
// the passes that fit -- twelve blocks run 85 passes and 1020 calls -- and the
// operation count is formed from the passes rather than from the budget, so the
// value is cycles over instructions actually walked at every point.
#define INSTRUCTION_SUPPLY_TOTAL_CALLS 1024

// Instructions in one block as the listing holds them, which is what the value
// divides by. It is read from the listing and not from the source: the source
// asks for 512 FFMA and the block also carries eight seeds, seven adds, the
// multiply-add that returns and the return itself. The one-block and four-block
// kernels hold 531 on both parts and so does every block of the sm_89
// sixteen and thirty-two. CUDA 12.6 also emits 531 for the sm_89 five-block
// point, but 530 for its six- and seven-block points and the existing
// eight-block point; sm_80 sixteen and thirty-two hold 530 as well. Their
// reported values are therefore low by 0.19 per cent, which is recorded here
// rather than corrected in a divisor that would then differ between points and
// architectures in the one binary.
#define INSTRUCTION_SUPPLY_BLOCK_INSTRUCTIONS 531

// One block: 512 independent FFMA over eight accumulators, ahead of them eight
// adds of eight constants that no other block uses, and a reduction that keeps
// all eight live.
//
// The eight seeds are not decoration. Eight chains that begin at the same value
// and run the same operation are eight copies of one value, and the toolchain
// merges them however the asm is written: with one seed this block compiled to
// three chains and 216 instructions rather than eight and 520, which is a
// footprint of two fifths of the one the point names. The seeds also carry the
// block index, so no two blocks are the same code either.
//
// b is zero, so the reduction multiplied by it returns a unchanged and the
// value handed from block to block is 1.0f at every call. The chains are
// fma(x, 1.0f, 0.0f) throughout: no denormal, no overflow, and no operand whose
// class could change what the pipe costs partway through a point.
#define INSTRUCTION_SUPPLY_BLOCK(NAME, T0, T1, T2, T3, T4, T5, T6, T7)               \
  __device__ __noinline__ float NAME(float a, float b) {                             \
    float x0 = a, x1 = a, x2 = a, x3 = a, x4 = a, x5 = a, x6 = a, x7 = a;            \
    asm volatile("add.f32 %0, %0, " T0 ";" : "+f"(x0));                              \
    asm volatile("add.f32 %0, %0, " T1 ";" : "+f"(x1));                              \
    asm volatile("add.f32 %0, %0, " T2 ";" : "+f"(x2));                              \
    asm volatile("add.f32 %0, %0, " T3 ";" : "+f"(x3));                              \
    asm volatile("add.f32 %0, %0, " T4 ";" : "+f"(x4));                              \
    asm volatile("add.f32 %0, %0, " T5 ";" : "+f"(x5));                              \
    asm volatile("add.f32 %0, %0, " T6 ";" : "+f"(x6));                              \
    asm volatile("add.f32 %0, %0, " T7 ";" : "+f"(x7));                              \
    _Pragma("unroll") for (int i = 0; i < 64; ++i) {                                  \
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x0) : "f"(a), "f"(b));         \
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x1) : "f"(a), "f"(b));         \
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x2) : "f"(a), "f"(b));         \
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x3) : "f"(a), "f"(b));         \
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x4) : "f"(a), "f"(b));         \
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x5) : "f"(a), "f"(b));         \
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x6) : "f"(a), "f"(b));         \
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x7) : "f"(a), "f"(b));         \
    }                                                                                 \
    return (((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))) * b + a;               \
  }

INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_00, "0f3F800001", "0f3F800002", "0f3F800003", "0f3F800004", "0f3F800005", "0f3F800006", "0f3F800007", "0f3F800008")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_01, "0f3F800009", "0f3F80000A", "0f3F80000B", "0f3F80000C", "0f3F80000D", "0f3F80000E", "0f3F80000F", "0f3F800010")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_02, "0f3F800011", "0f3F800012", "0f3F800013", "0f3F800014", "0f3F800015", "0f3F800016", "0f3F800017", "0f3F800018")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_03, "0f3F800019", "0f3F80001A", "0f3F80001B", "0f3F80001C", "0f3F80001D", "0f3F80001E", "0f3F80001F", "0f3F800020")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_04, "0f3F800021", "0f3F800022", "0f3F800023", "0f3F800024", "0f3F800025", "0f3F800026", "0f3F800027", "0f3F800028")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_05, "0f3F800029", "0f3F80002A", "0f3F80002B", "0f3F80002C", "0f3F80002D", "0f3F80002E", "0f3F80002F", "0f3F800030")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_06, "0f3F800031", "0f3F800032", "0f3F800033", "0f3F800034", "0f3F800035", "0f3F800036", "0f3F800037", "0f3F800038")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_07, "0f3F800039", "0f3F80003A", "0f3F80003B", "0f3F80003C", "0f3F80003D", "0f3F80003E", "0f3F80003F", "0f3F800040")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_08, "0f3F800041", "0f3F800042", "0f3F800043", "0f3F800044", "0f3F800045", "0f3F800046", "0f3F800047", "0f3F800048")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_09, "0f3F800049", "0f3F80004A", "0f3F80004B", "0f3F80004C", "0f3F80004D", "0f3F80004E", "0f3F80004F", "0f3F800050")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_10, "0f3F800051", "0f3F800052", "0f3F800053", "0f3F800054", "0f3F800055", "0f3F800056", "0f3F800057", "0f3F800058")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_11, "0f3F800059", "0f3F80005A", "0f3F80005B", "0f3F80005C", "0f3F80005D", "0f3F80005E", "0f3F80005F", "0f3F800060")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_12, "0f3F800061", "0f3F800062", "0f3F800063", "0f3F800064", "0f3F800065", "0f3F800066", "0f3F800067", "0f3F800068")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_13, "0f3F800069", "0f3F80006A", "0f3F80006B", "0f3F80006C", "0f3F80006D", "0f3F80006E", "0f3F80006F", "0f3F800070")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_14, "0f3F800071", "0f3F800072", "0f3F800073", "0f3F800074", "0f3F800075", "0f3F800076", "0f3F800077", "0f3F800078")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_15, "0f3F800079", "0f3F80007A", "0f3F80007B", "0f3F80007C", "0f3F80007D", "0f3F80007E", "0f3F80007F", "0f3F800080")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_16, "0f3F800081", "0f3F800082", "0f3F800083", "0f3F800084", "0f3F800085", "0f3F800086", "0f3F800087", "0f3F800088")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_17, "0f3F800089", "0f3F80008A", "0f3F80008B", "0f3F80008C", "0f3F80008D", "0f3F80008E", "0f3F80008F", "0f3F800090")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_18, "0f3F800091", "0f3F800092", "0f3F800093", "0f3F800094", "0f3F800095", "0f3F800096", "0f3F800097", "0f3F800098")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_19, "0f3F800099", "0f3F80009A", "0f3F80009B", "0f3F80009C", "0f3F80009D", "0f3F80009E", "0f3F80009F", "0f3F8000A0")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_20, "0f3F8000A1", "0f3F8000A2", "0f3F8000A3", "0f3F8000A4", "0f3F8000A5", "0f3F8000A6", "0f3F8000A7", "0f3F8000A8")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_21, "0f3F8000A9", "0f3F8000AA", "0f3F8000AB", "0f3F8000AC", "0f3F8000AD", "0f3F8000AE", "0f3F8000AF", "0f3F8000B0")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_22, "0f3F8000B1", "0f3F8000B2", "0f3F8000B3", "0f3F8000B4", "0f3F8000B5", "0f3F8000B6", "0f3F8000B7", "0f3F8000B8")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_23, "0f3F8000B9", "0f3F8000BA", "0f3F8000BB", "0f3F8000BC", "0f3F8000BD", "0f3F8000BE", "0f3F8000BF", "0f3F8000C0")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_24, "0f3F8000C1", "0f3F8000C2", "0f3F8000C3", "0f3F8000C4", "0f3F8000C5", "0f3F8000C6", "0f3F8000C7", "0f3F8000C8")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_25, "0f3F8000C9", "0f3F8000CA", "0f3F8000CB", "0f3F8000CC", "0f3F8000CD", "0f3F8000CE", "0f3F8000CF", "0f3F8000D0")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_26, "0f3F8000D1", "0f3F8000D2", "0f3F8000D3", "0f3F8000D4", "0f3F8000D5", "0f3F8000D6", "0f3F8000D7", "0f3F8000D8")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_27, "0f3F8000D9", "0f3F8000DA", "0f3F8000DB", "0f3F8000DC", "0f3F8000DD", "0f3F8000DE", "0f3F8000DF", "0f3F8000E0")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_28, "0f3F8000E1", "0f3F8000E2", "0f3F8000E3", "0f3F8000E4", "0f3F8000E5", "0f3F8000E6", "0f3F8000E7", "0f3F8000E8")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_29, "0f3F8000E9", "0f3F8000EA", "0f3F8000EB", "0f3F8000EC", "0f3F8000ED", "0f3F8000EE", "0f3F8000EF", "0f3F8000F0")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_30, "0f3F8000F1", "0f3F8000F2", "0f3F8000F3", "0f3F8000F4", "0f3F8000F5", "0f3F8000F6", "0f3F8000F7", "0f3F8000F8")
INSTRUCTION_SUPPLY_BLOCK(instruction_supply_body_31, "0f3F8000F9", "0f3F8000FA", "0f3F8000FB", "0f3F8000FC", "0f3F8000FD", "0f3F8000FE", "0f3F8000FF", "0f3F800100")

#define INSTRUCTION_SUPPLY_CALL(N) acc = instruction_supply_body_##N(acc, seed);

#define INSTRUCTION_SUPPLY_CALLS_01                              \
  INSTRUCTION_SUPPLY_CALL(00)

#define INSTRUCTION_SUPPLY_CALLS_04                              \
  INSTRUCTION_SUPPLY_CALLS_01                                    \
  INSTRUCTION_SUPPLY_CALL(01) \
  INSTRUCTION_SUPPLY_CALL(02) \
  INSTRUCTION_SUPPLY_CALL(03)

#define INSTRUCTION_SUPPLY_CALLS_05                              \
  INSTRUCTION_SUPPLY_CALLS_04                                    \
  INSTRUCTION_SUPPLY_CALL(04)

#define INSTRUCTION_SUPPLY_CALLS_06                              \
  INSTRUCTION_SUPPLY_CALLS_05                                    \
  INSTRUCTION_SUPPLY_CALL(05)

#define INSTRUCTION_SUPPLY_CALLS_07                              \
  INSTRUCTION_SUPPLY_CALLS_06                                    \
  INSTRUCTION_SUPPLY_CALL(06)

#define INSTRUCTION_SUPPLY_CALLS_08                              \
  INSTRUCTION_SUPPLY_CALLS_07                                    \
  INSTRUCTION_SUPPLY_CALL(07)

#define INSTRUCTION_SUPPLY_CALLS_12                              \
  INSTRUCTION_SUPPLY_CALLS_08                                    \
  INSTRUCTION_SUPPLY_CALL(08) \
  INSTRUCTION_SUPPLY_CALL(09) \
  INSTRUCTION_SUPPLY_CALL(10) \
  INSTRUCTION_SUPPLY_CALL(11)

#define INSTRUCTION_SUPPLY_CALLS_16                              \
  INSTRUCTION_SUPPLY_CALLS_12                                    \
  INSTRUCTION_SUPPLY_CALL(12) \
  INSTRUCTION_SUPPLY_CALL(13) \
  INSTRUCTION_SUPPLY_CALL(14) \
  INSTRUCTION_SUPPLY_CALL(15)

#define INSTRUCTION_SUPPLY_CALLS_32                              \
  INSTRUCTION_SUPPLY_CALLS_16                                    \
  INSTRUCTION_SUPPLY_CALL(16) \
  INSTRUCTION_SUPPLY_CALL(17) \
  INSTRUCTION_SUPPLY_CALL(18) \
  INSTRUCTION_SUPPLY_CALL(19) \
  INSTRUCTION_SUPPLY_CALL(20) \
  INSTRUCTION_SUPPLY_CALL(21) \
  INSTRUCTION_SUPPLY_CALL(22) \
  INSTRUCTION_SUPPLY_CALL(23) \
  INSTRUCTION_SUPPLY_CALL(24) \
  INSTRUCTION_SUPPLY_CALL(25) \
  INSTRUCTION_SUPPLY_CALL(26) \
  INSTRUCTION_SUPPLY_CALL(27) \
  INSTRUCTION_SUPPLY_CALL(28) \
  INSTRUCTION_SUPPLY_CALL(29) \
  INSTRUCTION_SUPPLY_CALL(30) \
  INSTRUCTION_SUPPLY_CALL(31)

// One kernel per point. The pass loop is not unrolled -- its back edge is one
// instruction against the five hundred the calls walk -- and the calls in it
// are the sweep.
#define INSTRUCTION_SUPPLY_ROW(NAME, BLOCKS, CALLS)                                            \
  extern "C" __global__ void NAME(RegionOutput out) {                                          \
    const unsigned raw0 = out.input[0];                                                        \
    const unsigned raw1 = out.input[1];                                                        \
    const float seed = __uint_as_float(raw1);                                                  \
    float acc = __uint_as_float(raw0);                                                         \
    const int passes = INSTRUCTION_SUPPLY_TOTAL_CALLS / (BLOCKS);                              \
    NVARCHSIM_REGION_BEGIN(out);                                                               \
    _Pragma("unroll 1") for (int pass = 0; pass < passes; ++pass) {                            \
      CALLS                                                                                    \
    }                                                                                          \
    NVARCHSIM_REGION_END(                                                                      \
        out,                                                                                   \
        static_cast<unsigned long long>(INSTRUCTION_SUPPLY_TOTAL_CALLS / (BLOCKS)) *           \
            static_cast<unsigned long long>(BLOCKS) *                                          \
            static_cast<unsigned long long>(INSTRUCTION_SUPPLY_BLOCK_INSTRUCTIONS),            \
        static_cast<unsigned long long>(INSTRUCTION_SUPPLY_TOTAL_CALLS / (BLOCKS)));           \
    out.sink[blockIdx.x * blockDim.x + threadIdx.x] = acc;                                     \
  }                                                                                            \
  static cudaError_t NAME##_launch(const BenchLaunch& launch, const RegionOutput& out) {       \
    return nvarchsim_launch(NAME, launch, out);                                                \
  }

INSTRUCTION_SUPPLY_ROW(instruction_supply_1_block, 1, INSTRUCTION_SUPPLY_CALLS_01)
INSTRUCTION_SUPPLY_ROW(instruction_supply_4_blocks, 4, INSTRUCTION_SUPPLY_CALLS_04)
INSTRUCTION_SUPPLY_ROW(instruction_supply_5_blocks, 5, INSTRUCTION_SUPPLY_CALLS_05)
INSTRUCTION_SUPPLY_ROW(instruction_supply_6_blocks, 6, INSTRUCTION_SUPPLY_CALLS_06)
INSTRUCTION_SUPPLY_ROW(instruction_supply_7_blocks, 7, INSTRUCTION_SUPPLY_CALLS_07)
INSTRUCTION_SUPPLY_ROW(instruction_supply_8_blocks, 8, INSTRUCTION_SUPPLY_CALLS_08)
INSTRUCTION_SUPPLY_ROW(instruction_supply_12_blocks, 12, INSTRUCTION_SUPPLY_CALLS_12)
INSTRUCTION_SUPPLY_ROW(instruction_supply_16_blocks, 16, INSTRUCTION_SUPPLY_CALLS_16)
INSTRUCTION_SUPPLY_ROW(instruction_supply_32_blocks, 32, INSTRUCTION_SUPPLY_CALLS_32)

static const BenchPointCode kPoints[] = {
    {"instruction_supply_1_block", instruction_supply_1_block_launch},
    {"instruction_supply_4_blocks", instruction_supply_4_blocks_launch},
    {"instruction_supply_5_blocks", instruction_supply_5_blocks_launch},
    {"instruction_supply_6_blocks", instruction_supply_6_blocks_launch},
    {"instruction_supply_7_blocks", instruction_supply_7_blocks_launch},
    {"instruction_supply_8_blocks", instruction_supply_8_blocks_launch},
    {"instruction_supply_12_blocks", instruction_supply_12_blocks_launch},
    {"instruction_supply_16_blocks", instruction_supply_16_blocks_launch},
    {"instruction_supply_32_blocks", instruction_supply_32_blocks_launch},
};

const BenchPointCode* instruction_supply_points(unsigned* count) {
  *count = sizeof(kPoints) / sizeof(kPoints[0]);
  return kPoints;
}
