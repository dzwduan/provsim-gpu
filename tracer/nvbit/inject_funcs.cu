// The functions NVBit injects into the traced kernel, spec-02 sections 5 and 7.
//
// Everything the capture stage does at run time is here, and the file is short
// on purpose: this code runs once per basic block and once per instrumented
// instruction of every warp, so a decision taken here is a decision taken
// billions of times. Every classification the container needs was already taken
// in the static pass, which runs once per instruction of a module; what is left
// is identity, a mask, and the addresses, because those are the only things
// that are not a function of the module image.
//
// None of them returns early on a false guard predicate. A memory, operand or
// predicate record has to arrive for every execution of the instruction it
// belongs to, including the execution where no lane passed the predicate,
// because the encode stage walks a block's instructions in program order and
// reads one record for each instruction that captures. A record suppressed
// because its mask was empty would shift every record after it in that warp
// onto the wrong instruction. So the mask is pushed and may be zero, and the
// early return NVBit's own tools make is exactly what this must not do.
//
// The identity in every record is (launch_seq, warp_slot). warp_slot is
// NVBit's get_global_warp_id(), whose expression the encode stage restates in
// tracer::warp_slot_of_key and inverts in warp_key_of_slot; the two are checked
// against each other in tests/tracer/encoder_test.cpp. Using NVBit's helper
// rather than composing the index here is what keeps the pair to one
// expression.

#include <cstdint>

/* NVBit's device-side helpers: get_global_warp_id, get_laneid. */
#include "utils/utils.h"

/* NVBit's GPU-to-CPU channel. */
#include "utils/channel.hpp"

#include "trace/trace_seam.h"
#include "tracer/host/spool_record.h"

namespace {

using nvarchsim::tracer::kLanesPerWarp;
using nvarchsim::tracer::kMaxSpoolRecordBytes;
using nvarchsim::tracer::SpoolRecord;

// The twenty bytes every record starts with. The warp slot is read here rather
// than passed in because it is not a launch constant: one launch has many
// warps and the value is per-warp state.
__device__ __forceinline__ SpoolRecord spool_head(std::uint8_t kind, std::uint32_t launch_seq,
                                                  std::uint32_t subject, std::uint32_t mask,
                                                  std::uint8_t addr_count) {
  SpoolRecord record;
  record.kind = kind;
  record.addr_count = addr_count;
  record.reserved = 0;
  record.launch_seq = launch_seq;
  record.warp_slot = static_cast<std::uint32_t>(get_global_warp_id());
  record.subject = subject;
  record.mask = mask;
  return record;
}

// One 64-bit value per executing lane, gathered and pushed as one record. The
// two callers below differ only in the kind and the slot, and the gather is the
// part that has to be right: executed is warp-uniform, so every lane of active
// runs the loop the same number of times and the shuffle is collective, as it
// must be. Two copies of that would be two chances to get it wrong.
//
// The packet is a byte array and the values are written into it with memcpy. A
// struct holding a SpoolRecord and a uint64_t array would put four bytes of
// padding between them, and a uint64_t* aimed twenty bytes into a byte array
// would be a misaligned store; the byte copy is neither.
//
// The whole record is one push. ChannelDev::push reserves a contiguous range
// per call with an atomic add, so two pushes from one warp are ordered but not
// adjacent: another warp's record can land between them. A header and its
// values pushed separately would therefore be separated in the spool.
//
// A ballot is thirty-two bits and is held unsigned, here and in every function
// below. The bit-clearing step is why: a warp whose lane 31 executes leaves
// remaining at 0x80000000, which as a signed int is INT_MIN, and the
// remaining - 1 that clears the low set bit is then signed overflow. Ordinary
// full-warp memory instructions reach it. __ffs takes an int and the cast at
// its call site is the only place a ballot is signed.
__device__ __forceinline__ void push_per_lane(std::uint8_t kind, std::uint16_t slot,
                                              std::uint32_t instruction_index,
                                              std::uint64_t value, int guard_pred,
                                              std::uint32_t launch_seq,
                                              std::uint64_t pchannel_dev) {
  const unsigned active = __ballot_sync(__activemask(), 1);
  const unsigned executed = __ballot_sync(active, guard_pred != 0);
  std::uint16_t recorded_slot = slot;
  if (kind == nvarchsim::tracer::kSpoolMemory) {
    if (executed == 0) {
      recorded_slot = 0;
    } else {
      const int first = __ffs(static_cast<int>(executed)) - 1;
      const unsigned first_slot =
          __shfl_sync(active, static_cast<unsigned>(slot), first);
      const unsigned differs =
          __ballot_sync(active, guard_pred != 0 && slot != first_slot);
      recorded_slot = differs == 0
                          ? static_cast<std::uint16_t>(first_slot)
                          : nvarchsim::tracer::kSpoolMixedMemorySpace;
    }
  }

  std::uint8_t packet[kMaxSpoolRecordBytes];
  unsigned count = 0;
  unsigned remaining = executed;
  while (remaining != 0u) {
    const int lane = __ffs(static_cast<int>(remaining)) - 1;
    remaining &= remaining - 1u;
    const std::uint64_t one = __shfl_sync(active, value, lane);
    __builtin_memcpy(packet + sizeof(SpoolRecord) + count * sizeof(one), &one, sizeof(one));
    ++count;
  }

  if (get_laneid() != __ffs(static_cast<int>(active)) - 1) {
    return;
  }
  SpoolRecord record = spool_head(kind, launch_seq, instruction_index,
                                  static_cast<std::uint32_t>(executed),
                                  static_cast<std::uint8_t>(count));
  record.reserved = recorded_slot;
  __builtin_memcpy(packet, &record, sizeof(record));
  reinterpret_cast<ChannelDev*>(pchannel_dev)
      ->push(packet,
             static_cast<std::uint32_t>(sizeof(record) + count * sizeof(std::uint64_t)));
}

}  // namespace

// Entry to a basic block. The mask is the warp's active mask, and spec-02
// section 5 makes it the mask of every instruction in the block: an instruction
// that changes the active mask transfers control and therefore ends a block, so
// one mask per block is not a compression of thirty-two masks but the whole of
// what there is to record.
//
// guard_pred is requested and never read. nvbit_add_call_arg_guard_pred_val is
// what makes the injected call unpredicated; without it the call inherits the
// predicate of the instruction it is attached to, and a block whose first
// instruction is predicated off for every lane would then report no entry at
// all while its instructions still executed.
extern "C" __device__ __noinline__ void nvtrc_block_entry(int guard_pred,
                                                          std::uint32_t block_index,
                                                          std::uint32_t launch_seq,
                                                          std::uint64_t pchannel_dev) {
  (void)guard_pred;

  const unsigned active = __ballot_sync(__activemask(), 1);
  if (get_laneid() != __ffs(static_cast<int>(active)) - 1) {
    return;
  }
  SpoolRecord record = spool_head(nvarchsim::tracer::kSpoolBlockEntry, launch_seq, block_index,
                                  static_cast<std::uint32_t>(active), 0);
  reinterpret_cast<ChannelDev*>(pchannel_dev)->push(&record, sizeof(record));
}

// A predicated instruction that touches no memory. What the container needs
// beyond the block's active mask is the subset of lanes the guard predicate
// admitted, and that subset is not a function of the module.
extern "C" __device__ __noinline__ void nvtrc_predicate(int guard_pred,
                                                        std::uint32_t instruction_index,
                                                        std::uint32_t launch_seq,
                                                        std::uint64_t pchannel_dev) {
  const unsigned active = __ballot_sync(__activemask(), 1);
  const unsigned executed = __ballot_sync(active, guard_pred != 0);
  if (get_laneid() != __ffs(static_cast<int>(active)) - 1) {
    return;
  }
  SpoolRecord record = spool_head(nvarchsim::tracer::kSpoolPredicate, launch_seq,
                                  instruction_index, static_cast<std::uint32_t>(executed), 0);
  reinterpret_cast<ChannelDev*>(pchannel_dev)->push(&record, sizeof(record));
}

// The verification mode of spec-02 section 5: the active mask at one
// instruction, with no reference to the block it is in.
//
// This is attached to every instruction of the function and to nothing else, so
// the mask it reports is an observation and not a restatement of the block
// entry it is compared against. The guard predicate is requested for the same
// reason as in nvtrc_block_entry, and read for none: the subject here is the
// active mask, which predication does not change.
extern "C" __device__ __noinline__ void nvtrc_active_mask(int guard_pred,
                                                          std::uint32_t instruction_index,
                                                          std::uint32_t launch_seq,
                                                          std::uint64_t pchannel_dev) {
  (void)guard_pred;

  const unsigned active = __ballot_sync(__activemask(), 1);
  if (get_laneid() != __ffs(static_cast<int>(active)) - 1) {
    return;
  }
  SpoolRecord record = spool_head(nvarchsim::tracer::kSpoolActiveMask, launch_seq,
                                  instruction_index, static_cast<std::uint32_t>(active), 0);
  reinterpret_cast<ChannelDev*>(pchannel_dev)->push(&record, sizeof(record));
}

// A memory instruction: the executing lanes and one address per executing lane,
// ascending by lane.
//
// One address per set bit rather than thirty-two, because spec-01 s.4.4 stores
// a lane address as a lane number and a pair, and a warp where four lanes are
// active would otherwise carry twenty-eight addresses nothing can attribute.
// The count is recoverable from the mask, which is what lets the encode stage
// check the two against each other instead of trusting either.
extern "C" __device__ __noinline__ void nvtrc_memory(int guard_pred,
                                                     std::uint32_t instruction_index,
                                                     std::uint64_t address,
                                                     std::uint32_t static_space,
                                                     std::uint32_t launch_seq,
                                                     std::uint64_t pchannel_dev) {
  std::uint16_t resolved_space = static_cast<std::uint16_t>(static_space);
  if (static_space == static_cast<std::uint32_t>(nvarchsim::trace::MemorySpace::Generic)) {
    const void* pointer = reinterpret_cast<const void*>(address);
    if (__isGlobal(pointer)) {
      resolved_space =
          static_cast<std::uint16_t>(nvarchsim::trace::MemorySpace::Global);
    } else if (__isShared(pointer)) {
      resolved_space =
          static_cast<std::uint16_t>(nvarchsim::trace::MemorySpace::Shared);
      address = static_cast<std::uint64_t>(__cvta_generic_to_shared(pointer));
    } else if (__isLocal(pointer)) {
      resolved_space =
          static_cast<std::uint16_t>(nvarchsim::trace::MemorySpace::Local);
      address = static_cast<std::uint64_t>(__cvta_generic_to_local(pointer));
    }
  }
  push_per_lane(nvarchsim::tracer::kSpoolMemory, resolved_space,
                instruction_index, address, guard_pred, launch_seq,
                pchannel_dev);
  static_assert(kLanesPerWarp == 32, "the ballot masks above are thirty-two lanes wide");
}

// One slot of one spinloop operand, spec-02 section 7: the exit comparison's
// register operands and the predicate its branch consumes, and at a release
// site the value written and the value an atomic returned.
//
// The value arrives as two 32-bit halves because that is what NVBit hands over:
// nvbit_add_call_arg_reg_val reads one register, and a 64-bit operand is a
// register pair. A slot whose operand is one register wide is called with a
// zero high half, so the record's width is the same for every slot and the
// encode stage does not have to know which was which -- spec-01 s.3.6 stores a
// LaneOperand value in sixty-four bits either way.
extern "C" __device__ __noinline__ void nvtrc_operand(int guard_pred,
                                                      std::uint32_t instruction_index,
                                                      std::uint32_t slot, std::uint32_t value_lo,
                                                      std::uint32_t value_hi,
                                                      std::uint32_t launch_seq,
                                                      std::uint64_t pchannel_dev) {
  const std::uint64_t value =
      static_cast<std::uint64_t>(value_lo) | (static_cast<std::uint64_t>(value_hi) << 32);
  push_per_lane(nvarchsim::tracer::kSpoolOperand, static_cast<std::uint16_t>(slot),
                instruction_index, value, guard_pred, launch_seq, pchannel_dev);
}
