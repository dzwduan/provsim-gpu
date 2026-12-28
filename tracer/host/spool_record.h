#ifndef NVARCHSIM_TRACER_SPOOL_RECORD_H
#define NVARCHSIM_TRACER_SPOOL_RECORD_H

#include <cstdint>

// The record the capture stage pushes and the encode stage reads, spec-02
// section 6.
//
// This header is included by device code as well as by the host, so it holds
// nothing but the layout: no std::string, no Status, no allocation. The device
// fills a SpoolRecord in registers and pushes it through NVBit's channel; the
// receiver thread writes the bytes it drains straight to the spool file without
// looking at them.
//
// The sizes differ from the table in spec-02 section 6 and the difference is
// identity. That table gives eight bytes for a block entry -- bb_id and active
// mask -- and no field naming the warp the entry belongs to. One channel
// carries every warp of every CTA, and the receiver sees a byte stream in
// arrival order, so a record that does not say whose it is cannot be attributed
// to a warp by anything downstream of it. The alternative, a per-warp channel,
// is not available: NVBit's channel is per context.
//
// So every record carries eight bytes of identity, and the identity is
// compressed rather than carried in full. A WarpKey is a launch sequence, three
// CTA coordinates and a warp index, which is eighteen bytes; what the device
// pushes is the launch sequence and the warp's linear index within the launch,
// which is eight, and the encode stage inverts the linearisation using the grid
// and block dimensions it recorded at that launch. The inversion is exact, so
// nothing is lost.
//
//   record        bytes  spec-02 s.6  contents
//   -----------   -----  -----------  --------------------------------------
//   block entry      20            8  identity, block handle, active mask
//   predicate        20            8  identity, instruction handle, mask
//   memory        20+8n         12/n  identity, instruction handle, the mask
//                                     of lanes that executed, and one 64-bit
//                                     virtual address per set lane
//   operand       20+8n            -  identity, instruction handle, the mask
//                                     of lanes that executed, the slot, and
//                                     one 64-bit value per set lane
//
// The memory record's addresses are raw virtual addresses and not the
// allocation-slot-and-offset pairs of section 6's table. That is DR-0011's
// consequence rather than a choice: allocation identifiers are assigned by
// canonical order over the whole allocation set, and the set is not complete
// until the traced process is, so no identifier a capture-time record could
// carry would be the one the container ends up using. The mapping from address
// to allocation runs in the encode stage, where the table exists.

namespace nvarchsim {
namespace tracer {

// Record kinds. Plain constants rather than an enumeration because device code
// stores this field from a value the host passed in as a call argument.
inline constexpr std::uint8_t kSpoolBlockEntry = 1;
inline constexpr std::uint8_t kSpoolPredicate = 2;
inline constexpr std::uint8_t kSpoolMemory = 3;
inline constexpr std::uint16_t kSpoolMixedMemorySpace = 0xFFFFu;

// One slot of one spinloop operand, spec-02 section 7. A slot rather than every
// slot of the instruction, because a record carries at most one value per lane
// and thirty-two lanes already fill it: an exit comparison reading two
// registers on a full warp is sixty-four values, which is two records.
//
// The slot number travels in the reserved field. It is redundant -- the encode
// stage knows how many slots the instruction captures and reads them in the
// order they were inserted -- and it is what makes a desynchronised spool fail
// at the record that is out of place rather than at the value that is wrong.
inline constexpr std::uint8_t kSpoolOperand = 5;

// Pushed only by the verification mode of spec-02 section 5, which instruments
// every instruction rather than every block entry and every predicated or
// memory instruction. It carries the active mask observed at that one
// instruction, and block_check.h compares it against the mask of the block the
// instruction belongs to. No container is written in that mode, so the encode
// stage never sees this kind and rejects it if it does.
inline constexpr std::uint8_t kSpoolActiveMask = 4;

// Pushed by the flush kernel at context teardown so the receiver knows the
// channel is drained. It carries no identity and never reaches the encoder.
inline constexpr std::uint8_t kSpoolFlush = 0xFF;

inline constexpr int kLanesPerWarp = 32;

struct SpoolRecord {
  std::uint8_t kind;
  std::uint8_t addr_count;      // kSpoolMemory and kSpoolOperand: 64-bit words following
  std::uint16_t reserved;       // memory: resolved MemorySpace; operand: slot
  std::uint32_t launch_seq;     // identity, half one
  std::uint32_t warp_slot;      // identity, half two: linear warp index in the launch
  std::uint32_t subject;        // block handle, or instruction handle
  std::uint32_t mask;           // active mask for a block entry, else the executing lanes
};

// Four-byte members at four-byte offsets, so there is no padding and the
// twenty bytes on the wire are the twenty bytes in the struct. The device
// pushes sizeof(SpoolRecord) plus eight per address and the host advances by
// the same arithmetic, so a mismatch here would desynchronise the spool
// silently rather than fail.
static_assert(sizeof(SpoolRecord) == 20, "the spool record is twenty bytes with no padding");

inline constexpr unsigned kMaxSpoolRecordBytes =
    sizeof(SpoolRecord) + static_cast<unsigned>(kLanesPerWarp) * sizeof(std::uint64_t);

}  // namespace tracer
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACER_SPOOL_RECORD_H
