#ifndef NVARCHSIM_TRACE_V1_LAYOUT_H
#define NVARCHSIM_TRACE_V1_LAYOUT_H

#include <cstddef>
#include <cstdint>

#include "trace/target.h"

// The v1 byte geometry of spec-01 section 4, stated once and read by the writer,
// the reader and the inspector. Every offset and size below is the spec's; this
// header adds no field and reorders nothing.
//
// Integers are little-endian and are loaded and stored byte by byte through the
// four functions at the end. No field is read by casting a pointer into the
// buffer, so no field carries an alignment requirement and the layouts are free
// to pack -- which is what lets a 12-byte operand slot hold a 64-bit value at
// offset 4 and a record payload start at any file position.

namespace nvarchsim {
namespace trace {
namespace v1 {

inline constexpr char kMagic[8] = {'N', 'V', 'T', 'R', 'C', '\0', '\0', '\0'};
inline constexpr char kFooterMagic[8] = {'N', 'V', 'T', 'R', 'C', 'E', 'N', 'D'};

inline constexpr std::uint32_t kSchemaVersion = 1;
inline constexpr std::uint32_t kTargetSm89 = trace::kTargetSm89;
inline constexpr std::uint32_t kTargetSm120 = trace::kTargetSm120;
inline constexpr std::uint32_t kCompletionComplete = 1;

inline bool supported_target_id(std::uint32_t target_id) {
  return trace::has_control_decoder(target_id);
}

inline constexpr std::size_t kHeaderSize = 128;
inline constexpr std::size_t kFooterSize = 128;
inline constexpr std::size_t kFunctionRowSize = 32;
inline constexpr std::size_t kAllocationRowSize = 32;
inline constexpr std::size_t kInstructionRowSize = 152;
inline constexpr std::size_t kOperandSlotSize = 12;
inline constexpr std::size_t kOperandSlotCount = 8;  // dst[0], dst[1], src[0..5]
inline constexpr std::size_t kSpinloopRegionRowSize = 20;

// Header, spec-01 s.4.2.
inline constexpr std::size_t kHeaderMagic = 0;
inline constexpr std::size_t kHeaderSchemaVersion = 8;
inline constexpr std::size_t kHeaderTargetId = 12;
inline constexpr std::size_t kHeaderProducerId = 16;
inline constexpr std::size_t kHeaderProducerVersion = 24;
inline constexpr std::size_t kHeaderStaticOffset = 32;
inline constexpr std::size_t kHeaderStaticLength = 40;
inline constexpr std::size_t kHeaderDynamicOffset = 48;
inline constexpr std::size_t kHeaderDynamicLength = 56;
inline constexpr std::size_t kHeaderFunctionCount = 64;
inline constexpr std::size_t kHeaderAllocationCount = 68;
inline constexpr std::size_t kHeaderInstructionCount = 72;
inline constexpr std::size_t kHeaderSpinloopRegionCount = 76;
inline constexpr std::size_t kHeaderNameBlobLength = 80;
inline constexpr std::size_t kHeaderReserved = 84;
inline constexpr std::size_t kHeaderReservedBytes = 44;

// Function table row, spec-01 s.4.3.
inline constexpr std::size_t kFunctionId = 0;
inline constexpr std::size_t kFunctionNameOffset = 4;
inline constexpr std::size_t kFunctionNameLength = 8;
inline constexpr std::size_t kFunctionInstructionFirst = 12;
inline constexpr std::size_t kFunctionInstructionCount = 16;
inline constexpr std::size_t kFunctionRegisterCount = 20;
inline constexpr std::size_t kFunctionSharedBytes = 24;
inline constexpr std::size_t kFunctionReserved = 28;

// Allocation table row.
inline constexpr std::size_t kAllocationId = 0;
inline constexpr std::size_t kAllocationSpace = 4;
inline constexpr std::size_t kAllocationLogicalBase = 8;
inline constexpr std::size_t kAllocationLength = 16;
inline constexpr std::size_t kAllocationReserved = 24;

// Static instruction row. Offset 45 is fixed externally by DR-0013.
inline constexpr std::size_t kInstructionFunctionId = 0;
inline constexpr std::size_t kInstructionPcOffset = 4;
inline constexpr std::size_t kInstructionRawWord = 8;
inline constexpr std::size_t kInstructionRawWordBytes = 16;
inline constexpr std::size_t kInstructionBaseOpcode = 24;
inline constexpr std::size_t kInstructionClass = 28;
inline constexpr std::size_t kInstructionMemorySpace = 29;
inline constexpr std::size_t kInstructionAccessKind = 30;
inline constexpr std::size_t kInstructionAccessWidthLog2 = 31;
inline constexpr std::size_t kInstructionPredicateRegister = 32;
inline constexpr std::size_t kInstructionPredicateFlags = 33;
inline constexpr std::size_t kInstructionDstCount = 34;
inline constexpr std::size_t kInstructionSrcCount = 35;
inline constexpr std::size_t kInstructionAsyncGroupOp = 36;
inline constexpr std::size_t kInstructionDepbarBarrier = 37;
inline constexpr std::size_t kInstructionDepbarThreshold = 38;
inline constexpr std::size_t kInstructionSubcoreRule = 39;
inline constexpr std::size_t kInstructionReuseMask = 40;
inline constexpr std::size_t kInstructionWaitMask = 41;
inline constexpr std::size_t kInstructionStallCount = 42;
inline constexpr std::size_t kInstructionWriteBarrier = 43;
inline constexpr std::size_t kInstructionReadBarrier = 44;
inline constexpr std::size_t kInstructionYieldEncoded = 45;
inline constexpr std::size_t kInstructionSpinloopRegion = 46;
inline constexpr std::size_t kInstructionSpinloopRole = 48;
inline constexpr std::size_t kInstructionReserved = 49;
inline constexpr std::size_t kInstructionReservedBytes = 3;
inline constexpr std::size_t kInstructionBranchTargetPc = 52;
inline constexpr std::size_t kInstructionOperands = 56;

// Predicate flag bits at offset 33; every other bit must be zero.
inline constexpr std::uint8_t kPredicateNegateBit = 0x01;
inline constexpr std::uint8_t kPredicateUniformBit = 0x02;

// Operand slot.
inline constexpr std::size_t kOperandKind = 0;
inline constexpr std::size_t kOperandIndex = 1;
inline constexpr std::size_t kOperandWidthRegs = 2;
inline constexpr std::size_t kOperandReserved = 3;
inline constexpr std::size_t kOperandValue = 4;

// Spinloop region row.
inline constexpr std::size_t kRegionFunctionId = 0;
inline constexpr std::size_t kRegionEntryPc = 4;
inline constexpr std::size_t kRegionExitTestPc = 8;
inline constexpr std::size_t kRegionBackEdgePc = 12;
inline constexpr std::size_t kRegionOperandCount = 16;
inline constexpr std::size_t kRegionReserved = 17;
inline constexpr std::size_t kRegionReservedBytes = 3;

// Footer, spec-01 s.4.5.
inline constexpr std::size_t kFooterMagicOffset = 0;
inline constexpr std::size_t kFooterCompletionState = 8;
inline constexpr std::size_t kFooterReserved = 12;
inline constexpr std::size_t kFooterRecordCount = 16;
inline constexpr std::size_t kFooterInstructionRecordCount = 24;
// Unused by the current format. Readers deliberately ignore this tail because
// schema-version-1 and -2 containers produced before digest removal used the
// same bytes. Writers leave it zero.
inline constexpr std::size_t kFooterUnused = 32;
inline constexpr std::size_t kFooterUnusedBytes = 96;

// Dynamic records, spec-01 s.4.4. Every record is a one-byte type, a one-byte
// length class, and a payload whose length the class alone decides.
inline constexpr std::size_t kRecordHeaderSize = 2;
inline constexpr std::size_t kRecordType = 0;
inline constexpr std::size_t kRecordLengthClass = 1;
inline constexpr std::size_t kRecordPayload = 2;

inline constexpr std::uint8_t kTypeLaunchBegin = 0x01;
inline constexpr std::uint8_t kTypeLaunchEnd = 0x02;
inline constexpr std::uint8_t kTypeContextSelect = 0x03;
inline constexpr std::uint8_t kTypeInstruction = 0x04;
inline constexpr std::uint8_t kTypeMemcpyHtoD = 0x05;
inline constexpr std::uint8_t kTypeMemcpyDtoH = 0x06;
inline constexpr std::uint8_t kTypeSpinloopOperand = 0x07;

inline constexpr std::uint8_t kClassEmpty = 0;
inline constexpr std::uint8_t kClassFour = 1;
inline constexpr std::uint8_t kClassEight = 2;
inline constexpr std::uint8_t kClassSixteen = 3;
inline constexpr std::uint8_t kClassTwentyEight = 4;
inline constexpr std::uint8_t kClassFortyEight = 5;
inline constexpr std::uint8_t kClassVariable = 6;
inline constexpr std::uint8_t kFirstReservedClass = 7;

// LaunchBegin, class 5. The six fields sum to 44 and the class is 48, so the
// last four payload bytes are reserved and must be zero. spec-01 s.4.4 names
// this and ContextSelect as the two records that do not fill their class and
// pad with trailing reserved bytes.
inline constexpr std::size_t kLaunchBeginFunctionId = 0;
inline constexpr std::size_t kLaunchBeginLaunchSeq = 4;
inline constexpr std::size_t kLaunchBeginGrid = 8;
inline constexpr std::size_t kLaunchBeginBlock = 20;
inline constexpr std::size_t kLaunchBeginSharedBytes = 32;
inline constexpr std::size_t kLaunchBeginStream = 36;
inline constexpr std::size_t kLaunchBeginReserved = 44;
inline constexpr std::size_t kLaunchBeginReservedBytes = 4;

inline constexpr std::size_t kLaunchEndLaunchSeq = 0;

// ContextSelect, class 4. Its four fields sum to 20 bytes -- launch_seq u32,
// cta u32[3], warp_in_cta u16, reserved u16 -- and the class payload is 28, so
// the trailing 8 bytes are reserved and must be zero. spec-01 s.4.4 states the
// class, the fields and the trailing bytes together.
//
// It cannot be narrowed to class 3, which holds 16. The four fields are exactly
// WarpKey of s.3.7, so none can be dropped, and a CTA coordinate is u32 because
// a grid dimension exceeds what u16 holds. The other alternative, a 20-byte
// class, is what s.4.4 rejects to keep the enumeration closed: a reader
// computes a record's length from its class before it reads a payload byte, so
// every class added is a length every other v1 reader must already know.
inline constexpr std::size_t kContextSelectLaunchSeq = 0;
inline constexpr std::size_t kContextSelectCta = 4;
inline constexpr std::size_t kContextSelectWarpInCta = 16;
inline constexpr std::size_t kContextSelectReserved16 = 18;
inline constexpr std::size_t kContextSelectReserved = 20;
inline constexpr std::size_t kContextSelectReservedBytes = 8;

// Instruction, class 6: a 28-byte fixed part and addr_count elements of 12.
inline constexpr std::size_t kInstructionRecordFixed = 28;
inline constexpr std::size_t kInstructionRecordStaticId = 0;
inline constexpr std::size_t kInstructionRecordWarpOrdinal = 4;
inline constexpr std::size_t kInstructionRecordActiveMask = 8;
inline constexpr std::size_t kInstructionRecordPredicateMask = 16;
inline constexpr std::size_t kInstructionRecordAddrCount = 24;
inline constexpr std::size_t kInstructionRecordReserved = 26;
inline constexpr std::size_t kAddressElementSize = 12;
inline constexpr std::size_t kAddressLane = 0;
inline constexpr std::size_t kAddressReserved = 1;
inline constexpr std::size_t kAddressAllocationId = 2;
inline constexpr std::size_t kAddressOffset = 4;

// Memcpy in either direction, class 3.
inline constexpr std::size_t kMemcpyAllocationId = 0;
inline constexpr std::size_t kMemcpyReserved = 4;
inline constexpr std::size_t kMemcpyLength = 8;

// SpinloopOperand, class 6: an 8-byte fixed part and operand_count elements of
// 10. Legal framing in v1 and rejected by v1's validation rules, per DR-0016.
inline constexpr std::size_t kSpinloopRecordFixed = 8;
inline constexpr std::size_t kSpinloopRecordStaticId = 0;
inline constexpr std::size_t kSpinloopRecordOperandCount = 4;
inline constexpr std::size_t kSpinloopRecordReserved = 6;
inline constexpr std::size_t kOperandElementSize = 10;
inline constexpr std::size_t kOperandElementLane = 0;
inline constexpr std::size_t kOperandElementSlot = 1;
inline constexpr std::size_t kOperandElementValue = 2;

// The payload length a class names, for the five fixed classes. Returns false
// for class 6, whose length depends on an element count, and for 7 and above,
// which are reserved.
bool fixed_payload_length(std::uint8_t length_class, std::size_t* length_out);

// The class a type must carry. A pair not in the s.4.4 table is a rejection,
// which is why this is a lookup and not a range test.
bool class_of_type(std::uint8_t type, std::uint8_t* class_out);

// For the two variable-length types: the fixed part and the element size.
bool variable_shape_of_type(std::uint8_t type, std::size_t* fixed_out, std::size_t* element_out);

inline void store_u16(std::uint8_t* at, std::uint16_t value) {
  at[0] = static_cast<std::uint8_t>(value & 0xFFu);
  at[1] = static_cast<std::uint8_t>((value >> 8) & 0xFFu);
}

inline void store_u32(std::uint8_t* at, std::uint32_t value) {
  for (unsigned i = 0; i < 4; ++i) {
    at[i] = static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFu);
  }
}

inline void store_u64(std::uint8_t* at, std::uint64_t value) {
  for (unsigned i = 0; i < 8; ++i) {
    at[i] = static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFu);
  }
}

inline std::uint16_t load_u16(const std::uint8_t* at) {
  return static_cast<std::uint16_t>(static_cast<std::uint16_t>(at[0]) |
                                    static_cast<std::uint16_t>(at[1] << 8));
}

inline std::uint32_t load_u32(const std::uint8_t* at) {
  std::uint32_t value = 0;
  for (unsigned i = 0; i < 4; ++i) {
    value |= static_cast<std::uint32_t>(at[i]) << (8 * i);
  }
  return value;
}

inline std::uint64_t load_u64(const std::uint8_t* at) {
  std::uint64_t value = 0;
  for (unsigned i = 0; i < 8; ++i) {
    value |= static_cast<std::uint64_t>(at[i]) << (8 * i);
  }
  return value;
}

}  // namespace v1
}  // namespace trace
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACE_V1_LAYOUT_H
