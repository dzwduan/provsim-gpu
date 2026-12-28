#ifndef NVARCHSIM_TRACE_V2_LAYOUT_H
#define NVARCHSIM_TRACE_V2_LAYOUT_H

#include <cstddef>
#include <cstdint>
#include <string>

#include "trace/static_tables.h"
#include "trace/v1_layout.h"

// The v2 byte geometry of spec-01 section 7, stated once and read by the v2
// writer and the v2 reader.
//
// Schema 2 provides four selectable encoding stages and assigns two bytes in
// an allocation row's v1-reserved tail to mapping/page metadata. Schema 3
// retains that complete layout and adds only the extended memcpy record below.
// Schema 4 assigns the function row's final four bytes to its SASS target and
// includes schema 3's extended memcpy record. The V2Reader reads all three
// because their index and stage machinery are
// identical; the schema number still changes so an older reader rejects the
// extension at the header rather than halfway through the stream.
//
// What v2 adds, and where:
//
//   header offsets 84..119   the four stage selections and the block index's
//                            geometry, inside the 44 reserved bytes v1 fixes at
//                            offset 84. A v1 reader never reaches them: it
//                            rejects the file at schema_version, which spec-01
//                            s.7.5 requires it to do
//   allocation bytes 24..25 mapping kind and explicitly sourced page class
//   block header, 32 bytes   one per block, when the index stage is selected
//   index entry, 40 bytes    one per warp, when the index stage is selected

namespace nvarchsim {
namespace trace {
namespace v2 {

inline constexpr std::uint32_t kSchemaVersion = 2;
inline constexpr std::uint32_t kMemcpyOffsetSchemaVersion = 3;
inline constexpr std::uint32_t kFunctionTargetSchemaVersion = 4;

inline bool supported_schema_version(std::uint32_t version) {
  return version == kSchemaVersion || version == kMemcpyOffsetSchemaVersion ||
         version == kFunctionTargetSchemaVersion;
}

inline bool schema_supports_memcpy_offset(std::uint32_t version) {
  return version == kMemcpyOffsetSchemaVersion ||
         version == kFunctionTargetSchemaVersion;
}

inline bool schema_has_function_targets(std::uint32_t version) {
  return version == kFunctionTargetSchemaVersion;
}

inline constexpr std::size_t kFunctionTargetId = v1::kFunctionReserved;

// v1 and schema 2 state only an allocation and a length. Schema 3 adds two
// self-framed types for copies into an allocation subrange.
inline constexpr std::uint8_t kTypeMemcpyHtoDWithOffset = 0x08;
inline constexpr std::uint8_t kTypeMemcpyDtoHWithOffset = 0x09;

// Extended memcpy, class 4 (28 bytes): allocation u32, reserved u32, offset
// u64, length u64, and four trailing reserved bytes.
inline constexpr std::size_t kMemcpyWithOffsetAllocationId = 0;
inline constexpr std::size_t kMemcpyWithOffsetReserved32 = 4;
inline constexpr std::size_t kMemcpyWithOffsetOffset = 8;
inline constexpr std::size_t kMemcpyWithOffsetLength = 16;
inline constexpr std::size_t kMemcpyWithOffsetReserved = 24;
inline constexpr std::size_t kMemcpyWithOffsetReservedBytes = 4;

inline bool class_of_type(std::uint8_t type, std::uint8_t* class_out) {
  if (type == kTypeMemcpyHtoDWithOffset || type == kTypeMemcpyDtoHWithOffset) {
    *class_out = v1::kClassTwentyEight;
    return true;
  }
  return v1::class_of_type(type, class_out);
}

// The four stages of spec-01 s.7.2, in the order that section lists them. Each
// is an independent selection and each has a null selection, which is what lets
// Stage 5 register a stage rather than revise a format.
//
// Selection 0 is null in every one of the four. At Stage 4 the three
// byte-changing stages admit nothing else -- a container naming a stage this
// build does not implement is NVTRC-E-RESERVED-VALUE, because the selection is
// an enumeration and the value is outside its stated set -- and the block index
// admits null and the flat sorted array below.
enum class Stage : std::uint8_t {
  kSubstreamDecomposition = 0,
  kSubstreamTransformation = 1,
  kGenericCompressor = 2,
  kBlockIndex = 3,
};
inline constexpr std::size_t kStageCount = 4;

inline constexpr std::uint8_t kStageNull = 0;

// The one non-null selection this build implements: a flat array of index
// entries sorted by warp key, built by the writer. plan-l1-container's Lower
// Bound permits a sorted array rather than a hash and permits the writer to
// build it, and a sorted array is what makes the entry order and the warp
// handle order the same thing.
inline constexpr std::uint8_t kBlockIndexSorted = 1;

// Header, spec-01 s.4.2 through offset 83 and this section beyond it.
inline constexpr std::size_t kHeaderStageFirst = 84;  // four bytes, one per Stage
inline constexpr std::size_t kHeaderPrologueLength = 88;
inline constexpr std::size_t kHeaderBlockCount = 96;
inline constexpr std::size_t kHeaderIndexEntryCount = 100;
inline constexpr std::size_t kHeaderIndexOffset = 104;
inline constexpr std::size_t kHeaderIndexLength = 112;
inline constexpr std::size_t kHeaderReserved = 120;
inline constexpr std::size_t kHeaderReservedBytes = 8;

// v2 allocation metadata occupies the eight bytes v1 reserves at the end of
// each 32-byte allocation row. Existing v2 containers contain zero there and
// therefore decode unambiguously as unknown/unknown. A v1 reader still rejects
// every non-zero byte in this region.
inline constexpr std::size_t kAllocationMappingKind = v1::kAllocationReserved;  // u8
inline constexpr std::size_t kAllocationPageClass = v1::kAllocationReserved + 1;  // u8
inline constexpr std::size_t kAllocationReserved = v1::kAllocationReserved + 2;
inline constexpr std::size_t kAllocationReservedBytes = 6;

// Block header. substream_length is four counts and not one because Stage 5's
// decomposition writes four substreams into a block that Stage 4 writes one
// into; a block header that carried a single length would have to change shape
// when the decomposition arrives, which is the format revision this staging
// exists to avoid. At Stage 4 substream_count is 1, substream_length[0] is the
// block's payload byte count and the other three are zero.
inline constexpr std::size_t kBlockHeaderSize = 32;
inline constexpr std::size_t kBlockBytes = 0;         // u32, header included
inline constexpr std::size_t kBlockWarpCount = 4;     // u32
inline constexpr std::size_t kBlockRecordCount = 8;   // u32, ContextSelect included
inline constexpr std::size_t kBlockSubstreamCount = 12;  // u16
inline constexpr std::size_t kBlockReserved = 14;        // u16, must be zero
inline constexpr std::size_t kBlockSubstreamLength = 16;  // u32[4]
inline constexpr std::size_t kBlockSubstreamSlots = 4;

// Index entry. The key is spec-01 s.3.6's WarpKey, so an entry is a warp key and
// where that warp's records are. Entries ascend by key and a handle is an entry
// index, which is what makes seek_warp a subscript rather than a search.
inline constexpr std::size_t kIndexEntrySize = 40;
inline constexpr std::size_t kIndexLaunchSeq = 0;    // u32
inline constexpr std::size_t kIndexCta = 4;          // u32[3]
inline constexpr std::size_t kIndexWarpInCta = 16;   // u16
inline constexpr std::size_t kIndexReserved = 18;    // u16, must be zero
inline constexpr std::size_t kIndexStreamBytes = 20;  // u32
inline constexpr std::size_t kIndexBlockOffset = 24;  // u64, file offset
inline constexpr std::size_t kIndexStreamOffset = 32;  // u64, file offset

// The file, when the index stage is selected:
//
//   0            128                              dynamic_offset
//   | header 128 | static section, v1's layout   |
//                                                 prologue: LaunchBegin,
//                                                 LaunchEnd and the two Memcpy
//                                                 records, in stream order
//                                                | block 0 | block 1 | ... |
//   index_offset                                  footer_offset
//   | index_entry_count entries of 40 bytes      | footer 128 |
//
// and when it is null, the dynamic section is the prologue followed by each
// warp's run with no block headers, index_offset and index_length are zero, and
// the dynamic section ends where the footer begins, exactly as in v1.
//
// A block is a bounded number of warp runs. A warp run is a ContextSelect
// record carrying the warp's key followed by that warp's Instruction and
// SpinloopOperand records in their own order. Identity therefore still lives in
// ContextSelect, as spec-01 s.4.4 states it does, and a warp run is
// self-describing when read from its first byte -- which is what lets a cursor
// hold a file offset and nothing the reader has to have seen first.

// The lanes a warp has. A SpinloopOperand element names one with a u8 and the
// record's elements ascend by (lane, slot), so this is also how many times one
// slot may appear in one record.
inline constexpr std::uint64_t kOperandLanes = 32;

// The slot bound spec-01 s.4.4 puts on a SpinloopOperand record: the region's
// declared operand_count at spinloop_role 2, one value for a store and two for
// an atomic at role 5, and no record at all at any other role. Returns false and
// fills why_not when the row may carry no operand record.
//
// It bounds the slot index and not the element count. A record's elements are
// (lane, slot, value) triples over the lanes that executed the instruction, so
// an exit test reading two registers on a full warp carries 64 elements and two
// slots; s.4.4's sentence "its operand_count is bounded by the role" is about
// how many values one lane may contribute, since the role says nothing about
// how many lanes were active. operand_record_bound below is the element count
// that follows from it.
//
// It is stated here and not in either implementation because the v2 writer and
// the v2 reader must decide it identically. Two copies that drifted would let
// the writer emit a container its own reader rejects, and the v1 encoding
// carries no such record, so there is no third caller to widen this for.
inline bool operand_bound_of_row(const StaticTables& tables, const StaticInstruction& row,
                                 std::uint64_t* bound, std::string* why_not) {
  if (row.spinloop_role == 2) {
    if (row.spinloop_region == kNoSpinloopRegion ||
        row.spinloop_region >= tables.spinloop_region_count) {
      // validate_static_tables admits a role-2 row that names no region: it
      // requires every region's exit_test_pc to name a role-2 row, not the
      // converse. Such a row has no declared operand count, so a record naming
      // it has no bound to be checked against and is refused rather than
      // accepted unchecked.
      *why_not = "is at spinloop_role 2 and names no spinloop region, so the record has no "
                 "declared operand bound";
      return false;
    }
    *bound = tables.spinloop_regions[row.spinloop_region].operand_count;
    return true;
  }
  if (row.spinloop_role == 5) {
    if (row.access == AccessKind::Store) {
      *bound = 1;  // the value the store wrote
      return true;
    }
    if (row.access == AccessKind::Atomic) {
      *bound = 2;  // the value written, and the value returned
      return true;
    }
    *why_not = "is at spinloop_role 5 and is neither a store nor an atomic, so a captured value "
               "would have no completion cycle to attach it to";
    return false;
  }
  *why_not = "has spinloop_role " + std::to_string(row.spinloop_role) +
             ", and DR-0016 permits an operand record only at role 2 or role 5";
  return false;
}

// The largest element count a record whose row admits slot_bound slots may
// carry: every slot on every lane. A record above it is malformed whatever its
// elements say, and the per-element slot check below is what decides the rest.
inline std::uint64_t operand_record_bound(std::uint64_t slot_bound) {
  return slot_bound * kOperandLanes;
}

}  // namespace v2
}  // namespace trace
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACE_V2_LAYOUT_H
