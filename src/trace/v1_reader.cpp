#include "trace/v1_reader.h"

#include "trace/v2_layout.h"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <utility>

#include "support/diagnostic.h"
#include "trace/semantic_validation.h"
#include "trace/v1_layout.h"

namespace nvarchsim {
namespace trace {

namespace {

namespace ids = support::diagnostic_id;

support::Status integrity(const std::string& detail) {
  return support::Status::error(ids::kIntegrity, detail);
}

support::Status reserved(const std::string& detail) {
  return support::Status::error(ids::kReservedValue, detail);
}

support::Status exceeded(const std::string& what, std::uint64_t value, std::uint64_t bound) {
  return support::Status::error(ids::kLimitExceeded, what + " is " + std::to_string(value) +
                                                         ", the configured bound is " +
                                                         std::to_string(bound));
}

bool all_zero(const std::uint8_t* at, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) {
    if (at[i] != 0) {
      return false;
    }
  }
  return true;
}

bool warp_key_less(const WarpKey& a, const WarpKey& b) {
  if (a.launch_seq != b.launch_seq) {
    return a.launch_seq < b.launch_seq;
  }
  for (std::size_t i = 0; i < 3; ++i) {
    if (a.cta[i] != b.cta[i]) {
      return a.cta[i] < b.cta[i];
    }
  }
  return a.warp_in_cta < b.warp_in_cta;
}

bool warp_key_same(const WarpKey& a, const WarpKey& b) {
  return a.launch_seq == b.launch_seq && a.cta[0] == b.cta[0] && a.cta[1] == b.cta[1] &&
         a.cta[2] == b.cta[2] && a.warp_in_cta == b.warp_in_cta;
}

WarpKey read_warp_key(const std::uint8_t* payload) {
  WarpKey key;
  key.launch_seq = v1::load_u32(payload + v1::kContextSelectLaunchSeq);
  for (std::size_t i = 0; i < 3; ++i) {
    key.cta[i] = v1::load_u32(payload + v1::kContextSelectCta + 4 * i);
  }
  key.warp_in_cta = v1::load_u16(payload + v1::kContextSelectWarpInCta);
  return key;
}

std::string record_reference(std::size_t at) { return "the record at file offset " +
                                                      std::to_string(at); }

}  // namespace

support::Status load_v1_reader_limits(const support::ConfigTree& config, V1ReaderLimits* out) {
  struct Binding {
    const char* key;
    std::uint64_t* field;
  };
  std::uint64_t target = 0;
  const Binding bindings[] = {
      {"trace.reader.max_function_count", &out->max_function_count},
      {"trace.reader.max_allocation_count", &out->max_allocation_count},
      {"trace.reader.max_instruction_rows", &out->max_instruction_rows},
      {"trace.reader.max_record_length", &out->max_record_length},
      {"trace.reader.max_addresses_per_record", &out->max_addresses_per_record},
      {"trace.reader.max_total_records", &out->max_total_records},
      {"trace.reader.accepted_target_id", &target},
  };
  for (std::size_t i = 0; i < sizeof(bindings) / sizeof(bindings[0]); ++i) {
    const support::Status status = config.get_u64(bindings[i].key, bindings[i].field);
    if (!status.is_ok()) {
      return status;
    }
  }
  if (target > 0xFFFFFFFFull) {
    return support::Status::error(ids::kConfigTypeMismatch,
                                  "trace.reader.accepted_target_id does not fit in the 32-bit "
                                  "target_id field of spec-01 s.4.2");
  }
  out->accepted_target_id = static_cast<std::uint32_t>(target);
  return support::Status::ok();
}

V1Reader::V1Reader(const support::ConfigTree& config)
    : limits_(),
      limits_status_(load_v1_reader_limits(config, &limits_)),
      status_(support::Status::ok()),
      origin_(),
      bytes_(),
      facts_(),
      storage_(),
      warp_keys_(),
      sorted_handles_(),
      position_(0),
      context_warp_(0) {
  // A configuration that does not state every bound is not a reader that reads
  // with defaults; it is a reader that cannot say what it would accept. The
  // failure is held until open(), because a constructor cannot return one and
  // this project has no exceptions.
  if (!limits_status_.is_ok()) {
    status_ = limits_status_;
  }
}

support::Status V1Reader::open(const std::string& path) {
  std::ifstream file(path.c_str(), std::ios::binary);
  if (!file) {
    status_ = support::Status::error(ids::kFileUnreadable, "cannot open " + path + " for reading");
    return status_;
  }
  const std::string content((std::istreambuf_iterator<char>(file)),
                            std::istreambuf_iterator<char>());
  std::vector<std::uint8_t> bytes(content.size());
  for (std::size_t i = 0; i < content.size(); ++i) {
    bytes[i] = static_cast<std::uint8_t>(content[i]);
  }
  return open_bytes(bytes, path);
}

support::Status V1Reader::open_bytes(std::vector<std::uint8_t> bytes, const std::string& origin) {
  if (!limits_status_.is_ok()) {
    status_ = limits_status_;
    return status_;
  }
  bytes_ = std::move(bytes);
  origin_ = origin;
  facts_ = V1ContainerFacts();
  warp_keys_.clear();
  sorted_handles_.clear();
  context_warp_ = 0;

  status_ = read_header();
  if (!status_.is_ok()) {
    return status_;
  }
  status_ = read_static_section();
  if (!status_.is_ok()) {
    return status_;
  }
  facts_.reached = V1OpenStage::kStatics;
  status_ = scan_dynamic_section();
  if (!status_.is_ok()) {
    return status_;
  }
  facts_.reached = V1OpenStage::kDynamic;
  position_ = static_cast<std::size_t>(facts_.dynamic_offset);
  context_warp_ = 0;
  return status_;
}

support::Status V1Reader::read_header() {
  const std::size_t size = bytes_.size();
  if (size < v1::kHeaderSize + v1::kFooterSize) {
    return integrity("the file is " + std::to_string(size) +
                     " bytes, shorter than a 128-byte header and a 128-byte footer");
  }
  const std::uint8_t* base = bytes_.data();
  facts_.file_bytes = size;

  for (std::size_t i = 0; i < sizeof(v1::kMagic); ++i) {
    if (base[v1::kHeaderMagic + i] == static_cast<std::uint8_t>(v1::kMagic[i])) {
      continue;
    }
    // spec-01 section 5 names this case for identifier 1: an uncompressed
    // accel-sim trace is the file most likely to be handed to this reader by
    // mistake, and saying so is more use than reporting an unknown format.
    const char* accel = "-kernel name = ";
    const std::size_t accel_length = 15;
    bool looks_like_accel_sim = size >= accel_length;
    for (std::size_t c = 0; looks_like_accel_sim && c < accel_length; ++c) {
      looks_like_accel_sim = base[c] == static_cast<std::uint8_t>(accel[c]);
    }
    if (looks_like_accel_sim) {
      return support::Status::error(ids::kBadMagic,
                                    origin_ + " begins \"-kernel name = \" and is an uncompressed "
                                              "accel-sim trace, not an NVTRC container");
    }
    return support::Status::error(ids::kBadMagic, origin_ + " does not begin with \"NVTRC\\0\\0\\0\"");
  }

  facts_.schema_version = v1::load_u32(base + v1::kHeaderSchemaVersion);
  if (facts_.schema_version != v1::kSchemaVersion) {
    return support::Status::error(ids::kUnsupportedVersion,
                                  "schema_version is " + std::to_string(facts_.schema_version) +
                                      ", this reader implements " +
                                      std::to_string(v1::kSchemaVersion));
  }

  facts_.target_id = v1::load_u32(base + v1::kHeaderTargetId);
  if (facts_.target_id != limits_.accepted_target_id) {
    return support::Status::error(ids::kTargetMismatch,
                                  "target_id is " + std::to_string(facts_.target_id) +
                                      ", the configured reader accepts " +
                                      std::to_string(limits_.accepted_target_id));
  }
  if (!has_control_decoder(facts_.target_id)) {
    return support::Status::error(ids::kDecoderUnavailable,
                                  "this build has no control extractor for target " +
                                      std::to_string(facts_.target_id) +
                                      ", so the raw-word comparison of spec-01 s.6.3 cannot run");
  }

  facts_.producer_id = v1::load_u64(base + v1::kHeaderProducerId);
  facts_.producer_version = v1::load_u64(base + v1::kHeaderProducerVersion);
  facts_.reached = V1OpenStage::kIdentity;
  if (!all_zero(base + v1::kHeaderReserved, v1::kHeaderReservedBytes)) {
    return reserved("the header's reserved bytes at offset 84 are not zero");
  }

  facts_.static_offset = v1::load_u64(base + v1::kHeaderStaticOffset);
  facts_.static_length = v1::load_u64(base + v1::kHeaderStaticLength);
  facts_.dynamic_offset = v1::load_u64(base + v1::kHeaderDynamicOffset);
  facts_.dynamic_length = v1::load_u64(base + v1::kHeaderDynamicLength);

  const std::uint64_t footer_at = size - v1::kFooterSize;
  if (facts_.static_offset != v1::kHeaderSize) {
    return integrity("static_offset is " + std::to_string(facts_.static_offset) +
                     ", the static section begins immediately after the 128-byte header");
  }
  if (facts_.static_length > footer_at - facts_.static_offset) {
    return integrity("the static section runs past the footer");
  }
  if (facts_.dynamic_offset != facts_.static_offset + facts_.static_length) {
    return integrity("dynamic_offset is " + std::to_string(facts_.dynamic_offset) +
                     ", the dynamic section begins where the static section ends, at " +
                     std::to_string(facts_.static_offset + facts_.static_length));
  }
  if (facts_.dynamic_offset + facts_.dynamic_length != footer_at) {
    return integrity("the dynamic section ends at " +
                     std::to_string(facts_.dynamic_offset + facts_.dynamic_length) +
                     ", the footer begins at " + std::to_string(footer_at));
  }
  facts_.reached = V1OpenStage::kGeometry;

  const std::uint8_t* footer = base + footer_at;
  for (std::size_t i = 0; i < sizeof(v1::kFooterMagic); ++i) {
    if (footer[v1::kFooterMagicOffset + i] != static_cast<std::uint8_t>(v1::kFooterMagic[i])) {
      return integrity("the last 128 bytes do not begin with \"NVTRCEND\", so the file has no "
                       "terminal footer");
    }
  }
  facts_.completion_state = v1::load_u32(footer + v1::kFooterCompletionState);
  if (facts_.completion_state != v1::kCompletionComplete) {
    return integrity("completion_state is " + std::to_string(facts_.completion_state) +
                     ", which states an incomplete artefact");
  }
  if (!all_zero(footer + v1::kFooterReserved, 4)) {
    return reserved("the footer's reserved bytes at offset 12 are not zero");
  }
  facts_.record_count = v1::load_u64(footer + v1::kFooterRecordCount);
  facts_.instruction_record_count = v1::load_u64(footer + v1::kFooterInstructionRecordCount);

  const std::uint64_t functions = v1::load_u32(base + v1::kHeaderFunctionCount);
  const std::uint64_t allocations = v1::load_u32(base + v1::kHeaderAllocationCount);
  const std::uint64_t instructions = v1::load_u32(base + v1::kHeaderInstructionCount);
  const std::uint64_t regions = v1::load_u32(base + v1::kHeaderSpinloopRegionCount);
  const std::uint64_t name_blob = v1::load_u32(base + v1::kHeaderNameBlobLength);
  facts_.function_count = functions;
  facts_.allocation_count = allocations;
  facts_.instruction_count = instructions;
  facts_.spinloop_region_count = regions;
  facts_.name_blob_length = name_blob;
  if (functions > limits_.max_function_count) {
    return exceeded("function_count", functions, limits_.max_function_count);
  }
  if (allocations > limits_.max_allocation_count) {
    return exceeded("allocation_count", allocations, limits_.max_allocation_count);
  }
  if (instructions > limits_.max_instruction_rows) {
    return exceeded("instruction_count", instructions, limits_.max_instruction_rows);
  }
  if (facts_.record_count > limits_.max_total_records) {
    return exceeded("record_count", facts_.record_count, limits_.max_total_records);
  }

  const std::uint64_t stated = functions * v1::kFunctionRowSize +
                               allocations * v1::kAllocationRowSize +
                               instructions * v1::kInstructionRowSize +
                               regions * v1::kSpinloopRegionRowSize + name_blob;
  if (stated != facts_.static_length) {
    return integrity("static_length is " + std::to_string(facts_.static_length) +
                     ", the four counts and the name blob length state " + std::to_string(stated));
  }
  facts_.reached = V1OpenStage::kHeader;
  return support::Status::ok();
}

support::Status decode_static_section(const std::uint8_t* base, std::uint64_t static_offset,
                                      StaticAllocationEncoding allocation_encoding,
                                      StaticFunctionEncoding function_encoding,
                                      StaticTableStorage* out_storage,
                                      std::uint32_t target_id) {
  const std::size_t function_count = v1::load_u32(base + v1::kHeaderFunctionCount);
  const std::size_t allocation_count = v1::load_u32(base + v1::kHeaderAllocationCount);
  const std::size_t instruction_count = v1::load_u32(base + v1::kHeaderInstructionCount);
  const std::size_t region_count = v1::load_u32(base + v1::kHeaderSpinloopRegionCount);
  const std::size_t name_blob_length = v1::load_u32(base + v1::kHeaderNameBlobLength);

  std::size_t at = static_cast<std::size_t>(static_offset);
  std::vector<FunctionRow> functions(function_count);
  std::vector<std::uint32_t> name_offsets(function_count);
  std::vector<std::uint32_t> name_lengths(function_count);
  for (std::size_t i = 0; i < function_count; ++i) {
    const std::uint8_t* row = base + at + i * v1::kFunctionRowSize;
    if (function_encoding == StaticFunctionEncoding::ContainerTarget &&
        !all_zero(row + v1::kFunctionReserved, 4)) {
      return reserved("function row " + std::to_string(i) +
                      ": the reserved bytes at offset 28 are not zero");
    }
    functions[i].function_id = v1::load_u32(row + v1::kFunctionId);
    name_offsets[i] = v1::load_u32(row + v1::kFunctionNameOffset);
    name_lengths[i] = v1::load_u32(row + v1::kFunctionNameLength);
    functions[i].instruction_first = v1::load_u32(row + v1::kFunctionInstructionFirst);
    functions[i].instruction_count = v1::load_u32(row + v1::kFunctionInstructionCount);
    functions[i].register_count = v1::load_u32(row + v1::kFunctionRegisterCount);
    functions[i].shared_bytes = v1::load_u32(row + v1::kFunctionSharedBytes);
    functions[i].target_id =
        function_encoding == StaticFunctionEncoding::PerFunctionTarget
            ? v1::load_u32(row + v1::kFunctionReserved)
            : target_id;
    const std::uint64_t last =
        static_cast<std::uint64_t>(name_offsets[i]) + name_lengths[i];
    if (last > name_blob_length) {
      return integrity("function row " + std::to_string(i) + " names characters [" +
                       std::to_string(name_offsets[i]) + ", " + std::to_string(last) +
                       ") of a name blob of " + std::to_string(name_blob_length) + " bytes");
    }
  }

  at += function_count * v1::kFunctionRowSize;
  std::vector<AllocationRow> allocations(allocation_count);
  for (std::size_t i = 0; i < allocation_count; ++i) {
    const std::uint8_t* row = base + at + i * v1::kAllocationRowSize;
    if (allocation_encoding == StaticAllocationEncoding::V1Reserved) {
      if (!all_zero(row + v1::kAllocationReserved, 8)) {
        return reserved("allocation row " + std::to_string(i) +
                        ": the reserved bytes at offset 24 are not zero");
      }
      allocations[i].mapping_kind = AllocationMappingKind::Unknown;
      allocations[i].page_class = AllocationPageClass::Unknown;
    } else {
      if (!all_zero(row + v2::kAllocationReserved, v2::kAllocationReservedBytes)) {
        return reserved("allocation row " + std::to_string(i) +
                        ": the v2 reserved bytes at offset 26 are not zero");
      }
      allocations[i].mapping_kind =
          static_cast<AllocationMappingKind>(row[v2::kAllocationMappingKind]);
      allocations[i].page_class =
          static_cast<AllocationPageClass>(row[v2::kAllocationPageClass]);
    }
    allocations[i].allocation_id = v1::load_u32(row + v1::kAllocationId);
    const std::uint32_t space = v1::load_u32(row + v1::kAllocationSpace);
    if (space > 0xFFu) {
      return reserved("allocation row " + std::to_string(i) + ": space is " +
                      std::to_string(space) + ", which is outside its stated set");
    }
    allocations[i].space = static_cast<MemorySpace>(space);
    allocations[i].logical_base = v1::load_u64(row + v1::kAllocationLogicalBase);
    allocations[i].length = v1::load_u64(row + v1::kAllocationLength);
  }

  at += allocation_count * v1::kAllocationRowSize;
  std::vector<StaticInstruction> instructions(instruction_count);
  std::vector<RawWord> raw_words(instruction_count);
  for (std::size_t i = 0; i < instruction_count; ++i) {
    const std::uint8_t* row = base + at + i * v1::kInstructionRowSize;
    const std::string where = "instruction row " + std::to_string(i);
    if (!all_zero(row + v1::kInstructionReserved, v1::kInstructionReservedBytes)) {
      return reserved(where + ": the reserved bytes at offset 49 are not zero");
    }
    StaticInstruction& out = instructions[i];
    out.function_id = v1::load_u32(row + v1::kInstructionFunctionId);
    out.pc_offset = v1::load_u32(row + v1::kInstructionPcOffset);
    for (std::size_t b = 0; b < v1::kInstructionRawWordBytes; ++b) {
      raw_words[i].byte[b] = row[v1::kInstructionRawWord + b];
    }
    out.base_opcode = v1::load_u32(row + v1::kInstructionBaseOpcode);
    out.klass = static_cast<InstructionClass>(row[v1::kInstructionClass]);
    out.space = static_cast<MemorySpace>(row[v1::kInstructionMemorySpace]);
    out.access = static_cast<AccessKind>(row[v1::kInstructionAccessKind]);
    out.access_width_log2 = row[v1::kInstructionAccessWidthLog2];
    out.predicate_register = row[v1::kInstructionPredicateRegister];
    const std::uint8_t flags = row[v1::kInstructionPredicateFlags];
    if ((flags & ~(v1::kPredicateNegateBit | v1::kPredicateUniformBit)) != 0) {
      return reserved(where + ": the predicate flag byte has a bit above bit 1 set");
    }
    out.predicate_negate = static_cast<std::uint8_t>((flags & v1::kPredicateNegateBit) != 0);
    out.predicate_uniform = static_cast<std::uint8_t>((flags & v1::kPredicateUniformBit) != 0);
    out.dst_count = row[v1::kInstructionDstCount];
    out.src_count = row[v1::kInstructionSrcCount];
    out.async_group_op = row[v1::kInstructionAsyncGroupOp];
    out.depbar_barrier = row[v1::kInstructionDepbarBarrier];
    out.depbar_threshold = row[v1::kInstructionDepbarThreshold];
    out.subcore_rule = row[v1::kInstructionSubcoreRule];
    out.reuse_mask = row[v1::kInstructionReuseMask];
    out.wait_mask = row[v1::kInstructionWaitMask];
    out.stall_count = row[v1::kInstructionStallCount];
    out.write_barrier = row[v1::kInstructionWriteBarrier];
    out.read_barrier = row[v1::kInstructionReadBarrier];
    out.yield_encoded = row[v1::kInstructionYieldEncoded];
    out.spinloop_region = v1::load_u16(row + v1::kInstructionSpinloopRegion);
    out.spinloop_role = row[v1::kInstructionSpinloopRole];
    out.branch_target_pc = v1::load_u32(row + v1::kInstructionBranchTargetPc);
    for (std::size_t s = 0; s < v1::kOperandSlotCount; ++s) {
      const std::uint8_t* slot = row + v1::kInstructionOperands + s * v1::kOperandSlotSize;
      if (slot[v1::kOperandReserved] != 0) {
        return reserved(where + " operand slot " + std::to_string(s) +
                        ": the reserved byte at offset 3 is not zero");
      }
      Operand operand;
      operand.kind = static_cast<OperandKind>(slot[v1::kOperandKind]);
      operand.index = slot[v1::kOperandIndex];
      operand.width_regs = slot[v1::kOperandWidthRegs];
      operand.value = static_cast<std::int64_t>(v1::load_u64(slot + v1::kOperandValue));
      if (s < 2) {
        out.dst[s] = operand;
      } else {
        out.src[s - 2] = operand;
      }
    }
  }

  at += instruction_count * v1::kInstructionRowSize;
  std::vector<SpinloopRegion> regions(region_count);
  for (std::size_t i = 0; i < region_count; ++i) {
    const std::uint8_t* row = base + at + i * v1::kSpinloopRegionRowSize;
    if (!all_zero(row + v1::kRegionReserved, v1::kRegionReservedBytes)) {
      return reserved("spinloop region row " + std::to_string(i) +
                      ": the reserved bytes at offset 17 are not zero");
    }
    regions[i].function_id = v1::load_u32(row + v1::kRegionFunctionId);
    regions[i].entry_pc = v1::load_u32(row + v1::kRegionEntryPc);
    regions[i].exit_test_pc = v1::load_u32(row + v1::kRegionExitTestPc);
    regions[i].back_edge_pc = v1::load_u32(row + v1::kRegionBackEdgePc);
    regions[i].operand_count = row[v1::kRegionOperandCount];
  }

  at += region_count * v1::kSpinloopRegionRowSize;
  std::string name_blob(reinterpret_cast<const char*>(base + at), name_blob_length);

  out_storage->adopt(functions, allocations, instructions, regions, raw_words, name_blob,
                     name_offsets, name_lengths, target_id);
  // The same validation the producer ran, over the decoded form. A reader with
  // its own opinion of validity would accept containers the writer cannot
  // produce, or reject ones it can.
  return validate_static_tables(out_storage->tables(), out_storage->raw_words(), target_id);
}

support::Status V1Reader::read_static_section() {
  return decode_static_section(bytes_.data(), facts_.static_offset,
                               StaticAllocationEncoding::V1Reserved,
                               StaticFunctionEncoding::ContainerTarget, &storage_,
                               facts_.target_id);
}

support::Status V1Reader::decode_record_at(std::size_t at, std::size_t* next_at,
                                           std::uint8_t* type, std::size_t* payload_at,
                                           std::size_t* payload_length) {
  const std::uint8_t* base = bytes_.data();
  const std::size_t end =
      static_cast<std::size_t>(facts_.dynamic_offset + facts_.dynamic_length);
  if (at + v1::kRecordHeaderSize > end) {
    return integrity(record_reference(at) +
                     " has no room for its two-byte header before the section ends");
  }
  *type = base[at + v1::kRecordType];
  const std::uint8_t length_class = base[at + v1::kRecordLengthClass];

  std::uint8_t expected_class = 0;
  if (!v1::class_of_type(*type, &expected_class)) {
    return support::Status::error(ids::kUnknownRecord,
                                  record_reference(at) + " has record type " +
                                      std::to_string(*type) +
                                      ", which this reader does not implement");
  }
  if (length_class >= v1::kFirstReservedClass) {
    return reserved(record_reference(at) + " has length class " + std::to_string(length_class) +
                    ", and 7 and above are reserved");
  }
  if (length_class != expected_class) {
    return reserved(record_reference(at) + " pairs type " + std::to_string(*type) +
                    " with length class " + std::to_string(length_class) +
                    ", which is not a pair in the spec-01 s.4.4 table");
  }

  *payload_at = at + v1::kRecordPayload;
  if (length_class == v1::kClassVariable) {
    std::size_t fixed = 0;
    std::size_t element = 0;
    v1::variable_shape_of_type(*type, &fixed, &element);
    if (*payload_at + fixed > end) {
      return integrity(record_reference(at) +
                       " is framed past the end of the dynamic section by its fixed part");
    }
    const std::size_t count_at = *type == v1::kTypeInstruction
                                     ? v1::kInstructionRecordAddrCount
                                     : v1::kSpinloopRecordOperandCount;
    const std::size_t count = v1::load_u16(base + *payload_at + count_at);
    *payload_length = fixed + count * element;
  } else if (!v1::fixed_payload_length(length_class, payload_length)) {
    return reserved(record_reference(at) + " has length class " + std::to_string(length_class) +
                    ", which names no payload length");
  }

  const std::uint64_t record_bytes = v1::kRecordHeaderSize + *payload_length;
  if (record_bytes > limits_.max_record_length) {
    return exceeded(record_reference(at) + " length", record_bytes, limits_.max_record_length);
  }
  if (*payload_at + *payload_length > end) {
    return integrity(record_reference(at) + " is framed " +
                     std::to_string(*payload_at + *payload_length - end) +
                     " bytes past the end of the dynamic section");
  }
  *next_at = *payload_at + *payload_length;
  return support::Status::ok();
}

support::Status V1Reader::lookup_warp(const WarpKey& key, WarpHandle* out) const {
  const std::vector<WarpKey>& keys = warp_keys_;
  const std::vector<std::uint32_t>::const_iterator found = std::lower_bound(
      sorted_handles_.begin(), sorted_handles_.end(), key,
      [&keys](std::uint32_t handle, const WarpKey& probe) {
        return warp_key_less(keys[handle], probe);
      });
  if (found == sorted_handles_.end() || !warp_key_same(keys[*found], key)) {
    return integrity("a ContextSelect record names a warp the open-time scan did not see");
  }
  *out = *found;
  return support::Status::ok();
}

support::Status V1Reader::scan_dynamic_section() {
  const std::uint8_t* base = bytes_.data();
  const std::size_t end =
      static_cast<std::size_t>(facts_.dynamic_offset + facts_.dynamic_length);
  std::size_t at = static_cast<std::size_t>(facts_.dynamic_offset);
  std::uint64_t records = 0;
  std::uint64_t instruction_records = 0;
  bool have_context = false;
  WarpKey context_key = {};
  std::map<std::uint32_t, TraceEvent::LaunchBegin> launches;
  const StaticTables& tables = storage_.tables();

  while (at < end) {
    std::uint8_t type = 0;
    std::size_t payload_at = 0;
    std::size_t payload_length = 0;
    std::size_t next_at = 0;
    const support::Status framed =
        decode_record_at(at, &next_at, &type, &payload_at, &payload_length);
    if (!framed.is_ok()) {
      return framed;
    }
    const std::uint8_t* payload = base + payload_at;
    ++records;
    if (records > limits_.max_total_records) {
      return exceeded("the record count", records, limits_.max_total_records);
    }

    switch (type) {
      case v1::kTypeLaunchBegin: {
        if (!all_zero(payload + v1::kLaunchBeginReserved, v1::kLaunchBeginReservedBytes)) {
          return reserved(record_reference(at) +
                          " is a LaunchBegin whose reserved bytes at payload offset 44 are not "
                          "zero");
        }
        const std::uint32_t function_id = v1::load_u32(payload + v1::kLaunchBeginFunctionId);
        if (function_id >= tables.function_count) {
          return integrity(record_reference(at) + " launches function " +
                           std::to_string(function_id) +
                           ", which is not a row of the function table");
        }
        TraceEvent::LaunchBegin launch;
        launch.function_id = function_id;
        launch.launch_seq = v1::load_u32(payload + v1::kLaunchBeginLaunchSeq);
        for (std::size_t dimension = 0; dimension < 3; ++dimension) {
          launch.grid[dimension] =
              v1::load_u32(payload + v1::kLaunchBeginGrid + 4 * dimension);
          launch.block[dimension] =
              v1::load_u32(payload + v1::kLaunchBeginBlock + 4 * dimension);
        }
        launch.shared_bytes =
            v1::load_u32(payload + v1::kLaunchBeginSharedBytes);
        launch.stream = v1::load_u64(payload + v1::kLaunchBeginStream);
        if (!launches.insert(std::make_pair(launch.launch_seq, launch)).second) {
          return integrity(record_reference(at) + " repeats LaunchBegin for launch " +
                           std::to_string(launch.launch_seq));
        }
        LaunchGeometry geometry;
        const support::Status valid_geometry =
            validate_launch_geometry(launch, record_reference(at), &geometry);
        if (!valid_geometry.is_ok()) {
          return valid_geometry;
        }
        break;
      }
      case v1::kTypeLaunchEnd:
        break;
      case v1::kTypeContextSelect: {
        if (!all_zero(payload + v1::kContextSelectReserved16, 2) ||
            !all_zero(payload + v1::kContextSelectReserved, v1::kContextSelectReservedBytes)) {
          return reserved(record_reference(at) +
                          " is a ContextSelect whose reserved bytes are not zero");
        }
        const WarpKey key = read_warp_key(payload);
        WarpHandle handle = 0;
        if (!lookup_warp(key, &handle).is_ok()) {
          handle = static_cast<WarpHandle>(warp_keys_.size());
          warp_keys_.push_back(key);
          const std::vector<WarpKey>& keys = warp_keys_;
          const std::vector<std::uint32_t>::iterator place = std::lower_bound(
              sorted_handles_.begin(), sorted_handles_.end(), key,
              [&keys](std::uint32_t existing, const WarpKey& probe) {
                return warp_key_less(keys[existing], probe);
              });
          sorted_handles_.insert(place, handle);
        }
        context_key = key;
        have_context = true;
        break;
      }
      case v1::kTypeInstruction: {
        if (!have_context) {
          return integrity(record_reference(at) +
                           " is an Instruction record and no ContextSelect record precedes it, so "
                           "it names no warp");
        }
        if (!all_zero(payload + v1::kInstructionRecordReserved, 2)) {
          return reserved(record_reference(at) +
                          " is an Instruction whose reserved bytes at payload offset 26 are not "
                          "zero");
        }
        ++instruction_records;
        const std::uint32_t static_id = v1::load_u32(payload + v1::kInstructionRecordStaticId);
        if (static_id >= tables.instruction_count) {
          return integrity(record_reference(at) + " names instruction row " +
                           std::to_string(static_id) +
                           ", which is not a row of the instruction table");
        }
        const std::uint64_t active = v1::load_u64(payload + v1::kInstructionRecordActiveMask);
        const std::uint64_t predicated =
            v1::load_u64(payload + v1::kInstructionRecordPredicateMask);
        if ((active >> 32) != 0 || (predicated >> 32) != 0) {
          return support::Status::error(ids::kRangeLane,
                                        record_reference(at) +
                                            " carries a lane mask with a bit above lane 31");
        }
        const std::map<std::uint32_t, TraceEvent::LaunchBegin>::const_iterator launch =
            launches.find(context_key.launch_seq);
        if (launch == launches.end()) {
          return integrity(record_reference(at) +
                           " belongs to a warp whose launch has no LaunchBegin");
        }
        TraceEvent::Instruction instruction;
        instruction.warp = 0;
        instruction.static_id = static_id;
        instruction.warp_ordinal =
            v1::load_u32(payload + v1::kInstructionRecordWarpOrdinal);
        instruction.active_mask = static_cast<std::uint32_t>(active);
        instruction.predicate_mask = static_cast<std::uint32_t>(predicated);
        instruction.addr_first = 0;
        instruction.addr_count =
            v1::load_u16(payload + v1::kInstructionRecordAddrCount);
        const support::Status instruction_status = validate_instruction_semantics(
            tables, launch->second, instruction, record_reference(at));
        if (!instruction_status.is_ok()) {
          return instruction_status;
        }
        const std::size_t addr_count = v1::load_u16(payload + v1::kInstructionRecordAddrCount);
        if (addr_count > limits_.max_addresses_per_record) {
          return exceeded(record_reference(at) + " address count", addr_count,
                          limits_.max_addresses_per_record);
        }
        std::uint8_t previous_lane = 0;
        for (std::size_t a = 0; a < addr_count; ++a) {
          const std::uint8_t* element =
              payload + v1::kInstructionRecordFixed + a * v1::kAddressElementSize;
          if (element[v1::kAddressReserved] != 0) {
            return reserved(record_reference(at) + " address " + std::to_string(a) +
                            " has a non-zero reserved byte");
          }
          const std::uint8_t lane = element[v1::kAddressLane];
          if (lane > 31) {
            return support::Status::error(ids::kRangeLane,
                                          record_reference(at) + " address " + std::to_string(a) +
                                              " is at lane " + std::to_string(lane));
          }
          if (a > 0 && lane <= previous_lane) {
            return support::Status::error(ids::kRangeLane,
                                          record_reference(at) +
                                              " addresses do not strictly ascend by lane at " +
                                              std::to_string(a));
          }
          previous_lane = lane;
          const std::size_t allocation = v1::load_u16(element + v1::kAddressAllocationId);
          if (allocation >= tables.allocation_count) {
            return integrity(record_reference(at) + " address " + std::to_string(a) +
                             " names allocation " + std::to_string(allocation) +
                             ", which is not a row of the allocation table");
          }
          LaneAddress address;
          address.lane = lane;
          address.allocation_id = static_cast<std::uint16_t>(allocation);
          address.offset = v1::load_u64(element + v1::kAddressOffset);
          const support::Status address_status = validate_lane_address_semantics(
              tables, launch->second, instruction, address,
              record_reference(at) + " address " + std::to_string(a));
          if (!address_status.is_ok()) {
            return address_status;
          }
        }
        break;
      }
      case v1::kTypeMemcpyHtoD:
      case v1::kTypeMemcpyDtoH: {
        if (!all_zero(payload + v1::kMemcpyReserved, 4)) {
          return reserved(record_reference(at) +
                          " is a Memcpy whose reserved bytes at payload offset 4 are not zero");
        }
        const std::uint32_t allocation = v1::load_u32(payload + v1::kMemcpyAllocationId);
        if (allocation >= tables.allocation_count) {
          return integrity(record_reference(at) + " copies allocation " +
                           std::to_string(allocation) +
                           ", which is not a row of the allocation table");
        }
        TraceEvent::Memcpy copy;
        copy.allocation_id = allocation;
        copy.offset = 0;
        copy.length = v1::load_u64(payload + v1::kMemcpyLength);
        const support::Status copy_status =
            validate_memcpy_semantics(tables, copy, record_reference(at));
        if (!copy_status.is_ok()) {
          return copy_status;
        }
        break;
      }
      case v1::kTypeSpinloopOperand:
        // Framing-legal in v1 and rejected by v1's validation. DR-0016 bounds
        // where a captured operand value may appear, and v1 carries no
        // declaration a reader could check it against, so the record is refused
        // in this encoding rather than accepted unchecked.
        return reserved(record_reference(at) +
                        " is a SpinloopOperand record, which DR-0016 does not permit in a v1 "
                        "container");
      default:
        return support::Status::error(ids::kUnknownRecord,
                                      record_reference(at) + " has record type " +
                                          std::to_string(type) +
                                          ", which this reader does not implement");
    }
    at = next_at;
  }

  if (records != facts_.record_count) {
    return integrity("the footer states " + std::to_string(facts_.record_count) +
                     " records and the dynamic section holds " + std::to_string(records));
  }
  if (instruction_records != facts_.instruction_record_count) {
    return integrity("the footer states " + std::to_string(facts_.instruction_record_count) +
                     " instruction records and the dynamic section holds " +
                     std::to_string(instruction_records));
  }
  return support::Status::ok();
}

const StaticTables& V1Reader::statics() const { return storage_.tables(); }

std::size_t V1Reader::warp_count() const { return warp_keys_.size(); }

WarpKey V1Reader::warp_key(WarpHandle handle) const {
  if (handle >= warp_keys_.size()) {
    WarpKey empty;
    empty.launch_seq = 0;
    empty.cta[0] = 0;
    empty.cta[1] = 0;
    empty.cta[2] = 0;
    empty.warp_in_cta = 0;
    return empty;
  }
  return warp_keys_[handle];
}

support::Status V1Reader::next(EventBatch* batch) {
  batch->event_count = 0;
  batch->addr_count = 0;
  batch->operand_count = 0;
  if (!status_.is_ok()) {
    return status_;
  }
  // A batch with room for nothing would be filled with nothing and returned ok,
  // which the caller cannot tell from the end of the stream.
  if (batch->event_capacity == 0) {
    return support::Status::error(ids::kLimitExceeded,
                                  "the caller's batch has capacity for no events at all");
  }
  const std::uint8_t* base = bytes_.data();
  const std::size_t end =
      static_cast<std::size_t>(facts_.dynamic_offset + facts_.dynamic_length);

  while (position_ < end) {
    std::uint8_t type = 0;
    std::size_t payload_at = 0;
    std::size_t payload_length = 0;
    std::size_t next_at = 0;
    // The scan at open() already framed and validated every record, so this
    // cannot fail; it is called again rather than remembering every offset,
    // because a position per record is proportional to the stream and the whole
    // point of a reader is that the stream does not have to be held.
    const support::Status framed =
        decode_record_at(position_, &next_at, &type, &payload_at, &payload_length);
    if (!framed.is_ok()) {
      status_ = framed;
      return status_;
    }
    const std::uint8_t* payload = base + payload_at;

    if (type == v1::kTypeContextSelect) {
      WarpHandle handle = 0;
      const support::Status found = lookup_warp(read_warp_key(payload), &handle);
      if (!found.is_ok()) {
        status_ = found;
        return status_;
      }
      context_warp_ = handle;
      position_ = next_at;
      continue;
    }

    if (batch->event_count == batch->event_capacity) {
      return support::Status::ok();
    }
    std::size_t addrs_needed = 0;
    if (type == v1::kTypeInstruction) {
      addrs_needed = v1::load_u16(payload + v1::kInstructionRecordAddrCount);
      if (batch->addr_count + addrs_needed > batch->addr_capacity) {
        if (batch->event_count != 0) {
          return support::Status::ok();
        }
        // An empty batch that still cannot hold one record's addresses would
        // otherwise be returned with no events, which a caller cannot tell from
        // the end of the stream. The bound the caller has to size against is
        // the configured maximum, so that is what the detail names.
        return exceeded("the caller's address capacity of " +
                            std::to_string(batch->addr_capacity) + " against one record's",
                        addrs_needed, limits_.max_addresses_per_record);
      }
    }

    TraceEvent& event = batch->events[batch->event_count];
    switch (type) {
      case v1::kTypeLaunchBegin:
        event.kind = EventKind::LaunchBegin;
        event.launch_begin.function_id = v1::load_u32(payload + v1::kLaunchBeginFunctionId);
        event.launch_begin.launch_seq = v1::load_u32(payload + v1::kLaunchBeginLaunchSeq);
        for (std::size_t d = 0; d < 3; ++d) {
          event.launch_begin.grid[d] = v1::load_u32(payload + v1::kLaunchBeginGrid + 4 * d);
          event.launch_begin.block[d] = v1::load_u32(payload + v1::kLaunchBeginBlock + 4 * d);
        }
        event.launch_begin.shared_bytes = v1::load_u32(payload + v1::kLaunchBeginSharedBytes);
        event.launch_begin.stream = v1::load_u64(payload + v1::kLaunchBeginStream);
        break;
      case v1::kTypeLaunchEnd:
        event.kind = EventKind::LaunchEnd;
        event.launch_end.launch_seq = v1::load_u32(payload + v1::kLaunchEndLaunchSeq);
        break;
      case v1::kTypeMemcpyHtoD:
      case v1::kTypeMemcpyDtoH:
        event.kind = type == v1::kTypeMemcpyHtoD ? EventKind::MemcpyHtoD : EventKind::MemcpyDtoH;
        event.memcpy.allocation_id = v1::load_u32(payload + v1::kMemcpyAllocationId);
        event.memcpy.offset = 0;
        event.memcpy.length = v1::load_u64(payload + v1::kMemcpyLength);
        break;
      case v1::kTypeInstruction: {
        event.kind = EventKind::Instruction;
        event.instruction.warp = context_warp_;
        event.instruction.static_id = v1::load_u32(payload + v1::kInstructionRecordStaticId);
        event.instruction.warp_ordinal = v1::load_u32(payload + v1::kInstructionRecordWarpOrdinal);
        event.instruction.active_mask = static_cast<std::uint32_t>(
            v1::load_u64(payload + v1::kInstructionRecordActiveMask));
        event.instruction.predicate_mask = static_cast<std::uint32_t>(
            v1::load_u64(payload + v1::kInstructionRecordPredicateMask));
        event.instruction.addr_first = static_cast<std::uint32_t>(batch->addr_count);
        event.instruction.addr_count = static_cast<std::uint16_t>(addrs_needed);
        for (std::size_t a = 0; a < addrs_needed; ++a) {
          const std::uint8_t* element =
              payload + v1::kInstructionRecordFixed + a * v1::kAddressElementSize;
          LaneAddress& address = batch->addrs[batch->addr_count + a];
          address.lane = element[v1::kAddressLane];
          address.allocation_id = v1::load_u16(element + v1::kAddressAllocationId);
          address.offset = v1::load_u64(element + v1::kAddressOffset);
        }
        batch->addr_count += addrs_needed;
        break;
      }
      default:
        status_ = support::Status::error(ids::kUnknownRecord,
                                         record_reference(position_) +
                                             " has a record type the scan admitted and this decode "
                                             "does not implement");
        return status_;
    }
    ++batch->event_count;
    position_ = next_at;
  }
  return support::Status::ok();
}

bool V1Reader::supports_warp_access() const { return false; }

support::Status V1Reader::seek_warp(WarpHandle handle, WarpCursor* out) {
  static_cast<void>(handle);
  static_cast<void>(out);
  // The batch and the cursor are left untouched. spec-01 section 5: handing
  // back an empty batch is what this diagnostic exists to replace.
  return support::Status::error(ids::kAccessModeUnavailable,
                                "this is a v1 container, which is a stream and carries no block "
                                "index, so a warp cannot be reached without draining");
}

support::Status V1Reader::next_in_warp(WarpCursor* cursor, EventBatch* batch) {
  static_cast<void>(cursor);
  static_cast<void>(batch);
  return support::Status::error(ids::kAccessModeUnavailable,
                                "this is a v1 container, which is a stream and carries no block "
                                "index, so per-warp replay is not available");
}

support::Status V1Reader::status() const { return status_; }

const V1ContainerFacts& V1Reader::facts() const { return facts_; }

const StaticTableStorage& V1Reader::storage() const { return storage_; }

const std::vector<RawWord>& V1Reader::raw_words() const { return storage_.raw_words(); }

std::unique_ptr<TraceReader> make_v1_reader(const support::ConfigTree& limits) {
  return std::unique_ptr<TraceReader>(new V1Reader(limits));
}

}  // namespace trace
}  // namespace nvarchsim
