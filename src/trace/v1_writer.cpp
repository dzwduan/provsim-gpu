#include "trace/v1_writer.h"

#include <map>
#include <string>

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

std::string event_reference(std::size_t index) {
  return "event " + std::to_string(index);
}

typedef std::map<std::uint32_t, TraceEvent::LaunchBegin> LaunchMap;

support::Status collect_launches(const V1WriteRequest& request, LaunchMap* out) {
  out->clear();
  for (std::size_t index = 0; index < request.events.size(); ++index) {
    const TraceEvent& event = request.events[index].event;
    if (event.kind != EventKind::LaunchBegin) {
      continue;
    }
    if (!out->insert(std::make_pair(event.launch_begin.launch_seq,
                                    event.launch_begin))
             .second) {
      return integrity(event_reference(index) + " repeats LaunchBegin for launch " +
                       std::to_string(event.launch_begin.launch_seq));
    }
  }
  return support::Status::ok();
}

const TraceEvent::LaunchBegin* launch_of(const V1WriteRequest& request,
                                        const LaunchMap& launches,
                                        WarpHandle warp) {
  if (warp >= request.warp_keys.size()) {
    return nullptr;
  }
  const LaunchMap::const_iterator found =
      launches.find(request.warp_keys[warp].launch_seq);
  return found == launches.end() ? nullptr : &found->second;
}

// Appends a record header and a zero-filled payload, and returns where the
// payload starts. The class comes from the type through the s.4.4 table and
// never from the caller, so a record whose class disagreed with its type could
// not be written even by mistake.
std::size_t begin_record(std::vector<std::uint8_t>* out, std::uint8_t type,
                         std::size_t payload_length) {
  std::uint8_t length_class = 0;
  v1::class_of_type(type, &length_class);
  out->push_back(type);
  out->push_back(length_class);
  const std::size_t payload = out->size();
  out->resize(payload + payload_length, 0);
  return payload;
}

std::size_t begin_fixed_record(std::vector<std::uint8_t>* out, std::uint8_t type) {
  std::uint8_t length_class = 0;
  v1::class_of_type(type, &length_class);
  std::size_t payload_length = 0;
  v1::fixed_payload_length(length_class, &payload_length);
  return begin_record(out, type, payload_length);
}

void write_operand(std::uint8_t* at, const Operand& operand) {
  at[v1::kOperandKind] = static_cast<std::uint8_t>(operand.kind);
  at[v1::kOperandIndex] = operand.index;
  at[v1::kOperandWidthRegs] = operand.width_regs;
  at[v1::kOperandReserved] = 0;
  v1::store_u64(at + v1::kOperandValue, static_cast<std::uint64_t>(operand.value));
}

void write_static_section(const StaticTableStorage& statics, std::vector<std::uint8_t>* out) {
  const StaticTables& tables = statics.tables();

  for (std::size_t i = 0; i < tables.function_count; ++i) {
    const FunctionRow& row = tables.functions[i];
    const std::size_t at = out->size();
    out->resize(at + v1::kFunctionRowSize, 0);
    std::uint8_t* row_bytes = out->data() + at;
    v1::store_u32(row_bytes + v1::kFunctionId, row.function_id);
    v1::store_u32(row_bytes + v1::kFunctionNameOffset, statics.name_offset(i));
    v1::store_u32(row_bytes + v1::kFunctionNameLength, statics.name_length(i));
    v1::store_u32(row_bytes + v1::kFunctionInstructionFirst, row.instruction_first);
    v1::store_u32(row_bytes + v1::kFunctionInstructionCount, row.instruction_count);
    v1::store_u32(row_bytes + v1::kFunctionRegisterCount, row.register_count);
    v1::store_u32(row_bytes + v1::kFunctionSharedBytes, row.shared_bytes);
  }

  for (std::size_t i = 0; i < tables.allocation_count; ++i) {
    const AllocationRow& row = tables.allocations[i];
    const std::size_t at = out->size();
    out->resize(at + v1::kAllocationRowSize, 0);
    std::uint8_t* row_bytes = out->data() + at;
    v1::store_u32(row_bytes + v1::kAllocationId, row.allocation_id);
    v1::store_u32(row_bytes + v1::kAllocationSpace, static_cast<std::uint32_t>(row.space));
    v1::store_u64(row_bytes + v1::kAllocationLogicalBase, row.logical_base);
    v1::store_u64(row_bytes + v1::kAllocationLength, row.length);
  }

  for (std::size_t i = 0; i < tables.instruction_count; ++i) {
    const StaticInstruction& row = tables.instructions[i];
    const std::size_t at = out->size();
    out->resize(at + v1::kInstructionRowSize, 0);
    std::uint8_t* row_bytes = out->data() + at;
    v1::store_u32(row_bytes + v1::kInstructionFunctionId, row.function_id);
    v1::store_u32(row_bytes + v1::kInstructionPcOffset, row.pc_offset);
    for (std::size_t b = 0; b < v1::kInstructionRawWordBytes; ++b) {
      row_bytes[v1::kInstructionRawWord + b] = statics.raw_words()[i].byte[b];
    }
    v1::store_u32(row_bytes + v1::kInstructionBaseOpcode, row.base_opcode);
    row_bytes[v1::kInstructionClass] = static_cast<std::uint8_t>(row.klass);
    row_bytes[v1::kInstructionMemorySpace] = static_cast<std::uint8_t>(row.space);
    row_bytes[v1::kInstructionAccessKind] = static_cast<std::uint8_t>(row.access);
    row_bytes[v1::kInstructionAccessWidthLog2] = row.access_width_log2;
    row_bytes[v1::kInstructionPredicateRegister] = row.predicate_register;
    row_bytes[v1::kInstructionPredicateFlags] = static_cast<std::uint8_t>(
        (row.predicate_negate != 0 ? v1::kPredicateNegateBit : 0) |
        (row.predicate_uniform != 0 ? v1::kPredicateUniformBit : 0));
    row_bytes[v1::kInstructionDstCount] = row.dst_count;
    row_bytes[v1::kInstructionSrcCount] = row.src_count;
    row_bytes[v1::kInstructionAsyncGroupOp] = row.async_group_op;
    row_bytes[v1::kInstructionDepbarBarrier] = row.depbar_barrier;
    row_bytes[v1::kInstructionDepbarThreshold] = row.depbar_threshold;
    row_bytes[v1::kInstructionSubcoreRule] = row.subcore_rule;
    row_bytes[v1::kInstructionReuseMask] = row.reuse_mask;
    row_bytes[v1::kInstructionWaitMask] = row.wait_mask;
    row_bytes[v1::kInstructionStallCount] = row.stall_count;
    row_bytes[v1::kInstructionWriteBarrier] = row.write_barrier;
    row_bytes[v1::kInstructionReadBarrier] = row.read_barrier;
    row_bytes[v1::kInstructionYieldEncoded] = row.yield_encoded;
    v1::store_u16(row_bytes + v1::kInstructionSpinloopRegion, row.spinloop_region);
    row_bytes[v1::kInstructionSpinloopRole] = row.spinloop_role;
    v1::store_u32(row_bytes + v1::kInstructionBranchTargetPc, row.branch_target_pc);
    for (std::size_t s = 0; s < 2; ++s) {
      write_operand(row_bytes + v1::kInstructionOperands + s * v1::kOperandSlotSize, row.dst[s]);
    }
    for (std::size_t s = 0; s < 6; ++s) {
      write_operand(row_bytes + v1::kInstructionOperands + (2 + s) * v1::kOperandSlotSize,
                    row.src[s]);
    }
  }

  for (std::size_t i = 0; i < tables.spinloop_region_count; ++i) {
    const SpinloopRegion& row = tables.spinloop_regions[i];
    const std::size_t at = out->size();
    out->resize(at + v1::kSpinloopRegionRowSize, 0);
    std::uint8_t* row_bytes = out->data() + at;
    v1::store_u32(row_bytes + v1::kRegionFunctionId, row.function_id);
    v1::store_u32(row_bytes + v1::kRegionEntryPc, row.entry_pc);
    v1::store_u32(row_bytes + v1::kRegionExitTestPc, row.exit_test_pc);
    v1::store_u32(row_bytes + v1::kRegionBackEdgePc, row.back_edge_pc);
    row_bytes[v1::kRegionOperandCount] = row.operand_count;
  }

  out->insert(out->end(), statics.name_blob().begin(), statics.name_blob().end());
}

// Everything about an event that the reader would reject. A writer that could
// emit these would make the fixtures of spec-01 section 5 a test of two
// opinions rather than of the reader's.
support::Status validate_event(const V1WriteRequest& request,
                               const LaunchMap& launches, std::size_t index) {
  const StaticTables& tables = request.statics->tables();
  const V1Event& held = request.events[index];
  const std::string where = event_reference(index);

  switch (held.event.kind) {
    case EventKind::LaunchBegin:
      if (held.event.launch_begin.function_id >= tables.function_count) {
        return integrity(where + " launches function " +
                         std::to_string(held.event.launch_begin.function_id) +
                         ", which is not a row of the function table");
      }
      {
        LaunchGeometry geometry;
        return validate_launch_geometry(held.event.launch_begin, where, &geometry);
      }
    case EventKind::LaunchEnd:
      return support::Status::ok();
    case EventKind::MemcpyHtoD:
    case EventKind::MemcpyDtoH:
      if (held.event.memcpy.offset != 0) {
        return integrity(where + " has memcpy offset " +
                         std::to_string(held.event.memcpy.offset) +
                         ", which the v1 record cannot encode");
      }
      return validate_memcpy_semantics(tables, held.event.memcpy, where);
    case EventKind::Instruction: {
      if (held.event.instruction.warp >= request.warp_keys.size()) {
        return integrity(where + " names warp handle " +
                         std::to_string(held.event.instruction.warp) + ", which has no key");
      }
      if (held.event.instruction.static_id >= tables.instruction_count) {
        return integrity(where + " names instruction row " +
                         std::to_string(held.event.instruction.static_id) +
                         ", which is not a row of the instruction table");
      }
      const TraceEvent::LaunchBegin* launch =
          launch_of(request, launches, held.event.instruction.warp);
      if (launch == nullptr) {
        return integrity(where + " names a warp whose launch has no LaunchBegin");
      }
      const support::Status instruction = validate_instruction_semantics(
          tables, *launch, held.event.instruction, where);
      if (!instruction.is_ok()) {
        return instruction;
      }
      for (std::size_t a = 0; a < held.addrs.size(); ++a) {
        if (held.addrs[a].lane > 31) {
          return support::Status::error(ids::kRangeLane,
                                        where + " address " + std::to_string(a) + " is at lane " +
                                            std::to_string(held.addrs[a].lane));
        }
        if (a > 0 && held.addrs[a].lane <= held.addrs[a - 1].lane) {
          return support::Status::error(ids::kRangeLane,
                                        where + " addresses do not ascend by lane at " +
                                            std::to_string(a));
        }
        if (held.addrs[a].allocation_id >= tables.allocation_count) {
          return integrity(where + " address " + std::to_string(a) + " names allocation " +
                           std::to_string(held.addrs[a].allocation_id) +
                           ", which is not a row of the allocation table");
        }
        const support::Status address = validate_lane_address_semantics(
            tables, *launch, held.event.instruction, held.addrs[a],
            where + " address " + std::to_string(a));
        if (!address.is_ok()) {
          return address;
        }
      }
      return support::Status::ok();
    }
    case EventKind::SpinloopOperand: {
      if (held.event.spinloop_operand.warp >= request.warp_keys.size()) {
        return integrity(where + " names warp handle " +
                         std::to_string(held.event.spinloop_operand.warp) + ", which has no key");
      }
      if (held.event.spinloop_operand.static_id >= tables.instruction_count) {
        return integrity(where + " names instruction row " +
                         std::to_string(held.event.spinloop_operand.static_id) +
                         ", which is not a row of the instruction table");
      }
      const TraceEvent::LaunchBegin* launch =
          launch_of(request, launches, held.event.spinloop_operand.warp);
      if (launch == nullptr) {
        return integrity(where + " names a warp whose launch has no LaunchBegin");
      }
      const support::Status row = validate_static_row_launch(
          tables, *launch, held.event.spinloop_operand.static_id, where);
      if (!row.is_ok()) {
        return row;
      }
      for (std::size_t o = 0; o < held.operands.size(); ++o) {
        if (held.operands[o].lane > 31) {
          return support::Status::error(ids::kRangeLane,
                                        where + " operand " + std::to_string(o) + " is at lane " +
                                            std::to_string(held.operands[o].lane));
        }
        if (o > 0) {
          const LaneOperand& previous = held.operands[o - 1];
          const LaneOperand& current = held.operands[o];
          const bool ascends = current.lane > previous.lane ||
                               (current.lane == previous.lane && current.slot > previous.slot);
          if (!ascends) {
            return support::Status::error(
                ids::kRangeLane,
                where + " operands do not ascend by lane and slot at " + std::to_string(o));
          }
        }
      }
      return support::Status::ok();
    }
  }
  return integrity(where + " carries an event kind outside the stated set");
}

void write_context_select(std::vector<std::uint8_t>* out, const WarpKey& key) {
  const std::size_t payload = begin_fixed_record(out, v1::kTypeContextSelect);
  std::uint8_t* at = out->data() + payload;
  v1::store_u32(at + v1::kContextSelectLaunchSeq, key.launch_seq);
  for (std::size_t i = 0; i < 3; ++i) {
    v1::store_u32(at + v1::kContextSelectCta + 4 * i, key.cta[i]);
  }
  v1::store_u16(at + v1::kContextSelectWarpInCta, key.warp_in_cta);
}

std::uint64_t write_dynamic_section(const V1WriteRequest& request, std::vector<std::uint8_t>* out,
                                    std::uint64_t* instruction_records) {
  std::uint64_t records = 0;
  *instruction_records = 0;
  bool have_context = false;
  WarpHandle context_warp = 0;

  for (std::size_t i = 0; i < request.events.size(); ++i) {
    const V1Event& held = request.events[i];
    switch (held.event.kind) {
      case EventKind::LaunchBegin: {
        const std::size_t payload = begin_fixed_record(out, v1::kTypeLaunchBegin);
        std::uint8_t* at = out->data() + payload;
        v1::store_u32(at + v1::kLaunchBeginFunctionId, held.event.launch_begin.function_id);
        v1::store_u32(at + v1::kLaunchBeginLaunchSeq, held.event.launch_begin.launch_seq);
        for (std::size_t d = 0; d < 3; ++d) {
          v1::store_u32(at + v1::kLaunchBeginGrid + 4 * d, held.event.launch_begin.grid[d]);
          v1::store_u32(at + v1::kLaunchBeginBlock + 4 * d, held.event.launch_begin.block[d]);
        }
        v1::store_u32(at + v1::kLaunchBeginSharedBytes, held.event.launch_begin.shared_bytes);
        v1::store_u64(at + v1::kLaunchBeginStream, held.event.launch_begin.stream);
        ++records;
        break;
      }
      case EventKind::LaunchEnd: {
        const std::size_t payload = begin_fixed_record(out, v1::kTypeLaunchEnd);
        v1::store_u32(out->data() + payload + v1::kLaunchEndLaunchSeq,
                      held.event.launch_end.launch_seq);
        ++records;
        break;
      }
      case EventKind::MemcpyHtoD:
      case EventKind::MemcpyDtoH: {
        const std::uint8_t type = held.event.kind == EventKind::MemcpyHtoD ? v1::kTypeMemcpyHtoD
                                                                          : v1::kTypeMemcpyDtoH;
        const std::size_t payload = begin_fixed_record(out, type);
        std::uint8_t* at = out->data() + payload;
        v1::store_u32(at + v1::kMemcpyAllocationId, held.event.memcpy.allocation_id);
        v1::store_u64(at + v1::kMemcpyLength, held.event.memcpy.length);
        ++records;
        break;
      }
      case EventKind::Instruction: {
        if (!have_context || context_warp != held.event.instruction.warp) {
          write_context_select(out, request.warp_keys[held.event.instruction.warp]);
          ++records;
          have_context = true;
          context_warp = held.event.instruction.warp;
        }
        const std::size_t payload =
            begin_record(out, v1::kTypeInstruction,
                         v1::kInstructionRecordFixed + held.addrs.size() * v1::kAddressElementSize);
        std::uint8_t* at = out->data() + payload;
        v1::store_u32(at + v1::kInstructionRecordStaticId, held.event.instruction.static_id);
        v1::store_u32(at + v1::kInstructionRecordWarpOrdinal, held.event.instruction.warp_ordinal);
        v1::store_u64(at + v1::kInstructionRecordActiveMask, held.event.instruction.active_mask);
        v1::store_u64(at + v1::kInstructionRecordPredicateMask,
                      held.event.instruction.predicate_mask);
        v1::store_u16(at + v1::kInstructionRecordAddrCount,
                      static_cast<std::uint16_t>(held.addrs.size()));
        for (std::size_t a = 0; a < held.addrs.size(); ++a) {
          std::uint8_t* element =
              at + v1::kInstructionRecordFixed + a * v1::kAddressElementSize;
          element[v1::kAddressLane] = held.addrs[a].lane;
          v1::store_u16(element + v1::kAddressAllocationId, held.addrs[a].allocation_id);
          v1::store_u64(element + v1::kAddressOffset, held.addrs[a].offset);
        }
        ++records;
        ++*instruction_records;
        break;
      }
      case EventKind::SpinloopOperand: {
        if (!have_context || context_warp != held.event.spinloop_operand.warp) {
          write_context_select(out, request.warp_keys[held.event.spinloop_operand.warp]);
          ++records;
          have_context = true;
          context_warp = held.event.spinloop_operand.warp;
        }
        const std::size_t payload = begin_record(
            out, v1::kTypeSpinloopOperand,
            v1::kSpinloopRecordFixed + held.operands.size() * v1::kOperandElementSize);
        std::uint8_t* at = out->data() + payload;
        v1::store_u32(at + v1::kSpinloopRecordStaticId, held.event.spinloop_operand.static_id);
        v1::store_u16(at + v1::kSpinloopRecordOperandCount,
                      static_cast<std::uint16_t>(held.operands.size()));
        for (std::size_t o = 0; o < held.operands.size(); ++o) {
          std::uint8_t* element = at + v1::kSpinloopRecordFixed + o * v1::kOperandElementSize;
          element[v1::kOperandElementLane] = held.operands[o].lane;
          element[v1::kOperandElementSlot] = held.operands[o].slot;
          v1::store_u64(element + v1::kOperandElementValue, held.operands[o].value);
        }
        ++records;
        break;
      }
    }
  }
  return records;
}

}  // namespace

support::Status write_v1_container(const V1WriteRequest& request, std::vector<std::uint8_t>* out) {
  if (!v1::supported_target_id(request.target_id)) {
    return support::Status::error(
        support::diagnostic_id::kDecoderUnavailable,
        "the writer has no control decoder contract for target " +
            std::to_string(request.target_id));
  }
  const StaticTables& tables = request.statics->tables();
  for (std::size_t i = 0; i < tables.function_count; ++i) {
    if (tables.functions[i].target_id != tables.target_id) {
      return support::Status::error(
          support::diagnostic_id::kTargetMismatch,
          "v1 cannot encode function " + std::to_string(i) + " target " +
              std::to_string(tables.functions[i].target_id) +
              " in container target " + std::to_string(tables.target_id));
    }
  }
  const support::Status statics_valid =
      validate_static_tables(tables, request.statics->raw_words(), tables.target_id);
  if (!statics_valid.is_ok()) {
    return statics_valid;
  }
  LaunchMap launches;
  const support::Status launch_status = collect_launches(request, &launches);
  if (!launch_status.is_ok()) {
    return launch_status;
  }
  for (std::size_t i = 0; i < request.events.size(); ++i) {
    const support::Status status = validate_event(request, launches, i);
    if (!status.is_ok()) {
      return status;
    }
  }

  out->clear();
  out->resize(v1::kHeaderSize, 0);
  for (std::size_t i = 0; i < sizeof(v1::kMagic); ++i) {
    (*out)[v1::kHeaderMagic + i] = static_cast<std::uint8_t>(v1::kMagic[i]);
  }
  v1::store_u32(out->data() + v1::kHeaderSchemaVersion, v1::kSchemaVersion);
  v1::store_u32(out->data() + v1::kHeaderTargetId, tables.target_id);
  v1::store_u64(out->data() + v1::kHeaderProducerId, request.producer_id);
  v1::store_u64(out->data() + v1::kHeaderProducerVersion, request.producer_version);
  v1::store_u32(out->data() + v1::kHeaderFunctionCount,
                static_cast<std::uint32_t>(tables.function_count));
  v1::store_u32(out->data() + v1::kHeaderAllocationCount,
                static_cast<std::uint32_t>(tables.allocation_count));
  v1::store_u32(out->data() + v1::kHeaderInstructionCount,
                static_cast<std::uint32_t>(tables.instruction_count));
  v1::store_u32(out->data() + v1::kHeaderSpinloopRegionCount,
                static_cast<std::uint32_t>(tables.spinloop_region_count));
  v1::store_u32(out->data() + v1::kHeaderNameBlobLength,
                static_cast<std::uint32_t>(request.statics->name_blob().size()));

  write_static_section(*request.statics, out);
  const std::uint64_t static_length = out->size() - v1::kHeaderSize;
  v1::store_u64(out->data() + v1::kHeaderStaticOffset, v1::kHeaderSize);
  v1::store_u64(out->data() + v1::kHeaderStaticLength, static_length);
  v1::store_u64(out->data() + v1::kHeaderDynamicOffset, out->size());

  std::uint64_t instruction_records = 0;
  const std::uint64_t records = write_dynamic_section(request, out, &instruction_records);
  const std::uint64_t dynamic_length =
      out->size() - v1::kHeaderSize - static_length;
  v1::store_u64(out->data() + v1::kHeaderDynamicLength, dynamic_length);

  const std::size_t footer_at = out->size();
  out->resize(footer_at + v1::kFooterSize, 0);
  std::uint8_t* footer = out->data() + footer_at;
  for (std::size_t i = 0; i < sizeof(v1::kFooterMagic); ++i) {
    footer[v1::kFooterMagicOffset + i] = static_cast<std::uint8_t>(v1::kFooterMagic[i]);
  }
  v1::store_u32(footer + v1::kFooterCompletionState, v1::kCompletionComplete);
  v1::store_u64(footer + v1::kFooterRecordCount, records);
  v1::store_u64(footer + v1::kFooterInstructionRecordCount, instruction_records);
  return support::Status::ok();
}

}  // namespace trace
}  // namespace nvarchsim
