#include "trace/v2_writer.h"

#include <algorithm>
#include <map>
#include <string>

#include "support/diagnostic.h"
#include "trace/semantic_validation.h"
#include "trace/v1_layout.h"
#include "trace/v2/stage.h"
#include "trace/v2_layout.h"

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

std::string event_reference(std::size_t index) { return "event " + std::to_string(index); }

typedef std::map<std::uint32_t, TraceEvent::LaunchBegin> LaunchMap;

support::Status collect_launches(const V2WriteRequest& request, LaunchMap* out) {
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

const TraceEvent::LaunchBegin* launch_of(const V2WriteRequest& request,
                                        const LaunchMap& launches,
                                        WarpHandle warp) {
  if (warp >= request.warp_keys.size()) {
    return nullptr;
  }
  const LaunchMap::const_iterator found =
      launches.find(request.warp_keys[warp].launch_seq);
  return found == launches.end() ? nullptr : &found->second;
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

std::size_t begin_record(std::vector<std::uint8_t>* out, std::uint8_t type,
                         std::size_t payload_length) {
  std::uint8_t length_class = 0;
  v2::class_of_type(type, &length_class);
  out->push_back(type);
  out->push_back(length_class);
  const std::size_t payload = out->size();
  out->resize(payload + payload_length, 0);
  return payload;
}

std::size_t begin_fixed_record(std::vector<std::uint8_t>* out, std::uint8_t type) {
  std::uint8_t length_class = 0;
  v2::class_of_type(type, &length_class);
  std::size_t payload_length = 0;
  v1::fixed_payload_length(length_class, &payload_length);
  return begin_record(out, type, payload_length);
}

void write_operand_slot(std::uint8_t* at, const Operand& operand) {
  at[v1::kOperandKind] = static_cast<std::uint8_t>(operand.kind);
  at[v1::kOperandIndex] = operand.index;
  at[v1::kOperandWidthRegs] = operand.width_regs;
  at[v1::kOperandReserved] = 0;
  v1::store_u64(at + v1::kOperandValue, static_cast<std::uint64_t>(operand.value));
}

// The v1 static geometry, with v2's two allocation-metadata bytes filled in.
// Every other static byte is what the v1 writer emits. The decoded fields,
// rather than byte identity, are what the conformance procedure compares.
void write_static_section(const StaticTableStorage& statics,
                          bool write_function_targets,
                          std::vector<std::uint8_t>* out) {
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
    if (write_function_targets) {
      v1::store_u32(row_bytes + v2::kFunctionTargetId, row.target_id);
    }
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
    row_bytes[v2::kAllocationMappingKind] = static_cast<std::uint8_t>(row.mapping_kind);
    row_bytes[v2::kAllocationPageClass] = static_cast<std::uint8_t>(row.page_class);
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
      write_operand_slot(row_bytes + v1::kInstructionOperands + s * v1::kOperandSlotSize,
                         row.dst[s]);
    }
    for (std::size_t s = 0; s < 6; ++s) {
      write_operand_slot(row_bytes + v1::kInstructionOperands + (2 + s) * v1::kOperandSlotSize,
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

// Everything about an event the v2 reader would reject. The v1 rules, plus the
// operand rules DR-0016 states and v1 has no legal record to state them about.
support::Status validate_event(const V2WriteRequest& request,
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
      const std::uint32_t static_id = held.event.spinloop_operand.static_id;
      if (static_id >= tables.instruction_count) {
        return integrity(where + " names instruction row " + std::to_string(static_id) +
                         ", which is not a row of the instruction table");
      }
      const TraceEvent::LaunchBegin* launch =
          launch_of(request, launches, held.event.spinloop_operand.warp);
      if (launch == nullptr) {
        return integrity(where + " names a warp whose launch has no LaunchBegin");
      }
      const support::Status row =
          validate_static_row_launch(tables, *launch, static_id, where);
      if (!row.is_ok()) {
        return row;
      }
      std::uint64_t slot_bound = 0;
      std::string why_not;
      if (!v2::operand_bound_of_row(tables, tables.instructions[static_id], &slot_bound,
                                    &why_not)) {
        return integrity(where + " carries operand values for instruction row " +
                         std::to_string(static_id) + ", which " + why_not);
      }
      if (held.operands.size() > v2::operand_record_bound(slot_bound)) {
        return reserved(where + " carries " + std::to_string(held.operands.size()) +
                        " operand values and its role allows " + std::to_string(slot_bound) +
                        " per lane over " + std::to_string(v2::kOperandLanes) + " lanes");
      }
      for (std::size_t o = 0; o < held.operands.size(); ++o) {
        if (held.operands[o].lane > 31) {
          return support::Status::error(ids::kRangeLane,
                                        where + " operand " + std::to_string(o) + " is at lane " +
                                            std::to_string(held.operands[o].lane));
        }
        if (held.operands[o].slot >= slot_bound) {
          return reserved(where + " operand " + std::to_string(o) + " is at slot " +
                          std::to_string(held.operands[o].slot) +
                          " and its role allows slots below " + std::to_string(slot_bound));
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

void write_instruction(std::vector<std::uint8_t>* out, const V1Event& held) {
  const std::size_t payload =
      begin_record(out, v1::kTypeInstruction,
                   v1::kInstructionRecordFixed + held.addrs.size() * v1::kAddressElementSize);
  std::uint8_t* at = out->data() + payload;
  v1::store_u32(at + v1::kInstructionRecordStaticId, held.event.instruction.static_id);
  v1::store_u32(at + v1::kInstructionRecordWarpOrdinal, held.event.instruction.warp_ordinal);
  v1::store_u64(at + v1::kInstructionRecordActiveMask, held.event.instruction.active_mask);
  v1::store_u64(at + v1::kInstructionRecordPredicateMask, held.event.instruction.predicate_mask);
  v1::store_u16(at + v1::kInstructionRecordAddrCount,
                static_cast<std::uint16_t>(held.addrs.size()));
  for (std::size_t a = 0; a < held.addrs.size(); ++a) {
    std::uint8_t* element = at + v1::kInstructionRecordFixed + a * v1::kAddressElementSize;
    element[v1::kAddressLane] = held.addrs[a].lane;
    v1::store_u16(element + v1::kAddressAllocationId, held.addrs[a].allocation_id);
    v1::store_u64(element + v1::kAddressOffset, held.addrs[a].offset);
  }
}

void write_spinloop_operand(std::vector<std::uint8_t>* out, const V1Event& held) {
  const std::size_t payload =
      begin_record(out, v1::kTypeSpinloopOperand,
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
}

// One warp's records, in the order the request gave them, and where they landed.
struct WarpRun {
  WarpHandle handle;
  std::vector<std::size_t> events;  // indices into request.events
  std::uint64_t block_offset;
  std::uint64_t stream_offset;
  std::uint32_t stream_bytes;
};

}  // namespace

support::Status load_v2_write_options(const support::ConfigTree& config, V2StageSelection* stages,
                                      std::uint32_t* warps_per_block) {
  struct Binding {
    const char* key;
    std::uint8_t* field;
    std::uint8_t highest;  // the largest selection this build implements
  };
  const Binding bindings[] = {
      {"trace.v2.stage.substream_decomposition", &stages->substream_decomposition,
       v2::kDecomposeFour},
      {"trace.v2.stage.substream_transformation", &stages->substream_transformation,
       v2::kTransformAll},
      {"trace.v2.stage.generic_compressor", &stages->generic_compressor, v2::kCompressorZstd},
      {"trace.v2.stage.block_index", &stages->block_index, v2::kBlockIndexSorted},
  };
  for (std::size_t i = 0; i < sizeof(bindings) / sizeof(bindings[0]); ++i) {
    std::uint64_t value = 0;
    const support::Status status = config.get_u64(bindings[i].key, &value);
    if (!status.is_ok()) {
      return status;
    }
    if (value > bindings[i].highest) {
      return support::Status::error(
          ids::kConfigTypeMismatch,
          std::string(bindings[i].key) + " selects stage implementation " + std::to_string(value) +
              ", and this build implements up to " + std::to_string(bindings[i].highest) +
              "; the stated set of each stage is in src/trace/v2/stage.h");
    }
    *bindings[i].field = static_cast<std::uint8_t>(value);
  }

  std::uint64_t warps = 0;
  const support::Status status = config.get_u64("trace.v2.writer.warps_per_block", &warps);
  if (!status.is_ok()) {
    return status;
  }
  if (warps == 0 || warps > 0xFFFFFFFFull) {
    return support::Status::error(ids::kConfigTypeMismatch,
                                  "trace.v2.writer.warps_per_block is " + std::to_string(warps) +
                                      ", and a block holds at least one warp run");
  }
  *warps_per_block = static_cast<std::uint32_t>(warps);
  return support::Status::ok();
}

support::Status write_v2_container(const V2WriteRequest& request, std::vector<std::uint8_t>* out) {
  if (!v1::supported_target_id(request.target_id)) {
    return support::Status::error(
        support::diagnostic_id::kDecoderUnavailable,
        "the writer has no control decoder contract for target " +
            std::to_string(request.target_id));
  }
  const support::Status admitted = v2::validate_stage_selection(request.stages);
  if (!admitted.is_ok()) {
    return admitted;
  }
  const bool indexed = request.stages.block_index != v2::kStageNull;
  // warps_per_block cuts the blocks the index names and, when a byte-changing
  // stage is selected, the frames that stage is applied to. Either consumer
  // needs it to be at least one.
  if ((indexed || v2::stages_change_bytes(request.stages)) && request.warps_per_block == 0) {
    return integrity("the block index or a byte-changing stage is selected and warps_per_block is "
                     "zero, so no block could hold a warp run");
  }

  const StaticTables& tables = request.statics->tables();
  bool mixed_function_targets = false;
  for (std::size_t i = 0; i < tables.function_count; ++i) {
    mixed_function_targets =
        mixed_function_targets ||
        tables.functions[i].target_id != tables.target_id;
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
  bool has_memcpy_offset = false;
  for (std::size_t i = 0; i < request.events.size(); ++i) {
    const TraceEvent& event = request.events[i].event;
    if ((event.kind == EventKind::MemcpyHtoD ||
         event.kind == EventKind::MemcpyDtoH) &&
        event.memcpy.offset != 0) {
      has_memcpy_offset = true;
      break;
    }
  }

  // Group by warp, then order the groups by key. Canonical order rather than
  // first-appearance order, so that two producers of one run that observed the
  // warps in different orders write the same container -- the same property
  // DR-0011 requires of the static tables, applied to the one part of the
  // dynamic section v2 is free to order.
  std::vector<std::vector<std::size_t> > by_warp(request.warp_keys.size());
  for (std::size_t i = 0; i < request.events.size(); ++i) {
    const V1Event& held = request.events[i];
    if (held.event.kind == EventKind::Instruction) {
      by_warp[held.event.instruction.warp].push_back(i);
    } else if (held.event.kind == EventKind::SpinloopOperand) {
      by_warp[held.event.spinloop_operand.warp].push_back(i);
    }
  }
  std::vector<WarpRun> runs;
  for (std::size_t handle = 0; handle < request.warp_keys.size(); ++handle) {
    if (by_warp[handle].empty()) {
      continue;
    }
    WarpRun run;
    run.handle = static_cast<WarpHandle>(handle);
    run.events = by_warp[handle];
    run.block_offset = 0;
    run.stream_offset = 0;
    run.stream_bytes = 0;
    runs.push_back(run);
  }
  const std::vector<WarpKey>& keys = request.warp_keys;
  std::stable_sort(runs.begin(), runs.end(), [&keys](const WarpRun& a, const WarpRun& b) {
    return warp_key_less(keys[a.handle], keys[b.handle]);
  });
  for (std::size_t i = 1; i < runs.size(); ++i) {
    if (warp_key_same(keys[runs[i - 1].handle], keys[runs[i].handle])) {
      return integrity("warp handles " + std::to_string(runs[i - 1].handle) + " and " +
                       std::to_string(runs[i].handle) +
                       " carry the same key, so one warp would have two runs");
    }
  }

  out->clear();
  out->resize(v1::kHeaderSize, 0);
  for (std::size_t i = 0; i < sizeof(v1::kMagic); ++i) {
    (*out)[v1::kHeaderMagic + i] = static_cast<std::uint8_t>(v1::kMagic[i]);
  }
  const std::uint32_t schema_version =
      mixed_function_targets
          ? v2::kFunctionTargetSchemaVersion
          : has_memcpy_offset ? v2::kMemcpyOffsetSchemaVersion
                              : v2::kSchemaVersion;
  v1::store_u32(out->data() + v1::kHeaderSchemaVersion, schema_version);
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
  // The canonical image's selection, which is three nulls whatever the request
  // asked for. What is built below is the null-stage image of src/trace/v2/
  // stage.h; the three byte-changing stages are applied to it afterwards and
  // stage_forward is what writes their selections into these three bytes.
  (*out)[v2::kHeaderStageFirst + 0] = v2::kStageNull;
  (*out)[v2::kHeaderStageFirst + 1] = v2::kStageNull;
  (*out)[v2::kHeaderStageFirst + 2] = v2::kStageNull;
  (*out)[v2::kHeaderStageFirst + 3] = request.stages.block_index;

  write_static_section(*request.statics, mixed_function_targets, out);
  const std::uint64_t static_length = out->size() - v1::kHeaderSize;
  v1::store_u64(out->data() + v1::kHeaderStaticOffset, v1::kHeaderSize);
  v1::store_u64(out->data() + v1::kHeaderStaticLength, static_length);
  const std::size_t dynamic_offset = out->size();
  v1::store_u64(out->data() + v1::kHeaderDynamicOffset, dynamic_offset);

  std::uint64_t records = 0;
  std::uint64_t instruction_records = 0;

  // The prologue: everything that belongs to no warp, in stream order. Steps 3
  // and 4 of the s.7.5 conformance procedure compare launches and memcpys
  // elementwise in order, so their order among themselves is preserved and
  // nothing else about their position is.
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
        const bool to_device = held.event.kind == EventKind::MemcpyHtoD;
        const bool has_offset = held.event.memcpy.offset != 0;
        const std::uint8_t type =
            has_offset ? (to_device ? v2::kTypeMemcpyHtoDWithOffset
                                    : v2::kTypeMemcpyDtoHWithOffset)
                       : (to_device ? v1::kTypeMemcpyHtoD
                                    : v1::kTypeMemcpyDtoH);
        const std::size_t payload = begin_fixed_record(out, type);
        std::uint8_t* at = out->data() + payload;
        if (has_offset) {
          v1::store_u32(at + v2::kMemcpyWithOffsetAllocationId,
                        held.event.memcpy.allocation_id);
          v1::store_u64(at + v2::kMemcpyWithOffsetOffset,
                        held.event.memcpy.offset);
          v1::store_u64(at + v2::kMemcpyWithOffsetLength,
                        held.event.memcpy.length);
        } else {
          v1::store_u32(at + v1::kMemcpyAllocationId,
                        held.event.memcpy.allocation_id);
          v1::store_u64(at + v1::kMemcpyLength, held.event.memcpy.length);
        }
        ++records;
        break;
      }
      case EventKind::Instruction:
      case EventKind::SpinloopOperand:
        break;
    }
  }
  const std::uint64_t prologue_length = out->size() - dynamic_offset;

  // The warp runs. With the index selected they are packed into blocks, each
  // block beginning with a 32-byte header and each run beginning with the
  // ContextSelect record that names its warp. With the index null the same runs
  // are written with no block header between them.
  std::uint32_t block_count = 0;
  const auto write_run = [&](WarpRun& run, std::uint64_t block_offset) -> std::uint32_t {
    run.block_offset = block_offset;
    run.stream_offset = out->size();
    write_context_select(out, request.warp_keys[run.handle]);
    ++records;
    std::uint32_t written = 1;
    for (std::size_t e = 0; e < run.events.size(); ++e) {
      const V1Event& held = request.events[run.events[e]];
      if (held.event.kind == EventKind::Instruction) {
        write_instruction(out, held);
        ++instruction_records;
      } else {
        write_spinloop_operand(out, held);
      }
      ++records;
      ++written;
    }
    run.stream_bytes = static_cast<std::uint32_t>(out->size() - run.stream_offset);
    return written;
  };

  if (!indexed) {
    for (std::size_t r = 0; r < runs.size(); ++r) {
      write_run(runs[r], 0);
    }
  } else {
    std::size_t first_run_of_block = 0;
    while (first_run_of_block < runs.size()) {
      const std::size_t block_at = out->size();
      out->resize(block_at + v2::kBlockHeaderSize, 0);
      const std::size_t last_run_of_block =
          std::min(runs.size(), first_run_of_block + request.warps_per_block);
      std::uint32_t block_records = 0;
      for (std::size_t r = first_run_of_block; r < last_run_of_block; ++r) {
        block_records += write_run(runs[r], block_at);
      }
      const std::uint32_t block_bytes = static_cast<std::uint32_t>(out->size() - block_at);
      std::uint8_t* header = out->data() + block_at;
      v1::store_u32(header + v2::kBlockBytes, block_bytes);
      v1::store_u32(header + v2::kBlockWarpCount,
                    static_cast<std::uint32_t>(last_run_of_block - first_run_of_block));
      v1::store_u32(header + v2::kBlockRecordCount, block_records);
      v1::store_u16(header + v2::kBlockSubstreamCount, 1);
      v1::store_u32(header + v2::kBlockSubstreamLength,
                    block_bytes - static_cast<std::uint32_t>(v2::kBlockHeaderSize));
      ++block_count;
      first_run_of_block = last_run_of_block;
    }
  }

  const std::uint64_t dynamic_length = out->size() - dynamic_offset;
  v1::store_u64(out->data() + v1::kHeaderDynamicLength, dynamic_length);
  v1::store_u64(out->data() + v2::kHeaderPrologueLength, indexed ? prologue_length : 0);
  v1::store_u32(out->data() + v2::kHeaderBlockCount, block_count);

  if (indexed) {
    const std::size_t index_at = out->size();
    for (std::size_t r = 0; r < runs.size(); ++r) {
      const WarpRun& run = runs[r];
      const WarpKey& key = request.warp_keys[run.handle];
      const std::size_t at = out->size();
      out->resize(at + v2::kIndexEntrySize, 0);
      std::uint8_t* entry = out->data() + at;
      v1::store_u32(entry + v2::kIndexLaunchSeq, key.launch_seq);
      for (std::size_t i = 0; i < 3; ++i) {
        v1::store_u32(entry + v2::kIndexCta + 4 * i, key.cta[i]);
      }
      v1::store_u16(entry + v2::kIndexWarpInCta, key.warp_in_cta);
      v1::store_u32(entry + v2::kIndexStreamBytes, run.stream_bytes);
      v1::store_u64(entry + v2::kIndexBlockOffset, run.block_offset);
      v1::store_u64(entry + v2::kIndexStreamOffset, run.stream_offset);
    }
    v1::store_u32(out->data() + v2::kHeaderIndexEntryCount,
                  static_cast<std::uint32_t>(runs.size()));
    v1::store_u64(out->data() + v2::kHeaderIndexOffset, index_at);
    v1::store_u64(out->data() + v2::kHeaderIndexLength, out->size() - index_at);
  }

  const std::size_t footer_at = out->size();
  out->resize(footer_at + v1::kFooterSize, 0);
  std::uint8_t* footer = out->data() + footer_at;
  for (std::size_t i = 0; i < sizeof(v1::kFooterMagic); ++i) {
    footer[v1::kFooterMagicOffset + i] = static_cast<std::uint8_t>(v1::kFooterMagic[i]);
  }
  v1::store_u32(footer + v1::kFooterCompletionState, v1::kCompletionComplete);
  v1::store_u64(footer + v1::kFooterRecordCount, records);
  v1::store_u64(footer + v1::kFooterInstructionRecordCount, instruction_records);

  if (!v2::stages_change_bytes(request.stages)) {
    return support::Status::ok();
  }
  std::vector<std::uint8_t> stored;
  const support::Status forward =
      v2::stage_forward(*out, request.stages, request.warps_per_block, &stored, nullptr);
  if (!forward.is_ok()) {
    return forward;
  }
  out->swap(stored);
  return support::Status::ok();
}

}  // namespace trace
}  // namespace nvarchsim
