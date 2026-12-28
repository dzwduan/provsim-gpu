#include "conformance.h"

#include <cstring>

namespace nvarchsim {
namespace test {

namespace {

std::string at(const char* table, std::size_t index) {
  return std::string(table) + " row " + std::to_string(index) + " differs";
}

bool operand_equal(const trace::Operand& a, const trace::Operand& b) {
  return a.kind == b.kind && a.index == b.index && a.width_regs == b.width_regs &&
         a.value == b.value;
}

bool instruction_equal(const trace::StaticInstruction& a, const trace::StaticInstruction& b) {
  const bool scalars =
      a.function_id == b.function_id && a.pc_offset == b.pc_offset &&
      a.base_opcode == b.base_opcode && a.klass == b.klass && a.stall_count == b.stall_count &&
      a.yield_encoded == b.yield_encoded && a.write_barrier == b.write_barrier &&
      a.read_barrier == b.read_barrier && a.wait_mask == b.wait_mask &&
      a.reuse_mask == b.reuse_mask && a.depbar_barrier == b.depbar_barrier &&
      a.depbar_threshold == b.depbar_threshold && a.space == b.space && a.access == b.access &&
      a.access_width_log2 == b.access_width_log2 && a.async_group_op == b.async_group_op &&
      a.predicate_register == b.predicate_register && a.predicate_negate == b.predicate_negate &&
      a.predicate_uniform == b.predicate_uniform && a.dst_count == b.dst_count &&
      a.src_count == b.src_count && a.branch_target_pc == b.branch_target_pc &&
      a.spinloop_region == b.spinloop_region && a.spinloop_role == b.spinloop_role &&
      a.subcore_rule == b.subcore_rule;
  if (!scalars) {
    return false;
  }
  for (std::size_t i = 0; i < 2; ++i) {
    if (!operand_equal(a.dst[i], b.dst[i])) {
      return false;
    }
  }
  for (std::size_t i = 0; i < 6; ++i) {
    if (!operand_equal(a.src[i], b.src[i])) {
      return false;
    }
  }
  return true;
}

bool event_equal(const trace::TraceEvent& a, const trace::TraceEvent& b) {
  if (a.kind != b.kind) {
    return false;
  }
  switch (a.kind) {
    case trace::EventKind::LaunchBegin:
      return a.launch_begin.function_id == b.launch_begin.function_id &&
             a.launch_begin.launch_seq == b.launch_begin.launch_seq &&
             a.launch_begin.grid[0] == b.launch_begin.grid[0] &&
             a.launch_begin.grid[1] == b.launch_begin.grid[1] &&
             a.launch_begin.grid[2] == b.launch_begin.grid[2] &&
             a.launch_begin.block[0] == b.launch_begin.block[0] &&
             a.launch_begin.block[1] == b.launch_begin.block[1] &&
             a.launch_begin.block[2] == b.launch_begin.block[2] &&
             a.launch_begin.shared_bytes == b.launch_begin.shared_bytes &&
             a.launch_begin.stream == b.launch_begin.stream;
    case trace::EventKind::LaunchEnd:
      return a.launch_end.launch_seq == b.launch_end.launch_seq;
    case trace::EventKind::Instruction:
      // WarpHandle is excluded: it is reader-assigned, and the bucket the event
      // is in already carries the identity the comparison is over.
      return a.instruction.static_id == b.instruction.static_id &&
             a.instruction.warp_ordinal == b.instruction.warp_ordinal &&
             a.instruction.active_mask == b.instruction.active_mask &&
             a.instruction.predicate_mask == b.instruction.predicate_mask &&
             a.instruction.addr_count == b.instruction.addr_count;
    case trace::EventKind::SpinloopOperand:
      return a.spinloop_operand.static_id == b.spinloop_operand.static_id &&
             a.spinloop_operand.operand_count == b.spinloop_operand.operand_count;
    case trace::EventKind::MemcpyHtoD:
    case trace::EventKind::MemcpyDtoH:
      return a.memcpy.allocation_id == b.memcpy.allocation_id &&
             a.memcpy.offset == b.memcpy.offset &&
             a.memcpy.length == b.memcpy.length;
  }
  return false;
}

bool warp_event_equal(const DrainedTrace::WarpEvent& a, const DrainedTrace::WarpEvent& b) {
  if (!event_equal(a.event, b.event)) {
    return false;
  }
  if (a.addrs.size() != b.addrs.size() || a.operands.size() != b.operands.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.addrs.size(); ++i) {
    if (a.addrs[i].lane != b.addrs[i].lane || a.addrs[i].allocation_id != b.addrs[i].allocation_id ||
        a.addrs[i].offset != b.addrs[i].offset) {
      return false;
    }
  }
  for (std::size_t i = 0; i < a.operands.size(); ++i) {
    if (a.operands[i].lane != b.operands[i].lane || a.operands[i].slot != b.operands[i].slot ||
        a.operands[i].value != b.operands[i].value) {
      return false;
    }
  }
  return true;
}

}  // namespace

bool statics_equal(const trace::StaticTables& a, const trace::StaticTables& b,
                   std::string* difference) {
  if (a.function_count != b.function_count || a.allocation_count != b.allocation_count ||
      a.instruction_count != b.instruction_count ||
      a.spinloop_region_count != b.spinloop_region_count) {
    *difference = "static table row counts differ";
    return false;
  }
  for (std::size_t i = 0; i < a.function_count; ++i) {
    const trace::FunctionRow& x = a.functions[i];
    const trace::FunctionRow& y = b.functions[i];
    if (x.function_id != y.function_id || x.name != y.name || x.target_id != y.target_id ||
        x.instruction_first != y.instruction_first || x.instruction_count != y.instruction_count ||
        x.register_count != y.register_count || x.shared_bytes != y.shared_bytes) {
      *difference = at("function", i) + ": " + std::string(x.name) + " against " +
                    std::string(y.name);
      return false;
    }
  }
  for (std::size_t i = 0; i < a.allocation_count; ++i) {
    const trace::AllocationRow& x = a.allocations[i];
    const trace::AllocationRow& y = b.allocations[i];
    if (x.allocation_id != y.allocation_id || x.space != y.space ||
        x.logical_base != y.logical_base || x.length != y.length ||
        x.mapping_kind != y.mapping_kind || x.page_class != y.page_class) {
      *difference = at("allocation", i);
      return false;
    }
  }
  for (std::size_t i = 0; i < a.instruction_count; ++i) {
    if (!instruction_equal(a.instructions[i], b.instructions[i])) {
      *difference = at("instruction", i);
      return false;
    }
  }
  for (std::size_t i = 0; i < a.spinloop_region_count; ++i) {
    const trace::SpinloopRegion& x = a.spinloop_regions[i];
    const trace::SpinloopRegion& y = b.spinloop_regions[i];
    if (x.function_id != y.function_id || x.entry_pc != y.entry_pc ||
        x.exit_test_pc != y.exit_test_pc || x.back_edge_pc != y.back_edge_pc ||
        x.operand_count != y.operand_count) {
      *difference = at("spinloop region", i);
      return false;
    }
  }
  return true;
}

bool drained_equal(const DrainedTrace& a, const DrainedTrace& b, std::string* difference) {
  if (a.launches.size() != b.launches.size()) {
    *difference = "launch sequence lengths differ";
    return false;
  }
  for (std::size_t i = 0; i < a.launches.size(); ++i) {
    if (!event_equal(a.launches[i], b.launches[i])) {
      *difference = "launch event " + std::to_string(i) + " differs";
      return false;
    }
  }
  if (a.memcpys.size() != b.memcpys.size()) {
    *difference = "memcpy sequence lengths differ";
    return false;
  }
  for (std::size_t i = 0; i < a.memcpys.size(); ++i) {
    if (!event_equal(a.memcpys[i], b.memcpys[i])) {
      *difference = "memcpy event " + std::to_string(i) + " differs";
      return false;
    }
  }

  // Step 5 compares the key sets rather than the sequences, so a container that
  // emits warps in a different order passes and one that invents or loses a
  // warp does not.
  if (a.by_warp.size() != b.by_warp.size()) {
    *difference = "warp key set sizes differ";
    return false;
  }
  for (std::map<std::string, std::vector<DrainedTrace::WarpEvent> >::const_iterator it =
           a.by_warp.begin();
       it != a.by_warp.end(); ++it) {
    const std::map<std::string, std::vector<DrainedTrace::WarpEvent> >::const_iterator other =
        b.by_warp.find(it->first);
    if (other == b.by_warp.end()) {
      *difference = "warp " + it->first + " is present in one container only";
      return false;
    }
    if (it->second.size() != other->second.size()) {
      *difference = "warp " + it->first + " has " + std::to_string(it->second.size()) +
                    " events against " + std::to_string(other->second.size());
      return false;
    }
    for (std::size_t i = 0; i < it->second.size(); ++i) {
      if (!warp_event_equal(it->second[i], other->second[i])) {
        *difference = "warp " + it->first + " event " + std::to_string(i) + " differs";
        return false;
      }
    }
  }
  return true;
}

bool drain(trace::TraceReader* reader, DrainedTrace* out, std::string* failure) {
  // Each capacity is the smallest the format admits, and no smaller. A reader
  // may not split one record across two batches, so a capacity below the largest
  // record a container may carry ends the drain at NVTRC-E-LIMIT-EXCEEDED and
  // the procedure compares nothing; a capacity far above it never crosses a
  // batch boundary and the resume path goes unread. Both are what these three
  // numbers are chosen against.
  //
  // Three events, because an event slot holds any record whatever its side
  // arrays are, and a batch of three has to resume in the middle of every warp
  // run this project produces.
  //
  // 32 addresses: an Instruction record carries one address per active lane and
  // a warp has 32 lanes, which is also what trace.reader.max_addresses_per_record
  // ships as and what both readers reject a lane index above. So a batch holds
  // one full memory record and resumes, which is the boundary the side-array
  // re-indexing of spec-01 s.3.7 is crossed at.
  //
  // 192 operands: a SpinloopOperand record carries a (lane, slot, value) triple
  // per active lane per slot, v2::kOperandLanes is 32, and validate_static_tables
  // holds a region's declared operand_count at six or fewer, so 6*32 bounds the
  // record at spinloop_role 2. Role 5 is bounded lower -- one slot for a store,
  // two for an atomic, so 64 -- and is not what the capacity has to clear.
  trace::TraceEvent events[3];
  trace::LaneAddress addrs[32];
  trace::LaneOperand operands[192];

  for (;;) {
    trace::EventBatch batch;
    batch.events = events;
    batch.event_capacity = sizeof(events) / sizeof(events[0]);
    batch.event_count = 0;
    batch.addrs = addrs;
    batch.addr_capacity = sizeof(addrs) / sizeof(addrs[0]);
    batch.addr_count = 0;
    batch.operands = operands;
    batch.operand_capacity = sizeof(operands) / sizeof(operands[0]);
    batch.operand_count = 0;

    const support::Status status = reader->next(&batch);
    if (!status.is_ok()) {
      *failure = std::string(status.identifier()) + ": " + status.detail();
      return false;
    }
    if (batch.event_count == 0) {
      return true;
    }
    for (std::size_t i = 0; i < batch.event_count; ++i) {
      const trace::TraceEvent& event = batch.events[i];
      switch (event.kind) {
        case trace::EventKind::LaunchBegin:
        case trace::EventKind::LaunchEnd:
          out->launches.push_back(event);
          break;
        case trace::EventKind::MemcpyHtoD:
        case trace::EventKind::MemcpyDtoH:
          out->memcpys.push_back(event);
          break;
        case trace::EventKind::Instruction: {
          DrainedTrace::WarpEvent held;
          held.event = event;
          for (std::size_t a = 0; a < event.instruction.addr_count; ++a) {
            held.addrs.push_back(batch.addrs[event.instruction.addr_first + a]);
          }
          out->by_warp[warp_key_text(reader->warp_key(event.instruction.warp))].push_back(held);
          break;
        }
        case trace::EventKind::SpinloopOperand: {
          DrainedTrace::WarpEvent held;
          held.event = event;
          for (std::size_t a = 0; a < event.spinloop_operand.operand_count; ++a) {
            held.operands.push_back(batch.operands[event.spinloop_operand.operand_first + a]);
          }
          out->by_warp[warp_key_text(reader->warp_key(event.spinloop_operand.warp))].push_back(
              held);
          break;
        }
      }
    }
  }
}

}  // namespace test
}  // namespace nvarchsim
