#include "tracer/host/encoder.h"

#include <algorithm>
#include <limits>
#include <map>
#include <numeric>

#include "support/diagnostic.h"
#include "trace/semantic_validation.h"
#include "trace/static_tables.h"
#include "trace/v1_writer.h"
#include "trace/v2_writer.h"
#include "tracer/host/cubin_target.h"
#include "tracer/host/spool_file.h"
#include "tracer/host/spool_record.h"

namespace nvarchsim {
namespace tracer {

namespace {

support::Status integrity(const std::string& detail) {
  return support::Status::error(support::diagnostic_id::kIntegrity, detail);
}

support::Status limit_exceeded(const std::string& detail) {
  return support::Status::error(support::diagnostic_id::kLimitExceeded, detail);
}

support::Status fidelity_unavailable(const std::string& detail) {
  return support::Status::error(support::diagnostic_id::kFidelityUnavailable,
                                detail);
}

int population_count(std::uint32_t mask) {
  int count = 0;
  while (mask != 0) {
    mask &= mask - 1;
    ++count;
  }
  return count;
}

// One spool record after it has been read and bounds-checked, with its address
// payload moved into a single arena. Holding the whole spool is what lets the
// event stream be emitted in warp order rather than arrival order, and it is
// the encode stage's memory bound: twenty bytes plus eight per address per
// record. write_v1_container holds the whole event list as well, so this is not
// the binding term.
struct HeldRecord {
  SpoolRecord head;
  std::uint32_t addr_first;  // index into the address arena
  // Discovery-order slot while the spool is read, then the canonical handle
  // after the keys are ordered.
  std::uint32_t warp;
};

struct SlotKey {
  std::uint32_t launch_seq;
  std::uint32_t warp_slot;
};

bool slot_before(const SlotKey& a, const SlotKey& b) {
  if (a.launch_seq != b.launch_seq) {
    return a.launch_seq < b.launch_seq;
  }
  return a.warp_slot < b.warp_slot;
}

struct SlotBefore {
  bool operator()(const SlotKey& a, const SlotKey& b) const { return slot_before(a, b); }
};

// The order the v1 reader assigns warp handles in. Restated here rather than
// shared because it is the reader's private helper; the two must agree, and
// what makes them agree is that both are the lexicographic order of the key
// spec-01 s.3.6 states.
bool warp_key_before(const trace::WarpKey& a, const trace::WarpKey& b) {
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

std::string describe(const trace::WarpKey& key) {
  return "launch " + std::to_string(key.launch_seq) + " cta (" + std::to_string(key.cta[0]) + "," +
         std::to_string(key.cta[1]) + "," + std::to_string(key.cta[2]) + ") warp " +
         std::to_string(key.warp_in_cta);
}

// The canonical identifier of a function the producer named by handle. The
// built table is the authority: it is sorted by name and SASS target, so both
// parts of that key are searched rather than re-derived from builder order.
bool find_function_id(const trace::StaticTables& tables, const std::string& name,
                      std::uint32_t target_id, std::uint32_t* out) {
  for (std::size_t i = 0; i < tables.function_count; ++i) {
    const trace::FunctionRow& row = tables.functions[i];
    if (row.name == name && row.target_id == target_id) {
      *out = row.function_id;
      return true;
    }
  }
  return false;
}

bool find_static_id(const trace::StaticTables& tables, std::uint32_t function_id,
                    std::uint32_t pc_offset, std::uint32_t* out) {
  const trace::StaticInstruction* first = tables.instructions;
  const trace::StaticInstruction* last = tables.instructions + tables.instruction_count;
  const trace::StaticInstruction* at =
      std::lower_bound(first, last, std::make_pair(function_id, pc_offset),
                       [](const trace::StaticInstruction& row,
                          const std::pair<std::uint32_t, std::uint32_t>& probe) {
                         if (row.function_id != probe.first) {
                           return row.function_id < probe.first;
                         }
                         return row.pc_offset < probe.second;
                       });
  if (at == last || at->function_id != function_id || at->pc_offset != pc_offset) {
    return false;
  }
  *out = static_cast<std::uint32_t>(at - first);
  return true;
}

support::Status validate_capture_launch(const CaptureLaunch& launch,
                                        std::size_t index) {
  trace::TraceEvent::LaunchBegin semantic;
  semantic.function_id = 0;
  semantic.launch_seq = static_cast<std::uint32_t>(index);
  for (std::size_t dimension = 0; dimension < 3; ++dimension) {
    semantic.grid[dimension] = launch.grid[dimension];
    semantic.block[dimension] = launch.block[dimension];
  }
  semantic.shared_bytes = launch.shared_bytes;
  semantic.stream = launch.stream;
  trace::LaunchGeometry geometry;
  const std::string where = "captured launch " + std::to_string(index);
  const support::Status valid =
      trace::validate_launch_geometry(semantic, where, &geometry);
  if (!valid.is_ok()) {
    return valid;
  }
  if (launch.warps_per_cta != geometry.warps_per_cta) {
    return integrity(where + " states " + std::to_string(launch.warps_per_cta) +
                     " warps per CTA and its block dimensions require " +
                     std::to_string(geometry.warps_per_cta));
  }
  const std::uint64_t warp_slots =
      static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) + 1u;
  if (geometry.cta_count > warp_slots / geometry.warps_per_cta) {
    return limit_exceeded(where + " needs more warp slots than the 32-bit spool field can name");
  }
  return support::Status::ok();
}

}  // namespace

std::uint32_t warp_slot_of_key(const CaptureLaunch& launch, const std::uint32_t cta[3],
                               std::uint32_t warp_in_cta) {
  const std::uint64_t cta_linear =
      (static_cast<std::uint64_t>(cta[2]) * launch.grid[1] + cta[1]) *
          launch.grid[0] +
      cta[0];
  return static_cast<std::uint32_t>(cta_linear * launch.warps_per_cta +
                                    warp_in_cta);
}

bool warp_key_of_slot(const CaptureLaunch& launch, std::uint32_t launch_seq,
                      std::uint32_t warp_slot, trace::WarpKey* out) {
  if (launch.warps_per_cta == 0 || launch.grid[0] == 0 || launch.grid[1] == 0 ||
      launch.grid[2] == 0) {
    return false;
  }
  const std::uint64_t ctas = static_cast<std::uint64_t>(launch.grid[0]) * launch.grid[1] *
                             launch.grid[2];
  const std::uint32_t warp_in_cta = warp_slot % launch.warps_per_cta;
  const std::uint64_t cta_linear = warp_slot / launch.warps_per_cta;
  if (cta_linear >= ctas) {
    return false;
  }
  out->launch_seq = launch_seq;
  out->cta[0] = static_cast<std::uint32_t>(cta_linear % launch.grid[0]);
  out->cta[1] = static_cast<std::uint32_t>(
      (cta_linear / launch.grid[0]) % launch.grid[1]);
  const std::uint64_t grid_xy =
      static_cast<std::uint64_t>(launch.grid[0]) * launch.grid[1];
  out->cta[2] = static_cast<std::uint32_t>(cta_linear / grid_xy);
  out->warp_in_cta = static_cast<std::uint16_t>(warp_in_cta);
  return true;
}

support::Status encode_containers(const CaptureProgram& program, const EncodeOptions& options,
                                  std::vector<std::vector<std::uint8_t> >* out,
                                  EncodeReport* report,
                                  std::vector<trace::V1Event>* spinloop_operands) {
  out->clear();
  if (spinloop_operands != nullptr) {
    spinloop_operands->clear();
  }
  if (options.outputs.empty()) {
    return support::Status::error(support::diagnostic_id::kConfigTypeMismatch,
                                  "this run asks for no container, and a run that reads a spool "
                                  "and writes nothing has produced no artefact to read back");
  }
  for (std::size_t o = 0; o < options.outputs.size(); ++o) {
    const std::uint32_t version = options.outputs[o].container_version;
    if (version != 1 && version != 2) {
      return support::Status::error(support::diagnostic_id::kConfigTypeMismatch,
                                    "this run asks for container version " +
                                        std::to_string(version) +
                                        " and spec-01 states two encodings, 1 and 2");
    }
  }
  EncodeReport counted;
  counted.spool_bytes = 0;
  counted.block_entry_records = 0;
  counted.predicate_records = 0;
  counted.memory_records = 0;
  counted.instruction_events = 0;
  counted.lane_addresses = 0;
  counted.memcpy_events = program.memcpys.size();
  counted.unmapped_lane_addresses = 0;
  counted.unmapped_memcpys = 0;
  counted.zero_unmapped_lane_addresses = 0;
  counted.has_first_unmapped_lane_address = false;
  counted.first_unmapped_lane_address = 0;
  counted.first_unmapped_launch = 0;
  counted.first_unmapped_static_id = 0;
  counted.first_unmapped_capture_instruction = 0;
  counted.first_unmapped_space = trace::MemorySpace::None;
  counted.warp_count = 0;
  counted.declared_regions = 0;
  counted.declined_empty_release_set = 0;
  counted.declined_address_overflow = 0;
  counted.region_events = 0;
  counted.operand_records = 0;
  counted.operand_events = 0;
  counted.discarded_operand_records = 0;

  // spec-02 s.10: the target comes from the module's EF_CUDA_SM and a target
  // without a control decoder stops the run here. The selected container id is
  // carried through both writers rather than inferred from the device.
  std::uint32_t target_id = 0;
  const support::Status target = container_target_id(options.sm_version, &target_id);
  if (!target.is_ok()) {
    return target;
  }

  for (std::size_t launch = 0; launch < program.launches.size(); ++launch) {
    const support::Status valid_launch =
        validate_capture_launch(program.launches[launch], launch);
    if (!valid_launch.is_ok()) {
      return valid_launch;
    }
  }

  const AllocationLayout layout = assign_allocation_layout(program.allocations);
  if (layout.rows.size() > 0xFFFFu) {
    return limit_exceeded(
        "this run observed " + std::to_string(layout.rows.size()) +
        " allocations and a v1 address element names one in sixteen bits (spec-01 s.4.4)");
  }

  std::vector<trace::MemorySpace> resolved_generic_space(
      program.instructions.size(), trace::MemorySpace::None);

  // The spool, read once into memory and bounds-checked as it is read. Every
  // check below is a statement about the record, so a failure names the record
  // and what was wrong with it rather than failing later at the writer.
  std::vector<HeldRecord> records;
  std::vector<std::uint64_t> arena;
  std::vector<SlotKey> slots;
  std::map<SlotKey, std::uint32_t, SlotBefore> slot_index;
  {
    SpoolReader reader;
    const support::Status opened = reader.open(options.spool_path);
    if (!opened.is_ok()) {
      return opened;
    }
    for (;;) {
      bool have = false;
      SpoolRecord head;
      const std::uint64_t* addrs = nullptr;
      const support::Status read = reader.next(&have, &head, &addrs);
      if (!read.is_ok()) {
        return read;
      }
      if (!have) {
        break;
      }
      counted.spool_bytes += sizeof(SpoolRecord) + head.addr_count * sizeof(std::uint64_t);
      if (head.kind == kSpoolFlush) {
        continue;
      }
      const std::string where = "spool record " + std::to_string(records.size());
      if (head.launch_seq >= program.launches.size()) {
        return integrity(where + " names launch " + std::to_string(head.launch_seq) +
                         " and this run made " + std::to_string(program.launches.size()));
      }
      const CaptureLaunch& launch = program.launches[head.launch_seq];
      switch (head.kind) {
        case kSpoolBlockEntry:
          if (head.subject >= program.blocks.size()) {
            return integrity(where + " enters block " + std::to_string(head.subject) +
                             ", which this run did not instrument");
          }
          if (program.blocks[head.subject].function != launch.function) {
            return integrity(where + " enters a block of function " +
                             program.functions[program.blocks[head.subject].function].name +
                             " inside a launch of " + program.functions[launch.function].name);
          }
          if (head.mask == 0) {
            return integrity(where + " enters a block with no active lane");
          }
          ++counted.block_entry_records;
          break;
        case kSpoolPredicate:
        case kSpoolMemory:
        case kSpoolOperand:
          if (head.subject >= program.instructions.size()) {
            return integrity(where + " names instruction " + std::to_string(head.subject) +
                             ", which this run did not instrument");
          }
          if (head.kind == kSpoolPredicate) {
            ++counted.predicate_records;
            break;
          }
          // A memory record carries one address per executing lane and an
          // operand record one value per executing lane, so both are checked
          // against the mask they arrived with rather than trusted.
          if (head.addr_count != population_count(head.mask)) {
            return integrity(where + " carries " + std::to_string(head.addr_count) +
                             (head.kind == kSpoolMemory ? " addresses for " : " values for ") +
                             std::to_string(population_count(head.mask)) + " executing lanes");
          }
          if (head.kind == kSpoolMemory) {
            const trace::MemorySpace static_space =
                program.instructions[head.subject].row.space;
            if (head.mask != 0) {
              if (head.reserved == kSpoolMixedMemorySpace) {
                return fidelity_unavailable(
                    where + " executes one generic memory instruction across "
                            "more than one CUDA address space");
              }
              if (static_space == trace::MemorySpace::Generic) {
                const trace::MemorySpace dynamic_space =
                    static_cast<trace::MemorySpace>(head.reserved);
                if (dynamic_space != trace::MemorySpace::Global &&
                    dynamic_space != trace::MemorySpace::Shared &&
                    dynamic_space != trace::MemorySpace::Local) {
                  return fidelity_unavailable(
                      where + " could not resolve its generic address to "
                              "global, shared or local memory");
                }
                trace::MemorySpace& resolved =
                    resolved_generic_space[head.subject];
                if (resolved == trace::MemorySpace::None) {
                  resolved = dynamic_space;
                } else if (resolved != dynamic_space) {
                  return fidelity_unavailable(
                      "instruction " + std::to_string(head.subject) +
                      " resolves to more than one CUDA address space across "
                      "this trace");
                }
              } else if (head.reserved != 0 &&
                         head.reserved !=
                             static_cast<std::uint16_t>(static_space)) {
                return integrity(
                    where + " reports dynamic memory space " +
                    std::to_string(head.reserved) + " for static space " +
                    std::to_string(static_cast<unsigned>(static_space)));
              }
            }
            ++counted.memory_records;
          } else {
            ++counted.operand_records;
          }
          break;
        default:
          return integrity(where + " has kind " + std::to_string(head.kind) +
                           ", which is not one this tool pushes");
      }

      HeldRecord held;
      held.head = head;
      held.addr_first = static_cast<std::uint32_t>(arena.size());
      SlotKey slot;
      slot.launch_seq = head.launch_seq;
      slot.warp_slot = head.warp_slot;
      const std::uint32_t discovered = static_cast<std::uint32_t>(slots.size());
      const std::pair<std::map<SlotKey, std::uint32_t, SlotBefore>::iterator, bool> inserted =
          slot_index.insert(std::make_pair(slot, discovered));
      held.warp = inserted.first->second;
      if (inserted.second) {
        slots.push_back(slot);
      }
      for (unsigned a = 0; a < head.addr_count; ++a) {
        arena.push_back(addrs[a]);
      }
      records.push_back(held);
    }
    const support::Status closed = reader.close();
    if (!closed.is_ok()) {
      return closed;
    }
  }

  std::vector<trace::MemorySpace> effective_space(
      program.instructions.size(), trace::MemorySpace::None);
  for (std::size_t i = 0; i < program.instructions.size(); ++i) {
    effective_space[i] = program.instructions[i].row.space;
    if (effective_space[i] != trace::MemorySpace::Generic ||
        resolved_generic_space[i] == trace::MemorySpace::None) {
      continue;
    }
    if (resolved_generic_space[i] == trace::MemorySpace::Local) {
      return fidelity_unavailable(
          "instruction " + std::to_string(i) +
          " resolves a generic address to local memory, whose per-thread "
          "namespace the trace schema does not encode");
    }
    effective_space[i] = resolved_generic_space[i];
  }

  // The dynamic half of spec-02 section 7, over the addresses the run produced.
  // Two passes over the same records: a release candidate's membership is a
  // statement about the complete poll set, and no partial set can decide it.
  SpinloopNarrowing narrowed;
  // Whether an instruction's operand records reach the container, flattened out
  // of the narrowing so that the walk below reads a vector rather than keeping
  // the narrowing alive for one predicate.
  std::vector<std::uint8_t> retained(program.instructions.size(), 0);
  {
    ReleaseNarrowing narrowing(program, options.spinloop);
    for (std::size_t i = 0; i < records.size(); ++i) {
      if (records[i].head.kind != kSpoolMemory) {
        continue;
      }
      narrowing.observe_poll(records[i].head.subject, arena.data() + records[i].addr_first,
                             records[i].head.addr_count);
    }
    for (std::size_t i = 0; i < records.size(); ++i) {
      if (records[i].head.kind != kSpoolMemory) {
        continue;
      }
      narrowing.observe_release(records[i].head.subject, arena.data() + records[i].addr_first,
                                records[i].head.addr_count);
    }
    narrowed = narrowing.finish();
    for (std::size_t i = 0; i < program.instructions.size(); ++i) {
      retained[i] = narrowing.retains_operands(static_cast<std::uint32_t>(i)) ? 1 : 0;
    }
  }
  counted.declared_regions = narrowed.declared.size();
  counted.declined_empty_release_set = narrowed.declined_empty_release_set;
  counted.declined_address_overflow = narrowed.declined_address_overflow;

  trace::StaticTableBuilder builder;
  for (std::size_t i = 0; i < program.functions.size(); ++i) {
    trace::FunctionInput input;
    input.name = program.functions[i].name;
    input.register_count = program.functions[i].register_count;
    input.shared_bytes = program.functions[i].shared_bytes;
    input.target_id = program.functions[i].target_id;
    // The handle the builder returns is the push order, which is this index.
    // Asserting it rather than storing a table keeps the two orders visibly
    // distinct: this is a handle and never an identifier.
    const trace::FunctionHandle handle = builder.add_function(input);
    if (handle != i) {
      return integrity("the static table builder issued function handle " +
                       std::to_string(handle) + " for the function at index " + std::to_string(i));
    }
  }
  for (std::size_t i = 0; i < layout.rows.size(); ++i) {
    builder.add_allocation(layout.rows[i]);
  }

  // The declared regions and the role every instruction row carries because of
  // them, spec-01 s.3.5: 1 body, 2 exit test, 3 back edge, 4 poll load, 5
  // release site. A release site keeps kNoRegionHandle -- it is outside the loop
  // it releases and binds to it through the address, which is what
  // validate_static_tables checks -- so the two are assigned in two passes and
  // the release sites go last.
  std::vector<std::uint8_t> role_of(program.instructions.size(), 0);
  std::vector<trace::RegionHandle> region_of(program.instructions.size(),
                                             trace::kNoRegionHandle);
  for (std::size_t r = 0; r < narrowed.declared.size(); ++r) {
    const SpinloopNarrowing::Region& declared = narrowed.declared[r];
    const CaptureSpinloopCandidate& candidate = program.spinloop_candidates[declared.candidate];
    trace::RegionInput input;
    input.function = candidate.function;
    input.entry_pc = program.instructions[candidate.entry].row.pc_offset;
    input.exit_test_pc = program.instructions[candidate.exit_test].row.pc_offset;
    input.back_edge_pc = program.instructions[candidate.back_edge].row.pc_offset;
    input.operand_count = candidate.operand_count;
    const trace::RegionHandle handle = builder.add_region(input);

    // The body is a program-counter range and not a range of indices: the
    // producer's instruction order is NVBit's and is not required to ascend by
    // program counter.
    for (std::size_t i = 0; i < program.instructions.size(); ++i) {
      const CaptureInstruction& instruction = program.instructions[i];
      if (instruction.function != candidate.function || role_of[i] != 0) {
        continue;
      }
      if (instruction.row.pc_offset < input.entry_pc ||
          instruction.row.pc_offset > input.back_edge_pc) {
        continue;
      }
      role_of[i] = 1;
      region_of[i] = handle;
    }
    // The three named rows overwrite whatever the body pass put there, because
    // each is the more specific fact about the same instruction.
    role_of[candidate.exit_test] = 2;
    region_of[candidate.exit_test] = handle;
    role_of[candidate.back_edge] = 3;
    region_of[candidate.back_edge] = handle;
    for (std::size_t p = 0; p < declared.poll_loads.size(); ++p) {
      role_of[declared.poll_loads[p]] = 4;
      region_of[declared.poll_loads[p]] = handle;
    }
  }
  for (std::size_t r = 0; r < narrowed.declared.size(); ++r) {
    const SpinloopNarrowing::Region& declared = narrowed.declared[r];
    for (std::size_t s = 0; s < declared.release_sites.size(); ++s) {
      role_of[declared.release_sites[s]] = 5;
      region_of[declared.release_sites[s]] = trace::kNoRegionHandle;
    }
  }

  for (std::size_t i = 0; i < program.instructions.size(); ++i) {
    trace::InstructionInput input;
    input.function = program.instructions[i].function;
    input.region = region_of[i];
    input.row = program.instructions[i].row;
    input.row.space = effective_space[i];
    input.row.spinloop_role = role_of[i];
    input.raw = program.instructions[i].raw;
    builder.add_instruction(input);
  }

  trace::StaticTableStorage statics;
  // build() runs validate_static_tables, which ends in the raw-word round trip
  // of spec-01 s.6.3. That check compares this tool's control extraction
  // against src/trace's decoder over every static instruction of the run, so a
  // producer that decoded a field differently fails here rather than shipping a
  // container whose rows disagree with its own raw words.
  const support::Status built = builder.build(&statics, target_id);
  if (!built.is_ok()) {
    return built;
  }
  const trace::StaticTables& tables = statics.tables();

  std::vector<std::uint32_t> function_id_of(program.functions.size(), 0);
  for (std::size_t i = 0; i < program.functions.size(); ++i) {
    const std::uint32_t function_target = program.functions[i].target_id == 0
                                     ? tables.target_id
                                     : program.functions[i].target_id;
    if (!find_function_id(tables, program.functions[i].name, function_target,
                          &function_id_of[i])) {
      return integrity("the built function table has no row named " +
                       program.functions[i].name + " for target " +
                       std::to_string(function_target));
    }
  }
  std::vector<std::uint32_t> static_id_of(program.instructions.size(), 0);
  for (std::size_t i = 0; i < program.instructions.size(); ++i) {
    const CaptureInstruction& instruction = program.instructions[i];
    if (!find_static_id(tables, function_id_of[instruction.function], instruction.row.pc_offset,
                        &static_id_of[i])) {
      return integrity("the built instruction table has no row for function " +
                       program.functions[instruction.function].name + " at program counter " +
                       std::to_string(instruction.row.pc_offset));
    }
  }

  // Warp handles. The keys are ordered first and the handles follow, because a
  // handle assigned in arrival order would put the container's warp table in an
  // order that is not a function of content, which is what DR-0017 forbids.
  std::vector<trace::WarpKey> slot_keys(slots.size());
  for (std::size_t i = 0; i < slots.size(); ++i) {
    const CaptureLaunch& launch = program.launches[slots[i].launch_seq];
    if (!warp_key_of_slot(launch, slots[i].launch_seq, slots[i].warp_slot, &slot_keys[i])) {
      return integrity("warp slot " + std::to_string(slots[i].warp_slot) + " of launch " +
                       std::to_string(slots[i].launch_seq) + " is not a warp of a " +
                       std::to_string(launch.grid[0]) + "x" + std::to_string(launch.grid[1]) + "x" +
                       std::to_string(launch.grid[2]) + " grid of " +
                       std::to_string(launch.warps_per_cta) + " warps");
    }
  }
  std::vector<std::uint32_t> key_order(slots.size());
  std::iota(key_order.begin(), key_order.end(), 0u);
  std::sort(key_order.begin(), key_order.end(),
            [&slot_keys](std::uint32_t a, std::uint32_t b) {
              return warp_key_before(slot_keys[a], slot_keys[b]);
            });
  std::vector<std::uint32_t> handle_of_slot(slots.size(), 0);
  std::vector<trace::WarpKey> warp_keys(slots.size());
  for (std::size_t i = 0; i < key_order.size(); ++i) {
    handle_of_slot[key_order[i]] = static_cast<std::uint32_t>(i);
    warp_keys[i] = slot_keys[key_order[i]];
  }
  counted.warp_count = warp_keys.size();

  for (std::size_t i = 0; i < records.size(); ++i) {
    records[i].warp = handle_of_slot[records[i].warp];
  }

  // The records of one warp, in arrival order, which within a warp is program
  // order: a warp pushes through one channel and reserves space in program
  // order, so the reservations of one warp cannot be delivered out of order.
  // A counting sort rather than a stable sort, because the key is already a
  // dense index.
  std::vector<std::uint32_t> warp_first(warp_keys.size() + 1, 0);
  for (std::size_t i = 0; i < records.size(); ++i) {
    ++warp_first[records[i].warp + 1];
  }
  for (std::size_t i = 1; i < warp_first.size(); ++i) {
    warp_first[i] += warp_first[i - 1];
  }
  std::vector<std::uint32_t> by_warp(records.size(), 0);
  {
    std::vector<std::uint32_t> cursor(warp_first.begin(), warp_first.end() - 1);
    for (std::size_t i = 0; i < records.size(); ++i) {
      by_warp[cursor[records[i].warp]++] = static_cast<std::uint32_t>(i);
    }
  }

  // Handles are ordered by launch first, so each launch owns a contiguous run.
  std::vector<std::uint32_t> launch_warp_first(program.launches.size() + 1,
                                               static_cast<std::uint32_t>(warp_keys.size()));
  launch_warp_first[0] = 0;
  {
    std::size_t handle = 0;
    for (std::size_t l = 0; l < program.launches.size(); ++l) {
      launch_warp_first[l] = static_cast<std::uint32_t>(handle);
      while (handle < warp_keys.size() && warp_keys[handle].launch_seq == l) {
        ++handle;
      }
    }
    launch_warp_first[program.launches.size()] = static_cast<std::uint32_t>(handle);
    if (handle != warp_keys.size()) {
      return integrity("the warp table holds keys for launches this run did not make");
    }
  }

  std::vector<trace::V1Event> events;
  events.reserve(records.size());

  const auto emit_memcpys = [&](std::size_t before) {
    for (std::size_t m = 0; m < program.memcpys.size(); ++m) {
      const CaptureMemcpy& copy = program.memcpys[m];
      if (copy.before_launch != before) {
        continue;
      }
      std::uint32_t allocation_id = 0;
      std::uint64_t offset = 0;
      if (!locate_address(layout, copy.before_launch, AddressTime::BetweenLaunches,
                          copy.device_address, &allocation_id, &offset)) {
        // A copy to memory this run never saw allocated. spec-01 s.3.6 gives a
        // memcpy record an allocation and there is none to give, so the record
        // is dropped and counted rather than attributed to a row it is not in.
        ++counted.unmapped_memcpys;
        continue;
      }
      trace::V1Event event;
      event.event.kind = copy.to_device ? trace::EventKind::MemcpyHtoD
                                        : trace::EventKind::MemcpyDtoH;
      event.event.memcpy.allocation_id = allocation_id;
      event.event.memcpy.offset = offset;
      event.event.memcpy.length = copy.length;
      events.push_back(std::move(event));
    }
  };

  for (std::size_t l = 0; l < program.launches.size(); ++l) {
    const CaptureLaunch& launch = program.launches[l];
    emit_memcpys(l);

    trace::V1Event begin;
    begin.event.kind = trace::EventKind::LaunchBegin;
    begin.event.launch_begin.function_id = function_id_of[launch.function];
    begin.event.launch_begin.launch_seq = static_cast<std::uint32_t>(l);
    for (std::size_t d = 0; d < 3; ++d) {
      begin.event.launch_begin.grid[d] = launch.grid[d];
      begin.event.launch_begin.block[d] = launch.block[d];
    }
    begin.event.launch_begin.shared_bytes = launch.shared_bytes;
    begin.event.launch_begin.stream = launch.stream;
    events.push_back(std::move(begin));

    for (std::uint32_t handle = launch_warp_first[l]; handle < launch_warp_first[l + 1]; ++handle) {
      const std::uint32_t first = warp_first[handle];
      const std::uint32_t last = warp_first[handle + 1];
      std::uint32_t ordinal = 0;
      std::uint32_t position = first;
      while (position < last) {
        const HeldRecord& entry = records[by_warp[position]];
        if (entry.head.kind != kSpoolBlockEntry) {
          return integrity(describe(warp_keys[handle]) + " has a record for instruction " +
                           std::to_string(entry.head.subject) +
                           " outside any block, so the block it belongs to was not delivered");
        }
        const CaptureBlock& block = program.blocks[entry.head.subject];
        const std::uint32_t active = entry.head.mask;
        ++position;

        for (std::size_t b = 0; b < block.instructions.size(); ++b) {
          const std::uint32_t index = block.instructions[b];
          const CaptureInstruction& instruction = program.instructions[index];
          std::uint32_t predicate = active;

          trace::V1Event event;
          event.event.kind = trace::EventKind::Instruction;
          event.event.instruction.warp = handle;
          event.event.instruction.static_id = static_id_of[index];
          event.event.instruction.warp_ordinal = ordinal;
          event.event.instruction.active_mask = active;
          event.event.instruction.addr_first = 0;
          event.event.instruction.addr_count = 0;

          if (instruction.captures_addresses || instruction.captures_predicate) {
            const std::uint8_t wanted =
                instruction.captures_addresses ? kSpoolMemory : kSpoolPredicate;
            if (position >= last) {
              return integrity(describe(warp_keys[handle]) + " ends inside a block, before the " +
                               std::string(wanted == kSpoolMemory ? "memory" : "predicate") +
                               " record of instruction " + std::to_string(index));
            }
            const HeldRecord& payload = records[by_warp[position]];
            if (payload.head.kind != wanted || payload.head.subject != index) {
              return integrity(describe(warp_keys[handle]) + " was expecting the " +
                               std::string(wanted == kSpoolMemory ? "memory" : "predicate") +
                               " record of instruction " + std::to_string(index) +
                               " and read kind " + std::to_string(payload.head.kind) +
                               " for instruction " + std::to_string(payload.head.subject));
            }
            predicate = payload.head.mask;
            if (instruction.captures_addresses) {
              unsigned taken = 0;
              for (std::uint8_t lane = 0; lane < kLanesPerWarp; ++lane) {
                if ((payload.head.mask & (1u << lane)) == 0) {
                  continue;
                }
                const std::uint64_t address = arena[payload.addr_first + taken];
                ++taken;
                std::uint32_t allocation_id = 0;
                std::uint64_t offset = address;
                const trace::MemorySpace memory_space = effective_space[index];
                if (memory_space != trace::MemorySpace::Shared) {
                  offset = 0;
                  if (!locate_address(layout, entry.head.launch_seq, AddressTime::DuringLaunch,
                                      address, &allocation_id, &offset)) {
                    if (!counted.has_first_unmapped_lane_address) {
                      counted.has_first_unmapped_lane_address = true;
                      counted.first_unmapped_lane_address = address;
                      counted.first_unmapped_launch = entry.head.launch_seq;
                      counted.first_unmapped_static_id = static_id_of[index];
                      counted.first_unmapped_capture_instruction = index;
                      counted.first_unmapped_space = memory_space;
                    }
                    if (address == 0) {
                      ++counted.zero_unmapped_lane_addresses;
                    }
                    ++counted.unmapped_lane_addresses;
                    continue;
                  }
                }
                trace::LaneAddress lane_address;
                lane_address.lane = lane;
                lane_address.allocation_id = static_cast<std::uint16_t>(allocation_id);
                lane_address.offset = offset;
                event.addrs.push_back(lane_address);
                ++counted.lane_addresses;
              }
            }
            ++position;
          }

          // spec-02 section 4's invariant, checked on every run rather than
          // only in the every-instruction build: a lane that executes an
          // instruction is a lane the block was entered with, so a predicate
          // mask reaching outside the active mask means the partition put two
          // active masks in one block.
          if ((predicate & ~active) != 0) {
            return support::Status::error(
                support::diagnostic_id::kBlockInvariant,
                describe(warp_keys[handle]) + " executes instruction " + std::to_string(index) +
                    " on lanes outside the mask its block was entered with: predicate mask " +
                    std::to_string(predicate) + ", active mask " + std::to_string(active));
          }
          event.event.instruction.predicate_mask = predicate;
          event.event.instruction.addr_count = static_cast<std::uint16_t>(event.addrs.size());
          events.push_back(std::move(event));
          ++counted.instruction_events;
          if (role_of[index] != 0 && role_of[index] != 5) {
            ++counted.region_events;
          }
          ++ordinal;

          if (instruction.operand_slots == 0) {
            continue;
          }
          // One record per slot, in the order the calls were inserted, and all
          // of them consumed whether or not the region survived the narrowing:
          // the capture stage pushed them before anything had been narrowed, so
          // a record left in place would land on the next instruction.
          const HeldRecord* slot_record[kMaxSpinloopOperandSlots];
          for (std::uint8_t s = 0; s < instruction.operand_slots; ++s) {
            if (position >= last) {
              return integrity(describe(warp_keys[handle]) +
                               " ends inside a block, before operand slot " + std::to_string(s) +
                               " of instruction " + std::to_string(index));
            }
            const HeldRecord& payload = records[by_warp[position]];
            if (payload.head.kind != kSpoolOperand || payload.head.subject != index ||
                payload.head.reserved != s) {
              return integrity(describe(warp_keys[handle]) + " was expecting operand slot " +
                               std::to_string(s) + " of instruction " + std::to_string(index) +
                               " and read kind " + std::to_string(payload.head.kind) + " slot " +
                               std::to_string(payload.head.reserved) + " for instruction " +
                               std::to_string(payload.head.subject));
            }
            if ((payload.head.mask & ~predicate) != 0) {
              return integrity(describe(warp_keys[handle]) + " captured operand slot " +
                               std::to_string(s) + " of instruction " + std::to_string(index) +
                               " on lanes that did not execute it: operand mask " +
                               std::to_string(payload.head.mask) + ", predicate mask " +
                               std::to_string(predicate));
            }
            slot_record[s] = &payload;
            ++position;
          }
          if (retained[index] == 0) {
            counted.discarded_operand_records += instruction.operand_slots;
            continue;
          }

          // Ascending by lane and then by slot, which is the order spec-01
          // s.4.4 stores the elements in and the v2 writer checks. The records
          // arrive one slot at a time, so the lane loop is outside and each
          // slot keeps its own cursor into its record's values.
          trace::V1Event operands;
          operands.event.kind = trace::EventKind::SpinloopOperand;
          operands.event.spinloop_operand.warp = handle;
          operands.event.spinloop_operand.static_id = static_id_of[index];
          operands.event.spinloop_operand.operand_first = 0;
          unsigned cursor[kMaxSpinloopOperandSlots] = {0};
          for (std::uint8_t lane = 0; lane < kLanesPerWarp; ++lane) {
            for (std::uint8_t s = 0; s < instruction.operand_slots; ++s) {
              if ((slot_record[s]->head.mask & (1u << lane)) == 0) {
                continue;
              }
              trace::LaneOperand value;
              value.lane = lane;
              value.slot = s;
              value.value = arena[slot_record[s]->addr_first + cursor[s]];
              ++cursor[s];
              operands.operands.push_back(value);
            }
          }
          if (operands.operands.empty()) {
            continue;
          }
          operands.event.spinloop_operand.operand_count =
              static_cast<std::uint16_t>(operands.operands.size());
          ++counted.operand_events;
          // Directly after the instruction event pushed above, which is the
          // position spec-01 s.7.5 step 6 compares in order. It goes into the
          // stream whatever the outputs are, because the stream is built once
          // and a v1 output is this stream without these events; the write loop
          // below is where DR-0016 removes them. The handback is a copy rather
          // than a move because both destinations want the same event and
          // neither is the other's.
          if (spinloop_operands != nullptr) {
            spinloop_operands->push_back(operands);
          }
          events.push_back(std::move(operands));
        }
      }
    }

    trace::V1Event end;
    end.event.kind = trace::EventKind::LaunchEnd;
    end.event.launch_end.launch_seq = static_cast<std::uint32_t>(l);
    events.push_back(std::move(end));
  }
  emit_memcpys(program.launches.size());

  // The spool is no longer read and the container is about to be built beside
  // the event list, so the arena goes now rather than at the end of the scope.
  std::vector<HeldRecord>().swap(records);
  std::vector<std::uint64_t>().swap(arena);
  std::vector<std::uint32_t>().swap(by_warp);

  // One container per output, all of them from the stream above.
  //
  // The last output consumes that stream and every earlier one takes a copy, so
  // a run asking for one container -- which is every run outside the conformance
  // campaign -- moves exactly what this function moved when it could write only
  // one, and copies nothing. A copy of the stream is the cost of the second
  // container and is paid by the run that asks for it.
  out->resize(options.outputs.size());
  for (std::size_t o = 0; o < options.outputs.size(); ++o) {
    const EncodeOutput& output = options.outputs[o];
    const bool last = o + 1 == options.outputs.size();

    std::vector<trace::V1Event> copied_events;
    std::vector<trace::WarpKey> copied_keys;
    std::vector<trace::V1Event>* stream = &events;
    std::vector<trace::WarpKey>* keys = &warp_keys;
    if (!last) {
      copied_events = events;
      copied_keys = warp_keys;
      stream = &copied_events;
      keys = &copied_keys;
    }

    // DR-0016: v1's validation rejects a SpinloopOperand record, so v1's
    // encoding of this run is the stream without them. The container is then
    // short by exactly those events and is not the same trace as its v2
    // siblings; that difference is not repairable in either encoder and
    // plan-l1-v2-stages AC-5 answers it by not forming the pair.
    if (output.container_version == 1 && counted.operand_events != 0) {
      stream->erase(std::remove_if(stream->begin(), stream->end(),
                                   [](const trace::V1Event& event) {
                                     return event.event.kind ==
                                            trace::EventKind::SpinloopOperand;
                                   }),
                    stream->end());
    }

    support::Status written = support::Status::ok();
    if (output.container_version == 2) {
      trace::V2WriteRequest request;
      request.statics = &statics;
      request.target_id = target_id;
      request.producer_id = options.producer_id;
      request.producer_version = options.producer_version;
      request.warp_keys = std::move(*keys);
      request.events = std::move(*stream);
      request.stages = output.stages;
      request.warps_per_block = output.warps_per_block;
      written = trace::write_v2_container(request, &(*out)[o]);
    } else {
      trace::V1WriteRequest request;
      request.statics = &statics;
      request.target_id = target_id;
      request.producer_id = options.producer_id;
      request.producer_version = options.producer_version;
      request.warp_keys = std::move(*keys);
      request.events = std::move(*stream);
      written = trace::write_v1_container(request, &(*out)[o]);
    }
    if (!written.is_ok()) {
      return written;
    }
  }
  if (report != nullptr) {
    *report = counted;
  }
  return support::Status::ok();
}

}  // namespace tracer
}  // namespace nvarchsim
