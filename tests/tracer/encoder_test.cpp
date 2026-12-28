// The encode stage of spec-02 section 6, from a spool to a container the v1
// reader accepts.
//
// Committed because this is the only place the four decisions the encode stage
// makes are visible at once, and each of them is a decision a later edit could
// change without failing anything else:
//
//   a block entry expands to the block's instruction rows, so the container
//   holds one record per dynamic warp instruction and not one per instrumented
//   event;
//   a warp is named by inverting the linearisation the device pushed, and the
//   inversion has to agree with a piece of device code in another file;
//   the event stream is ordered by content and not by arrival, which is what
//   makes two runs of one program produce one container (DR-0017, AC-4);
//   a record that does not follow the one before it is a named failure, because
//   a channel that dropped a record would otherwise produce a container that is
//   wrong about which instruction executed rather than one that fails.
//
// It runs against a spool written here rather than one captured on a GPU, which
// is what lets it run in the local lane at all. What it does not check is
// whether the device pushes what this file assumes; that is the every-
// instruction verification build's subject and runs on the GPU host.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "support/config_tree.h"
#include "support/diagnostic.h"
#include "trace/trace_seam.h"
#include "trace/v1_layout.h"
#include "trace/v2_layout.h"
#include "trace/v2_reader.h"
#include "tracer/host/encoder.h"
#include "tracer/host/spool_file.h"
#include "tracer/host/spool_record.h"

namespace {

namespace ids = nvarchsim::support::diagnostic_id;
using nvarchsim::support::ConfigTree;
using nvarchsim::support::Status;
using nvarchsim::test::Failures;
using nvarchsim::trace::AccessKind;
using nvarchsim::trace::EventKind;
using nvarchsim::trace::InstructionClass;
using nvarchsim::trace::MemorySpace;
using nvarchsim::tracer::CaptureProgram;
using nvarchsim::tracer::EncodeOptions;
using nvarchsim::tracer::EncodeReport;
using nvarchsim::tracer::SpoolRecord;

std::string describe(const Status& status) {
  if (status.is_ok()) {
    return "ok";
  }
  return std::string(status.identifier()) + ": " + status.detail();
}

bool is_error(const Status& status, const char* identifier) {
  return !status.is_ok() && std::string(status.identifier()) == std::string(identifier);
}

// A row that passes validate_static_tables with a zero raw word: every control
// field zero, no DEPBAR, no predicate, no operands, subcore rule 1.
nvarchsim::trace::StaticInstruction plain_row(std::uint32_t pc, std::uint32_t base_opcode,
                                             InstructionClass klass) {
  nvarchsim::trace::StaticInstruction row;
  std::memset(&row, 0, sizeof(row));
  row.function_id = 0;
  row.pc_offset = pc;
  row.base_opcode = base_opcode;
  row.klass = klass;
  row.depbar_barrier = 7;
  row.depbar_threshold = 0;
  row.space = MemorySpace::None;
  row.access = AccessKind::None;
  row.predicate_register = 8;
  row.branch_target_pc = nvarchsim::trace::kNoBranchTarget;
  row.spinloop_region = nvarchsim::trace::kNoSpinloopRegion;
  row.spinloop_role = 0;
  row.subcore_rule = 1;
  return row;
}

// One instrumented instruction of the fixture program.
struct RecordPlan {
  std::uint8_t kind;
  std::uint32_t subject;
  std::uint32_t mask;
  std::uint16_t reserved = 0;
  std::vector<std::uint64_t> addrs;
};

constexpr std::uint32_t kAllLanes = 0xFFFFFFFFu;
constexpr std::uint32_t kLowHalf = 0x0000FFFFu;
constexpr std::uint64_t kBigBase = 0x10000;
constexpr std::uint64_t kBigLength = 4096;
constexpr std::uint64_t kSmallBase = 0x20000;
constexpr std::uint64_t kSmallLength = 1024;

// Four instructions in two blocks: a plain one, a load whose addresses are
// captured, a predicated branch whose mask is captured, and an exit. The block
// with three instructions is what makes the expansion visible: the spool holds
// three records for it and the container must hold three instruction records
// for it too, one of which was never pushed.
CaptureProgram fixture_program() {
  CaptureProgram program;

  nvarchsim::tracer::CaptureFunction function;
  function.name = "_Z6kernelPfS_";
  function.register_count = 24;
  function.shared_bytes = 0;
  program.functions.push_back(function);

  const InstructionClass classes[4] = {InstructionClass::FixedLatency, InstructionClass::Memory,
                                       InstructionClass::Branch, InstructionClass::Branch};
  for (std::uint32_t i = 0; i < 4; ++i) {
    nvarchsim::tracer::CaptureInstruction instruction;
    instruction.function = 0;
    instruction.row = plain_row(i * 16, i + 1, classes[i]);
    instruction.captures_addresses = (i == 1);
    instruction.captures_predicate = (i == 2);
    if (i == 1) {
      instruction.row.space = MemorySpace::Global;
      instruction.row.access = AccessKind::Load;
      instruction.row.access_width_log2 = 2;
    }
    if (i == 2) {
      instruction.row.predicate_register = 0;
      instruction.row.branch_target_pc = 48;
    }
    std::memset(&instruction.raw, 0, sizeof(instruction.raw));
    program.instructions.push_back(instruction);
  }

  nvarchsim::tracer::CaptureBlock entry;
  entry.function = 0;
  entry.instructions.push_back(0);
  entry.instructions.push_back(1);
  entry.instructions.push_back(2);
  program.blocks.push_back(entry);

  nvarchsim::tracer::CaptureBlock tail;
  tail.function = 0;
  tail.instructions.push_back(3);
  program.blocks.push_back(tail);

  nvarchsim::tracer::CaptureLaunch launch;
  launch.function = 0;
  launch.grid[0] = 2;
  launch.grid[1] = 1;
  launch.grid[2] = 1;
  launch.block[0] = 64;
  launch.block[1] = 1;
  launch.block[2] = 1;
  launch.shared_bytes = 0;
  launch.stream = 0;
  launch.warps_per_cta = 2;
  program.launches.push_back(launch);

  nvarchsim::tracer::CaptureAllocation big;
  big.space = MemorySpace::Global;
  big.device_base = kBigBase;
  big.length = kBigLength;
  big.live_from = 0;
  big.live_to = nvarchsim::tracer::kAlwaysLive;
  big.mapping_kind = nvarchsim::trace::AllocationMappingKind::Device;
  program.allocations.push_back(big);

  nvarchsim::tracer::CaptureAllocation small = big;
  small.device_base = kSmallBase;
  small.length = kSmallLength;
  small.mapping_kind = nvarchsim::trace::AllocationMappingKind::Managed;
  program.allocations.push_back(small);

  nvarchsim::tracer::CaptureMemcpy copy;
  copy.to_device = true;
  copy.device_address = kBigBase;
  copy.length = kBigLength;
  copy.before_launch = 0;
  program.memcpys.push_back(copy);

  return program;
}

// What one warp pushes: enter the three-instruction block, the load's
// addresses, the branch's predicate mask, then enter the one-instruction block.
std::vector<RecordPlan> warp_records(std::uint32_t warp_slot) {
  std::vector<RecordPlan> plan;

  RecordPlan enter;
  enter.kind = nvarchsim::tracer::kSpoolBlockEntry;
  enter.subject = 0;
  enter.mask = kAllLanes;
  plan.push_back(enter);

  RecordPlan load;
  load.kind = nvarchsim::tracer::kSpoolMemory;
  load.subject = 1;
  load.mask = kAllLanes;
  for (std::uint32_t lane = 0; lane < 32; ++lane) {
    // Distinct per warp, so an event attributed to the wrong warp is visible.
    load.addrs.push_back(kBigBase + warp_slot * 128 + lane * 4);
  }
  plan.push_back(load);

  RecordPlan branch;
  branch.kind = nvarchsim::tracer::kSpoolPredicate;
  branch.subject = 2;
  branch.mask = kLowHalf;
  plan.push_back(branch);

  RecordPlan tail;
  tail.kind = nvarchsim::tracer::kSpoolBlockEntry;
  tail.subject = 1;
  tail.mask = kAllLanes;
  plan.push_back(tail);

  return plan;
}

Status write_spool(const std::string& path,
                   const std::vector<std::pair<std::uint32_t, RecordPlan> >& stream) {
  nvarchsim::tracer::SpoolWriter writer;
  Status status = writer.open(path);
  if (!status.is_ok()) {
    return status;
  }
  for (std::size_t i = 0; i < stream.size(); ++i) {
    SpoolRecord head;
    head.kind = stream[i].second.kind;
    head.addr_count = static_cast<std::uint8_t>(stream[i].second.addrs.size());
    head.reserved = stream[i].second.reserved;
    head.launch_seq = 0;
    head.warp_slot = stream[i].first;
    head.subject = stream[i].second.subject;
    head.mask = stream[i].second.mask;
    status = writer.append(&head, sizeof(head));
    if (!status.is_ok()) {
      return status;
    }
    if (!stream[i].second.addrs.empty()) {
      status = writer.append(stream[i].second.addrs.data(),
                             stream[i].second.addrs.size() * sizeof(std::uint64_t));
      if (!status.is_ok()) {
        return status;
      }
    }
  }
  return writer.close();
}

// The four warps of the fixture launch, one warp's records at a time.
std::vector<std::pair<std::uint32_t, RecordPlan> > grouped_stream() {
  std::vector<std::pair<std::uint32_t, RecordPlan> > stream;
  for (std::uint32_t slot = 0; slot < 4; ++slot) {
    const std::vector<RecordPlan> plan = warp_records(slot);
    for (std::size_t i = 0; i < plan.size(); ++i) {
      stream.push_back(std::make_pair(slot, plan[i]));
    }
  }
  return stream;
}

// The same records, delivered a step at a time across the four warps and with
// the warps visited in descending order. This is the interleaving arrival order
// would produce and the container must not depend on it.
std::vector<std::pair<std::uint32_t, RecordPlan> > interleaved_stream() {
  std::vector<std::pair<std::uint32_t, RecordPlan> > stream;
  std::vector<std::vector<RecordPlan> > plans;
  for (std::uint32_t slot = 0; slot < 4; ++slot) {
    plans.push_back(warp_records(slot));
  }
  for (std::size_t step = 0; step < plans[0].size(); ++step) {
    for (std::uint32_t slot = 4; slot > 0; --slot) {
      stream.push_back(std::make_pair(slot - 1, plans[slot - 1][step]));
    }
  }
  return stream;
}

EncodeOptions options_for(const std::string& spool) {
  EncodeOptions options;
  options.spool_path = spool;
  options.sm_version = 89;
  options.producer_id = 0x4E56545241434552ull;  // "NVTRACER"
  options.producer_version = 1;
  options.outputs.push_back(nvarchsim::tracer::EncodeOutput());
  return options;
}

// One run, one container, which is what every check in this file asks for. The
// run that asks for two is in spinloop_test.cpp, where the fixture produces the
// record the two encodings differ on.
Status encode_one(const nvarchsim::tracer::CaptureProgram& program, const EncodeOptions& options,
                  std::vector<std::uint8_t>* out, nvarchsim::tracer::EncodeReport* report) {
  std::vector<std::vector<std::uint8_t> > containers;
  const Status status =
      nvarchsim::tracer::encode_containers(program, options, &containers, report);
  if (status.is_ok() && containers.size() == 1) {
    *out = std::move(containers[0]);
  }
  return status;
}

bool write_file(const std::string& path, const std::vector<std::uint8_t>& bytes) {
  std::FILE* file = std::fopen(path.c_str(), "wb");
  if (file == nullptr) {
    return false;
  }
  const std::size_t written = std::fwrite(bytes.data(), 1, bytes.size(), file);
  std::fclose(file);
  return written == bytes.size();
}

struct ReadEvent {
  nvarchsim::trace::TraceEvent event;
  std::vector<nvarchsim::trace::LaneAddress> addrs;
  std::string warp;
};

// A drain that keeps the stream in order, which is the point here: the
// conformance procedure of spec-01 s.7.5 permits warps to be interleaved
// differently and this check is about them not being.
bool drain(nvarchsim::trace::TraceReader* reader, std::vector<ReadEvent>* out,
           std::string* failure) {
  nvarchsim::trace::TraceEvent events[3];
  nvarchsim::trace::LaneAddress addrs[64];
  nvarchsim::trace::LaneOperand operands[2];
  for (;;) {
    nvarchsim::trace::EventBatch batch;
    batch.events = events;
    batch.event_capacity = 3;
    batch.event_count = 0;
    batch.addrs = addrs;
    batch.addr_capacity = 64;
    batch.addr_count = 0;
    batch.operands = operands;
    batch.operand_capacity = 2;
    batch.operand_count = 0;

    const Status status = reader->next(&batch);
    if (!status.is_ok()) {
      *failure = describe(status);
      return false;
    }
    if (batch.event_count == 0) {
      return true;
    }
    for (std::size_t i = 0; i < batch.event_count; ++i) {
      ReadEvent held;
      held.event = events[i];
      if (events[i].kind == EventKind::Instruction) {
        const nvarchsim::trace::WarpKey key = reader->warp_key(events[i].instruction.warp);
        held.warp = std::to_string(key.launch_seq) + "/" + std::to_string(key.cta[0]) + "," +
                    std::to_string(key.cta[1]) + "," + std::to_string(key.cta[2]) + "/" +
                    std::to_string(key.warp_in_cta);
        for (std::size_t a = 0; a < events[i].instruction.addr_count; ++a) {
          held.addrs.push_back(addrs[events[i].instruction.addr_first + a]);
        }
      }
      out->push_back(held);
    }
  }
}

void check_round_trip(Failures& failures, const ConfigTree& config, const std::string& scratch) {
  const CaptureProgram program = fixture_program();
  const std::string spool = scratch + "/grouped.spool";
  const Status spooled = write_spool(spool, grouped_stream());
  NVARCHSIM_CHECK_MSG(failures, spooled.is_ok(), describe(spooled));
  if (!spooled.is_ok()) {
    return;
  }

  std::vector<std::uint8_t> container;
  EncodeReport report;
  const Status encoded = encode_one(program, options_for(spool), &container, &report);
  NVARCHSIM_CHECK_MSG(failures, encoded.is_ok(), describe(encoded));
  if (!encoded.is_ok()) {
    return;
  }

  // Four warps, four instruction records each, and the load's thirty-two lanes.
  NVARCHSIM_CHECK_MSG(failures, report.warp_count == 4, std::to_string(report.warp_count));
  NVARCHSIM_CHECK_MSG(failures, report.instruction_events == 16,
                      std::to_string(report.instruction_events));
  NVARCHSIM_CHECK_MSG(failures, report.lane_addresses == 128,
                      std::to_string(report.lane_addresses));
  NVARCHSIM_CHECK_MSG(failures, report.unmapped_lane_addresses == 0,
                      std::to_string(report.unmapped_lane_addresses));
  NVARCHSIM_CHECK(failures, report.block_entry_records == 8);
  NVARCHSIM_CHECK(failures, report.memory_records == 4);
  NVARCHSIM_CHECK(failures, report.predicate_records == 4);

  const std::string path = scratch + "/grouped.nvtrc";
  NVARCHSIM_CHECK(failures, write_file(path, container));

  std::unique_ptr<nvarchsim::trace::TraceReader> reader = nvarchsim::trace::make_v1_reader(config);
  const Status opened = reader->open(path);
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), describe(opened));
  if (!opened.is_ok()) {
    return;
  }

  const nvarchsim::trace::StaticTables& tables = reader->statics();
  NVARCHSIM_CHECK(failures, tables.function_count == 1);
  NVARCHSIM_CHECK(failures, tables.instruction_count == 4);
  NVARCHSIM_CHECK(failures, tables.allocation_count == 2);
  NVARCHSIM_CHECK(failures, reader->warp_count() == 4);
  // Sorted by length, so the 1024-byte allocation is row zero and the addresses
  // the fixture pushed are in row one.
  NVARCHSIM_CHECK(failures, tables.allocation_count == 2 &&
                                tables.allocations[0].length == kSmallLength &&
                                tables.allocations[0].mapping_kind ==
                                    nvarchsim::trace::AllocationMappingKind::Unknown &&
                                tables.allocations[0].page_class ==
                                    nvarchsim::trace::AllocationPageClass::Unknown &&
                                tables.allocations[1].length == kBigLength &&
                                tables.allocations[1].mapping_kind ==
                                    nvarchsim::trace::AllocationMappingKind::Unknown &&
                                tables.allocations[1].page_class ==
                                    nvarchsim::trace::AllocationPageClass::Unknown);

  std::vector<ReadEvent> read;
  std::string failure;
  NVARCHSIM_CHECK_MSG(failures, drain(reader.get(), &read, &failure), failure);

  // One memcpy, one launch pair, sixteen instruction records.
  std::size_t instructions = 0;
  std::size_t memcpys = 0;
  std::size_t launches = 0;
  for (std::size_t i = 0; i < read.size(); ++i) {
    switch (read[i].event.kind) {
      case EventKind::Instruction:
        ++instructions;
        break;
      case EventKind::MemcpyHtoD:
      case EventKind::MemcpyDtoH:
        ++memcpys;
        NVARCHSIM_CHECK(failures, read[i].event.memcpy.allocation_id == 1);
        NVARCHSIM_CHECK(failures, read[i].event.memcpy.length == kBigLength);
        break;
      default:
        ++launches;
        break;
    }
  }
  NVARCHSIM_CHECK_MSG(failures, instructions == 16, std::to_string(instructions));
  NVARCHSIM_CHECK_MSG(failures, memcpys == 1, std::to_string(memcpys));
  NVARCHSIM_CHECK_MSG(failures, launches == 2, std::to_string(launches));

  // The stream shape: the copy, then the launch, then every warp's four
  // records in one run, then the launch end.
  NVARCHSIM_CHECK(failures, read.size() == 19);
  if (read.size() == 19) {
    NVARCHSIM_CHECK(failures, read[0].event.kind == EventKind::MemcpyHtoD);
    NVARCHSIM_CHECK(failures, read[1].event.kind == EventKind::LaunchBegin);
    NVARCHSIM_CHECK(failures, read[18].event.kind == EventKind::LaunchEnd);

    const char* expected_warps[4] = {"0/0,0,0/0", "0/0,0,0/1", "0/1,0,0/0", "0/1,0,0/1"};
    for (std::size_t w = 0; w < 4; ++w) {
      for (std::size_t k = 0; k < 4; ++k) {
        const ReadEvent& held = read[2 + w * 4 + k];
        NVARCHSIM_CHECK_MSG(failures, held.warp == expected_warps[w],
                            "event " + std::to_string(2 + w * 4 + k) + " belongs to " + held.warp);
        NVARCHSIM_CHECK(failures, held.event.instruction.warp_ordinal == k);
        NVARCHSIM_CHECK(failures, held.event.instruction.static_id == k);
        NVARCHSIM_CHECK(failures, held.event.instruction.active_mask == kAllLanes);
        // The branch is the one row whose predicate mask is not the block's.
        const std::uint32_t expected = (k == 2) ? kLowHalf : kAllLanes;
        NVARCHSIM_CHECK_MSG(failures, held.event.instruction.predicate_mask == expected,
                            "event " + std::to_string(2 + w * 4 + k) + " predicate mask " +
                                std::to_string(held.event.instruction.predicate_mask));
      }

      // The load, whose addresses came from the record the device pushed.
      const ReadEvent& load = read[2 + w * 4 + 1];
      NVARCHSIM_CHECK(failures, load.addrs.size() == 32);
      // The four keys in canonical order are the four slots in order, since the
      // grid is one-dimensional: cta linear index times two warps per cta plus
      // the warp within it. The offset is what the address was above the
      // allocation's device base.
      const std::uint64_t slot = static_cast<std::uint64_t>(w);
      for (std::size_t lane = 0; lane < load.addrs.size() && lane < 32; ++lane) {
        const std::uint64_t expected = slot * 128 + lane * 4;
        NVARCHSIM_CHECK_MSG(failures,
                            load.addrs[lane].lane == lane && load.addrs[lane].offset == expected &&
                                load.addrs[lane].allocation_id == 1,
                            "warp " + std::to_string(w) + " lane " + std::to_string(lane) +
                                " offset " + std::to_string(load.addrs[lane].offset));
      }
    }
  }

  // The other half of AC-4: the same records delivered in a different order
  // produce the same container, byte for byte. Byte equality is stronger than
  // the per-warp comparison AC-4 asks for and is what the ordering rule in
  // encoder.h claims, so it is what is checked.
  const std::string other_spool = scratch + "/interleaved.spool";
  const Status other_spooled = write_spool(other_spool, interleaved_stream());
  NVARCHSIM_CHECK_MSG(failures, other_spooled.is_ok(), describe(other_spooled));
  std::vector<std::uint8_t> other;
  const Status other_encoded = encode_one(program, options_for(other_spool), &other, nullptr);
  NVARCHSIM_CHECK_MSG(failures, other_encoded.is_ok(), describe(other_encoded));
  NVARCHSIM_CHECK_MSG(failures, other == container,
                      "the two interleavings produced " + std::to_string(container.size()) +
                          " and " + std::to_string(other.size()) + " bytes");
}

void check_v2_allocation_metadata(Failures& failures, const ConfigTree& config,
                                  const std::string& scratch) {
  const CaptureProgram program = fixture_program();
  const std::string spool = scratch + "/mapping-metadata.spool";
  const Status spooled = write_spool(spool, grouped_stream());
  NVARCHSIM_CHECK_MSG(failures, spooled.is_ok(), describe(spooled));
  if (!spooled.is_ok()) {
    return;
  }
  EncodeOptions options = options_for(spool);
  options.outputs[0].container_version = 2;
  options.outputs[0].warps_per_block = 2;
  std::vector<std::uint8_t> container;
  const Status encoded = encode_one(program, options, &container, nullptr);
  NVARCHSIM_CHECK_MSG(failures, encoded.is_ok(), describe(encoded));
  if (!encoded.is_ok()) {
    return;
  }
  nvarchsim::trace::V2Reader reader(config);
  const Status opened = reader.open_bytes(std::move(container), "v2 allocation metadata");
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), describe(opened));
  if (!opened.is_ok()) {
    return;
  }
  const nvarchsim::trace::StaticTables& tables = reader.statics();
  NVARCHSIM_CHECK(failures, tables.allocation_count == 2 &&
                                tables.allocations[0].mapping_kind ==
                                    nvarchsim::trace::AllocationMappingKind::Managed &&
                                tables.allocations[0].page_class ==
                                    nvarchsim::trace::AllocationPageClass::Unknown &&
                                tables.allocations[1].mapping_kind ==
                                    nvarchsim::trace::AllocationMappingKind::Device &&
                                tables.allocations[1].page_class ==
                                    nvarchsim::trace::AllocationPageClass::Unknown);
}

void check_same_name_mixed_target_encoding(Failures& failures,
                                            const ConfigTree& config,
                                            const std::string& scratch) {
  CaptureProgram program = fixture_program();
  nvarchsim::tracer::CaptureFunction second = program.functions[0];
  second.target_id = nvarchsim::trace::kTargetSm80;
  program.functions.push_back(second);
  const std::string spool = scratch + "/same-name-mixed-target.spool";
  const Status spooled = write_spool(spool, grouped_stream());
  NVARCHSIM_CHECK_MSG(failures, spooled.is_ok(), describe(spooled));
  if (!spooled.is_ok()) return;
  EncodeOptions options = options_for(spool);
  options.outputs[0].container_version = 2;
  std::vector<std::uint8_t> container;
  const Status encoded = encode_one(program, options, &container, nullptr);
  NVARCHSIM_CHECK_MSG(failures, encoded.is_ok(), describe(encoded));
  if (!encoded.is_ok()) return;
  nvarchsim::trace::V2Reader reader(config);
  const Status opened = reader.open_bytes(std::move(container),
                                          "same-name mixed-target encoding");
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), describe(opened));
  if (!opened.is_ok()) return;
  bool saw_sm89 = false;
  bool saw_sm80 = false;
  for (std::size_t i = 0; i < reader.statics().function_count; ++i) {
    if (reader.statics().functions[i].name != second.name) continue;
    saw_sm89 = saw_sm89 ||
               reader.statics().functions[i].target_id == nvarchsim::trace::kTargetSm89;
    saw_sm80 = saw_sm80 ||
               reader.statics().functions[i].target_id == nvarchsim::trace::kTargetSm80;
  }
  NVARCHSIM_CHECK(failures, saw_sm89 && saw_sm80);
}

void check_generic_shared_resolution(Failures& failures,
                                     const ConfigTree& config,
                                     const std::string& scratch) {
  CaptureProgram program = fixture_program();
  program.instructions[1].row.space = MemorySpace::Generic;
  program.launches[0].shared_bytes = 4096;

  std::vector<std::pair<std::uint32_t, RecordPlan> > stream =
      grouped_stream();
  for (auto& entry : stream) {
    if (entry.second.kind != nvarchsim::tracer::kSpoolMemory) continue;
    entry.second.reserved =
        static_cast<std::uint16_t>(MemorySpace::Shared);
    for (std::size_t lane = 0; lane < entry.second.addrs.size(); ++lane) {
      entry.second.addrs[lane] =
          static_cast<std::uint64_t>(entry.first) * 128 + lane * 4;
    }
  }

  const std::string spool = scratch + "/generic-shared.spool";
  const Status spooled = write_spool(spool, stream);
  NVARCHSIM_CHECK_MSG(failures, spooled.is_ok(), describe(spooled));
  if (!spooled.is_ok()) return;

  std::vector<std::uint8_t> container;
  const Status encoded =
      encode_one(program, options_for(spool), &container, nullptr);
  NVARCHSIM_CHECK_MSG(failures, encoded.is_ok(), describe(encoded));
  if (!encoded.is_ok()) return;

  const std::string path = scratch + "/generic-shared.nvtrc";
  NVARCHSIM_CHECK(failures, write_file(path, container));
  std::unique_ptr<nvarchsim::trace::TraceReader> reader =
      nvarchsim::trace::make_v1_reader(config);
  const Status opened = reader->open(path);
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), describe(opened));
  if (!opened.is_ok()) return;

  NVARCHSIM_CHECK(
      failures,
      reader->statics().instructions[1].space == MemorySpace::Shared);
  std::vector<ReadEvent> events;
  std::string failure;
  NVARCHSIM_CHECK_MSG(failures, drain(reader.get(), &events, &failure), failure);
  for (const ReadEvent& event : events) {
    if (event.event.kind != EventKind::Instruction ||
        event.event.instruction.static_id != 1) {
      continue;
    }
    NVARCHSIM_CHECK(failures, event.addrs.size() == 32);
    for (std::size_t lane = 0; lane < event.addrs.size(); ++lane) {
      NVARCHSIM_CHECK(
          failures,
          event.addrs[lane].allocation_id == 0 &&
              event.addrs[lane].offset < program.launches[0].shared_bytes);
    }
  }
}

void check_v2_function_target(Failures& failures, const ConfigTree& config,
                              const std::string& scratch) {
  CaptureProgram program = fixture_program();
  program.functions[0].target_id = nvarchsim::trace::kTargetSm80;
  const std::string spool = scratch + "/function-target.spool";
  const Status spooled = write_spool(spool, grouped_stream());
  NVARCHSIM_CHECK_MSG(failures, spooled.is_ok(), describe(spooled));
  if (!spooled.is_ok()) return;

  EncodeOptions options = options_for(spool);
  std::vector<std::uint8_t> container;
  const Status v1_refused = encode_one(program, options, &container, nullptr);
  NVARCHSIM_CHECK_MSG(
      failures, is_error(v1_refused, ids::kTargetMismatch),
      describe(v1_refused));

  options.outputs[0].container_version = 2;
  options.outputs[0].warps_per_block = 2;
  const Status encoded = encode_one(program, options, &container, nullptr);
  NVARCHSIM_CHECK_MSG(failures, encoded.is_ok(), describe(encoded));
  if (!encoded.is_ok()) return;
  NVARCHSIM_CHECK(
      failures,
      nvarchsim::trace::v1::load_u32(
          container.data() + nvarchsim::trace::v1::kHeaderSchemaVersion) ==
          nvarchsim::trace::v2::kFunctionTargetSchemaVersion);

  nvarchsim::trace::V2Reader reader(config);
  const Status opened = reader.open_bytes(container, "tracer function target");
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), describe(opened));
  if (opened.is_ok()) {
    NVARCHSIM_CHECK(failures, reader.statics().function_count == 1);
    NVARCHSIM_CHECK(
        failures,
        reader.statics().functions[0].target_id ==
            nvarchsim::trace::kTargetSm80);
  }
}

void check_v2_memcpy_offset(Failures& failures, const ConfigTree& config,
                            const std::string& scratch) {
  CaptureProgram program = fixture_program();
  const std::uint64_t expected_offset = 129;
  program.memcpys[0].device_address += expected_offset;
  program.memcpys[0].length -= expected_offset;

  const std::string spool = scratch + "/memcpy-offset.spool";
  const Status spooled = write_spool(spool, grouped_stream());
  NVARCHSIM_CHECK_MSG(failures, spooled.is_ok(), describe(spooled));
  if (!spooled.is_ok()) {
    return;
  }

  EncodeOptions options = options_for(spool);
  options.outputs[0].container_version = 2;
  options.outputs[0].stages.substream_decomposition =
      nvarchsim::trace::v2::kStageNull;
  options.outputs[0].stages.substream_transformation =
      nvarchsim::trace::v2::kStageNull;
  options.outputs[0].stages.generic_compressor =
      nvarchsim::trace::v2::kStageNull;
  options.outputs[0].stages.block_index =
      nvarchsim::trace::v2::kBlockIndexSorted;
  options.outputs[0].warps_per_block = 2;

  std::vector<std::uint8_t> container;
  const Status encoded = encode_one(program, options, &container, nullptr);
  NVARCHSIM_CHECK_MSG(failures, encoded.is_ok(), describe(encoded));
  if (!encoded.is_ok()) {
    return;
  }

  nvarchsim::trace::V2Reader reader(config);
  const Status opened = reader.open_bytes(container, "tracer memcpy offset");
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), describe(opened));
  if (!opened.is_ok()) {
    return;
  }
  std::vector<ReadEvent> events;
  std::string failure;
  NVARCHSIM_CHECK_MSG(failures, drain(&reader, &events, &failure), failure);
  bool found = false;
  for (std::size_t event = 0; event < events.size(); ++event) {
    if (events[event].event.kind != EventKind::MemcpyHtoD) {
      continue;
    }
    found = true;
    NVARCHSIM_CHECK(failures,
                    events[event].event.memcpy.offset == expected_offset);
    NVARCHSIM_CHECK(failures,
                    events[event].event.memcpy.length ==
                        kBigLength - expected_offset);
  }
  NVARCHSIM_CHECK(failures, found);
}

void check_refusals(Failures& failures, const std::string& scratch) {
  const CaptureProgram program = fixture_program();

  {
    CaptureProgram wrong_warp_count = program;
    wrong_warp_count.launches[0].warps_per_cta = 1;
    std::vector<std::uint8_t> container;
    const Status status = encode_one(
        wrong_warp_count, options_for(scratch + "/unused.spool"), &container, nullptr);
    NVARCHSIM_CHECK_MSG(failures, is_error(status, ids::kIntegrity), describe(status));
  }

  {
    CaptureProgram too_many_warps = program;
    too_many_warps.launches[0].grid[0] =
        std::numeric_limits<std::uint32_t>::max();
    std::vector<std::uint8_t> container;
    const Status status = encode_one(
        too_many_warps, options_for(scratch + "/unused.spool"), &container, nullptr);
    NVARCHSIM_CHECK_MSG(failures,
                        is_error(status, ids::kLimitExceeded), describe(status));
  }

  // A predicate mask reaching outside the mask the block was entered with.
  {
    std::vector<std::pair<std::uint32_t, RecordPlan> > stream;
    std::vector<RecordPlan> plan = warp_records(0);
    plan[0].mask = kLowHalf;
    plan[1].mask = kLowHalf;
    plan[1].addrs.resize(16);
    plan[2].mask = kAllLanes;
    for (std::size_t i = 0; i < plan.size(); ++i) {
      stream.push_back(std::make_pair(0u, plan[i]));
    }
    const std::string spool = scratch + "/invariant.spool";
    NVARCHSIM_CHECK(failures, write_spool(spool, stream).is_ok());
    std::vector<std::uint8_t> container;
    const Status status = encode_one(program, options_for(spool), &container, nullptr);
    NVARCHSIM_CHECK_MSG(
        failures, is_error(status, nvarchsim::support::diagnostic_id::kBlockInvariant),
        describe(status));
  }

  // A record for an instruction the block does not reach next, which is what a
  // dropped channel record looks like from here.
  {
    std::vector<std::pair<std::uint32_t, RecordPlan> > stream;
    const std::vector<RecordPlan> plan = warp_records(0);
    stream.push_back(std::make_pair(0u, plan[0]));
    stream.push_back(std::make_pair(0u, plan[2]));  // the predicate, where the load belongs
    const std::string spool = scratch + "/desync.spool";
    NVARCHSIM_CHECK(failures, write_spool(spool, stream).is_ok());
    std::vector<std::uint8_t> container;
    const Status status = encode_one(program, options_for(spool), &container, nullptr);
    NVARCHSIM_CHECK_MSG(failures, is_error(status, ids::kIntegrity), describe(status));
  }

  // A module whose target has no control decode table compiled in. spec-02
  // s.10 stops at instrumentation time rather than writing a container that
  // would decode wrongly.
  {
    const std::string spool = scratch + "/grouped.spool";
    EncodeOptions options = options_for(spool);
    options.sm_version = 90;
    std::vector<std::uint8_t> container;
    const Status status = encode_one(program, options, &container, nullptr);
    NVARCHSIM_CHECK_MSG(failures, is_error(status, ids::kDecoderUnavailable), describe(status));
  }

}

void check_sm80_target(Failures& failures, const std::string& scratch) {
  const CaptureProgram program = fixture_program();
  const std::string spool = scratch + "/sm80.spool";
  const Status spooled = write_spool(spool, grouped_stream());
  NVARCHSIM_CHECK_MSG(failures, spooled.is_ok(), describe(spooled));
  if (!spooled.is_ok()) {
    return;
  }
  EncodeOptions options = options_for(spool);
  options.sm_version = 80;
  options.outputs[0].container_version = 2;
  options.outputs[0].stages.block_index =
      nvarchsim::trace::v2::kBlockIndexSorted;
  options.outputs[0].warps_per_block = 2;
  std::vector<std::uint8_t> container;
  const Status status = encode_one(program, options, &container, nullptr);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  if (status.is_ok()) {
    NVARCHSIM_CHECK(
        failures,
        nvarchsim::trace::v1::load_u32(
            container.data() + nvarchsim::trace::v1::kHeaderTargetId) ==
            nvarchsim::trace::kTargetSm80);
  }
}

// The device computes a warp slot and the encoder inverts it. Both expressions
// live in encoder.h so that the device code and the inversion are written
// against one statement; this is what holds them to being inverses.
void check_slot_inversion(Failures& failures) {
  nvarchsim::tracer::CaptureLaunch launch;
  launch.function = 0;
  launch.grid[0] = 3;
  launch.grid[1] = 5;
  launch.grid[2] = 2;
  launch.block[0] = 128;
  launch.block[1] = 1;
  launch.block[2] = 1;
  launch.shared_bytes = 0;
  launch.stream = 0;
  launch.warps_per_cta = 4;

  for (std::uint32_t z = 0; z < launch.grid[2]; ++z) {
    for (std::uint32_t y = 0; y < launch.grid[1]; ++y) {
      for (std::uint32_t x = 0; x < launch.grid[0]; ++x) {
        for (std::uint32_t w = 0; w < launch.warps_per_cta; ++w) {
          const std::uint32_t cta[3] = {x, y, z};
          const std::uint32_t slot = nvarchsim::tracer::warp_slot_of_key(launch, cta, w);
          nvarchsim::trace::WarpKey key;
          const bool inverted = nvarchsim::tracer::warp_key_of_slot(launch, 7, slot, &key);
          NVARCHSIM_CHECK_MSG(failures,
                              inverted && key.launch_seq == 7 && key.cta[0] == x &&
                                  key.cta[1] == y && key.cta[2] == z && key.warp_in_cta == w,
                              "slot " + std::to_string(slot) + " did not invert to (" +
                                  std::to_string(x) + "," + std::to_string(y) + "," +
                                  std::to_string(z) + ") warp " + std::to_string(w));
        }
      }
    }
  }

  // A slot past the last warp of the grid is a misattributed record and not a
  // warp of a bigger grid.
  const std::uint32_t past = launch.grid[0] * launch.grid[1] * launch.grid[2] *
                             launch.warps_per_cta;
  nvarchsim::trace::WarpKey key;
  NVARCHSIM_CHECK(failures, !nvarchsim::tracer::warp_key_of_slot(launch, 0, past, &key));
}

ConfigTree load_one(const std::string& path, Status* status) {
  std::vector<std::string> paths;
  paths.push_back(path);
  ConfigTree tree;
  *status = nvarchsim::support::load_config(paths, &tree);
  return tree;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s <config/trace_reader.txt> <scratch-directory>\n", argv[0]);
    return 2;
  }
  const std::string shipped_config = argv[1];
  const std::string scratch = argv[2];

  Failures failures;
  Status loaded;
  const ConfigTree config = load_one(shipped_config, &loaded);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), describe(loaded));
  check_slot_inversion(failures);
  if (loaded.is_ok()) {
    check_round_trip(failures, config, scratch);
    check_v2_allocation_metadata(failures, config, scratch);
    check_same_name_mixed_target_encoding(failures, config, scratch);
    check_generic_shared_resolution(failures, config, scratch);
    check_v2_function_target(failures, config, scratch);
    check_v2_memcpy_offset(failures, config, scratch);
  }
  check_sm80_target(failures, scratch);
  check_refusals(failures, scratch);
  return failures.report("tracer-encoder");
}
