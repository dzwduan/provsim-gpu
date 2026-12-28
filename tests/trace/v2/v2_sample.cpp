#include "v2_sample.h"

#include <vector>

#include "trace/trace_seam.h"
#include "trace/v1_writer.h"
#include "trace/v2_layout.h"

namespace nvarchsim {
namespace test {
namespace {

trace::LaneOperand operand(std::uint8_t lane, std::uint8_t slot, std::uint64_t value) {
  trace::LaneOperand held;
  held.lane = lane;
  held.slot = slot;
  held.value = value;
  return held;
}

// Warp handle 3 is the one the sample's dynamic side runs through the spinloop,
// and the two rows named here are the region's exit test and its release site.
// Both are looked up through the built tables rather than assumed, because the
// static identifier is what canonical order decides.
void append_operand_events(const trace::StaticTables& tables,
                           std::vector<trace::V1Event>* events) {
  trace::V1Event at_test;
  at_test.event.kind = trace::EventKind::SpinloopOperand;
  at_test.event.spinloop_operand.warp = 3;
  at_test.event.spinloop_operand.static_id = sample_static_id(tables, "spin_consumer", 0x40);
  at_test.event.spinloop_operand.operand_first = 0;
  at_test.event.spinloop_operand.operand_count = 2;
  at_test.operands.push_back(operand(0, 0, 0x1111222233334444ull));
  at_test.operands.push_back(operand(0, 1, 0x5555666677778888ull));
  events->push_back(at_test);

  trace::V1Event at_release;
  at_release.event.kind = trace::EventKind::SpinloopOperand;
  at_release.event.spinloop_operand.warp = 3;
  at_release.event.spinloop_operand.static_id = sample_static_id(tables, "spin_consumer", 0x10);
  at_release.event.spinloop_operand.operand_first = 0;
  at_release.event.spinloop_operand.operand_count = 1;
  at_release.operands.push_back(operand(0, 0, 0x99AABBCCDDEEFF00ull));
  events->push_back(at_release);
}

}  // namespace

support::Status build_v2_sample_request(unsigned seed, bool with_operands,
                                        std::uint8_t block_index,
                                        trace::StaticTableStorage* statics,
                                        trace::V2WriteRequest* request,
                                        bool with_allocation_metadata,
                                        std::uint32_t target_id) {
  SampleProgram program = sample_program();
  if (with_allocation_metadata) {
    program.allocations[0].mapping_kind = trace::AllocationMappingKind::Device;
    program.allocations[0].page_class = trace::AllocationPageClass::Page2MiB;
    program.allocations[2].mapping_kind = trace::AllocationMappingKind::ModuleGlobal;
    program.allocations[2].page_class = trace::AllocationPageClass::Page64KiB;
  }
  const support::Status built = build_statics(program, seed, statics, target_id);
  if (!built.is_ok()) {
    return built;
  }
  request->statics = statics;
  request->producer_id = 0x6E76617263687632ull;  // "nvarchv2"
  request->producer_version = 2;
  request->events = sample_events(statics->tables(), &request->warp_keys);
  if (with_operands) {
    append_operand_events(statics->tables(), &request->events);
  }
  request->stages.substream_decomposition = trace::v2::kStageNull;
  request->stages.substream_transformation = trace::v2::kStageNull;
  request->stages.generic_compressor = trace::v2::kStageNull;
  request->stages.block_index = block_index;
  // Two, so the sample's four warps land in more than one block. A bound at or
  // above the warp count would put every run in one block and leave the tiling
  // of the dynamic section, and the block a cursor names, unexercised.
  request->warps_per_block = 2;
  return support::Status::ok();
}

}  // namespace test
}  // namespace nvarchsim
