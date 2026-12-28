// The v2 container: the round trip, the two access modes, and the conformance
// of spec-01 s.7.5 against the v1 encoding of the same run.
//
// Three things here cannot be checked anywhere else in this project. A v2
// container is the only one that carries SpinloopOperand records, because
// DR-0016 permits a captured operand value only in this encoding. It is the only
// one a reader answers supports_warp_access() true over, so it is the only place
// the two access modes of spec-01 s.3.8 can be compared against each other. And
// the conformance procedure decides that two encodings carry one trace, which
// needs two encodings to be worth running at all.
//
// The stage selection is read from the shipped config/trace_v2_writer.txt,
// passed in by CMake, for the reason the v1 reader test takes the shipped
// reader configuration: a change to that file that selected a stage no build
// implements fails here rather than on a trace someone is waiting for.

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "conformance.h"
#include "sample_program.h"
#include "support/config_tree.h"
#include "support/diagnostic.h"
#include "support/status.h"
#include "trace/v1_reader.h"
#include "trace/v1_writer.h"
#include "trace/v2/stage.h"
#include "trace/v2_layout.h"
#include "trace/v2_reader.h"
#include "trace/v2_writer.h"
#include "v2_sample.h"

namespace {

namespace ids = nvarchsim::support::diagnostic_id;
namespace v1 = nvarchsim::trace::v1;
namespace v2 = nvarchsim::trace::v2;
using nvarchsim::support::ConfigTree;
using nvarchsim::support::Status;
using nvarchsim::test::DrainedTrace;
using nvarchsim::test::Failures;
using nvarchsim::trace::EventKind;
using nvarchsim::trace::LaneOperand;
using nvarchsim::trace::StaticTableStorage;
using nvarchsim::trace::V1Event;
using nvarchsim::trace::V1Reader;
using nvarchsim::trace::V1WriteRequest;
using nvarchsim::trace::V2Reader;
using nvarchsim::trace::V2StageSelection;
using nvarchsim::trace::V2WriteRequest;
using nvarchsim::trace::WarpHandle;
using nvarchsim::trace::WarpKey;

std::string describe(const Status& status) {
  if (status.is_ok()) {
    return "ok";
  }
  return std::string(status.identifier()) + ": " + status.detail();
}

bool is_error(const Status& status, const char* identifier) {
  return !status.is_ok() && std::string(status.identifier()) == std::string(identifier);
}

ConfigTree load_one(const std::string& path, Status* status) {
  std::vector<std::string> paths;
  paths.push_back(path);
  ConfigTree tree;
  *status = nvarchsim::support::load_config(paths, &tree);
  return tree;
}

Status build_request(unsigned seed, bool with_operands, std::uint8_t block_index,
                     StaticTableStorage* statics, V2WriteRequest* request) {
  return nvarchsim::test::build_v2_sample_request(seed, with_operands, block_index, statics,
                                                  request);
}

// The same request as a drained trace, so the round trip compares what was
// written against what came back rather than comparing two readers.
DrainedTrace as_drained(const V2WriteRequest& request) {
  DrainedTrace out;
  for (std::size_t i = 0; i < request.events.size(); ++i) {
    const V1Event& held = request.events[i];
    switch (held.event.kind) {
      case EventKind::LaunchBegin:
      case EventKind::LaunchEnd:
        out.launches.push_back(held.event);
        break;
      case EventKind::MemcpyHtoD:
      case EventKind::MemcpyDtoH:
        out.memcpys.push_back(held.event);
        break;
      case EventKind::Instruction: {
        DrainedTrace::WarpEvent event;
        event.event = held.event;
        event.addrs = held.addrs;
        out.by_warp[nvarchsim::test::warp_key_text(
                        request.warp_keys[held.event.instruction.warp])]
            .push_back(event);
        break;
      }
      case EventKind::SpinloopOperand: {
        DrainedTrace::WarpEvent event;
        event.event = held.event;
        event.operands = held.operands;
        out.by_warp[nvarchsim::test::warp_key_text(
                        request.warp_keys[held.event.spinloop_operand.warp])]
            .push_back(event);
        break;
      }
    }
  }
  return out;
}

void check_write_options(Failures& failures, const ConfigTree& config) {
  V2StageSelection stages;
  std::uint32_t warps_per_block = 0;
  const Status loaded = nvarchsim::trace::load_v2_write_options(config, &stages, &warps_per_block);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), describe(loaded));
  if (!loaded.is_ok()) {
    return;
  }
  NVARCHSIM_CHECK(failures, stages.substream_decomposition == v2::kStageNull);
  NVARCHSIM_CHECK(failures, stages.substream_transformation == v2::kStageNull);
  NVARCHSIM_CHECK(failures, stages.generic_compressor == v2::kStageNull);
  // The shipped selection has to be the indexed one. It is the only producer of
  // a container a reader answers supports_warp_access() true over, and a run
  // that shipped the null selection would leave the indexed access mode with no
  // input at all.
  NVARCHSIM_CHECK(failures, stages.block_index == v2::kBlockIndexSorted);
  NVARCHSIM_CHECK(failures, warps_per_block > 0);

  V2StageSelection unimplemented = {};
  std::uint32_t ignored = 0;
  ConfigTree empty;
  const Status missing = nvarchsim::trace::load_v2_write_options(empty, &unimplemented, &ignored);
  NVARCHSIM_CHECK_MSG(failures, is_error(missing, ids::kConfigKeyMissing), describe(missing));
}

void check_round_trip(Failures& failures, const ConfigTree& config,
                      std::uint32_t target_id) {
  StaticTableStorage statics;
  V2WriteRequest request;
  const Status built = nvarchsim::test::build_v2_sample_request(
      0, true, v2::kBlockIndexSorted, &statics, &request, true, target_id);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), describe(built));
  request.target_id = target_id;
  std::vector<std::uint8_t> bytes;
  const Status written = nvarchsim::trace::write_v2_container(request, &bytes);
  NVARCHSIM_CHECK_MSG(failures, written.is_ok(), describe(written));
  if (!written.is_ok()) {
    return;
  }
  NVARCHSIM_CHECK(
      failures,
      nvarchsim::trace::v1::load_u32(
          bytes.data() + nvarchsim::trace::v1::kHeaderSchemaVersion) ==
          v2::kSchemaVersion);
  NVARCHSIM_CHECK(
      failures,
      nvarchsim::trace::v1::load_u32(
          bytes.data() + nvarchsim::trace::v1::kHeaderTargetId) == target_id);

  V2Reader reader(config);
  const Status opened = reader.open_bytes(bytes, "v2 sample");
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), describe(opened));
  if (!opened.is_ok()) {
    return;
  }

  std::string difference;
  NVARCHSIM_CHECK_MSG(
      failures, nvarchsim::test::statics_equal(statics.tables(), reader.statics(), &difference),
      difference);

  DrainedTrace read_back;
  std::string failure;
  NVARCHSIM_CHECK_MSG(failures, nvarchsim::test::drain(&reader, &read_back, &failure), failure);
  const DrainedTrace written_out = as_drained(request);
  NVARCHSIM_CHECK_MSG(failures, nvarchsim::test::drained_equal(written_out, read_back, &difference),
                      difference);
}

void check_sm120_round_trip(Failures& failures, const ConfigTree& config) {
  StaticTableStorage statics;
  V2WriteRequest request;
  const Status built = nvarchsim::test::build_v2_sample_request(
      0, false, v2::kBlockIndexSorted, &statics, &request, false,
      nvarchsim::trace::kTargetSm120);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), describe(built));
  if (!built.is_ok()) return;
  NVARCHSIM_CHECK(failures,
                  statics.tables().target_id == nvarchsim::trace::kTargetSm120);
  std::vector<std::uint8_t> bytes;
  const Status written = nvarchsim::trace::write_v2_container(request, &bytes);
  NVARCHSIM_CHECK_MSG(failures, written.is_ok(), describe(written));
  if (!written.is_ok()) return;
  V2Reader reader(config);
  const Status opened = reader.open_bytes(bytes, "sm120 v2 sample");
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), describe(opened));
  if (opened.is_ok()) {
    NVARCHSIM_CHECK(failures,
                    reader.statics().target_id == nvarchsim::trace::kTargetSm120);
  }
}

void check_mixed_function_targets(Failures& failures,
                                  const ConfigTree& config) {
  nvarchsim::test::SampleProgram program = nvarchsim::test::sample_program();
  NVARCHSIM_CHECK(failures, !program.functions.empty());
  if (program.functions.empty()) return;
  program.functions[0].target_id = nvarchsim::trace::kTargetSm80;

  StaticTableStorage statics;
  Status status = nvarchsim::test::build_statics(
      program, 0, &statics, nvarchsim::trace::kTargetSm89);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  if (!status.is_ok()) return;

  V2WriteRequest request;
  request.statics = &statics;
  request.producer_id = 0x6D69786564746172ull;  // "mixedtar"
  request.producer_version = 1;
  request.events = nvarchsim::test::sample_events(
      statics.tables(), &request.warp_keys);
  request.stages = {};
  request.stages.block_index = v2::kBlockIndexSorted;
  request.warps_per_block = 2;
  for (V1Event& held : request.events) {
    if (held.event.kind == EventKind::MemcpyHtoD) {
      held.event.memcpy.offset = 1;
      held.event.memcpy.length -= 1;
      break;
    }
  }

  nvarchsim::trace::V1WriteRequest v1_request;
  v1_request.statics = &statics;
  v1_request.producer_id = request.producer_id;
  v1_request.producer_version = request.producer_version;
  v1_request.warp_keys = request.warp_keys;
  v1_request.events = request.events;
  std::vector<std::uint8_t> bytes;
  const Status v1_refused =
      nvarchsim::trace::write_v1_container(v1_request, &bytes);
  NVARCHSIM_CHECK_MSG(failures,
                      is_error(v1_refused, ids::kTargetMismatch),
                      describe(v1_refused));

  status = nvarchsim::trace::write_v2_container(request, &bytes);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  if (!status.is_ok()) return;
  NVARCHSIM_CHECK(
      failures,
      v1::load_u32(bytes.data() + v1::kHeaderSchemaVersion) ==
          v2::kFunctionTargetSchemaVersion);

  V2Reader reader(config);
  status = reader.open_bytes(bytes, "mixed-target v2 sample");
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  if (!status.is_ok()) return;
  std::string difference;
  NVARCHSIM_CHECK_MSG(
      failures,
      nvarchsim::test::statics_equal(statics.tables(), reader.statics(),
                                     &difference),
      difference);
  bool saw_sm80 = false;
  bool saw_sm89 = false;
  for (std::size_t i = 0; i < reader.statics().function_count; ++i) {
    saw_sm80 = saw_sm80 ||
               reader.statics().functions[i].target_id ==
                   nvarchsim::trace::kTargetSm80;
    saw_sm89 = saw_sm89 ||
               reader.statics().functions[i].target_id ==
                   nvarchsim::trace::kTargetSm89;
  }
  NVARCHSIM_CHECK(failures, saw_sm80 && saw_sm89);

  DrainedTrace read_back;
  std::string failure;
  NVARCHSIM_CHECK_MSG(
      failures, nvarchsim::test::drain(&reader, &read_back, &failure), failure);
  NVARCHSIM_CHECK_MSG(
      failures,
      nvarchsim::test::drained_equal(as_drained(request), read_back,
                                     &difference),
      difference);
}

void check_same_name_different_target_functions(Failures& failures) {
  nvarchsim::test::SampleProgram program = nvarchsim::test::sample_program();
  if (program.functions.size() < 2) {
    NVARCHSIM_CHECK(failures, false);
    return;
  }
  program.functions[1].name = program.functions[0].name;
  program.functions[0].target_id = nvarchsim::trace::kTargetSm80;
  program.functions[1].target_id = nvarchsim::trace::kTargetSm89;
  StaticTableStorage statics;
  const Status status = nvarchsim::test::build_statics(
      program, 0, &statics, nvarchsim::trace::kTargetSm89);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  if (!status.is_ok()) return;
  NVARCHSIM_CHECK(failures, statics.tables().function_count == program.functions.size());
  bool saw_sm80 = false;
  bool saw_sm89 = false;
  for (std::size_t i = 0; i < statics.tables().function_count; ++i) {
    if (statics.tables().functions[i].name == program.functions[0].name) {
      saw_sm80 = saw_sm80 ||
                 statics.tables().functions[i].target_id == nvarchsim::trace::kTargetSm80;
      saw_sm89 = saw_sm89 ||
                 statics.tables().functions[i].target_id == nvarchsim::trace::kTargetSm89;
    }
  }
  NVARCHSIM_CHECK(failures, saw_sm80 && saw_sm89);
}

void check_unused_footer_is_ignored(Failures& failures, const ConfigTree& config) {
  StaticTableStorage statics;
  V2WriteRequest request;
  const Status built =
      build_request(0, false, v2::kBlockIndexSorted, &statics, &request);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), describe(built));
  if (!built.is_ok()) {
    return;
  }
  std::vector<std::uint8_t> bytes;
  const Status written = nvarchsim::trace::write_v2_container(request, &bytes);
  NVARCHSIM_CHECK_MSG(failures, written.is_ok(), describe(written));
  if (!written.is_ok()) {
    return;
  }
  const std::size_t footer = bytes.size() - v1::kFooterSize;
  bytes[footer + v1::kFooterUnused] = 0xA5;
  bytes[footer + v1::kFooterUnused + v1::kFooterUnusedBytes - 1] = 0x5A;

  V2Reader reader(config);
  const Status opened = reader.open_bytes(bytes, "v2 container with legacy footer payload");
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), describe(opened));
}

void check_memcpy_offsets(Failures& failures, const ConfigTree& config) {
  StaticTableStorage statics;
  V2WriteRequest request;
  const Status built =
      build_request(0, false, v2::kBlockIndexSorted, &statics, &request);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), describe(built));
  if (!built.is_ok()) {
    return;
  }

  std::size_t copy_index = 0;
  for (std::size_t event = 0; event < request.events.size(); ++event) {
    V1Event& held = request.events[event];
    if (held.event.kind != EventKind::MemcpyHtoD &&
        held.event.kind != EventKind::MemcpyDtoH) {
      continue;
    }
    const std::uint64_t allocation_length =
        statics.tables().allocations[held.event.memcpy.allocation_id].length;
    if (copy_index == 0) {
      held.event.memcpy.offset = 1;
    } else if (copy_index == 1) {
      held.event.memcpy.offset = 128;
    } else {
      held.event.memcpy.offset = allocation_length - 1;
    }
    held.event.memcpy.length = allocation_length - held.event.memcpy.offset;
    ++copy_index;
  }
  NVARCHSIM_CHECK(failures, copy_index == 3);

  V2WriteRequest past_end = request;
  for (std::size_t event = 0; event < past_end.events.size(); ++event) {
    if (past_end.events[event].event.kind == EventKind::MemcpyHtoD) {
      past_end.events[event].event.memcpy.length += 1;
      break;
    }
  }
  std::vector<std::uint8_t> bytes;
  const Status refused = nvarchsim::trace::write_v2_container(past_end, &bytes);
  NVARCHSIM_CHECK_MSG(failures, is_error(refused, ids::kIntegrity), describe(refused));

  request.stages.substream_decomposition = v2::kDecomposeFour;
  request.stages.substream_transformation = v2::kTransformAll;
  request.stages.generic_compressor = v2::kCompressorZstd;
  const Status written = nvarchsim::trace::write_v2_container(request, &bytes);
  NVARCHSIM_CHECK_MSG(failures, written.is_ok(), describe(written));
  if (!written.is_ok()) {
    return;
  }
  NVARCHSIM_CHECK(
      failures,
      v1::load_u32(bytes.data() + v1::kHeaderSchemaVersion) ==
          v2::kMemcpyOffsetSchemaVersion);
  V2Reader reader(config);
  const Status opened = reader.open_bytes(bytes, "v2 memcpy offsets");
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), describe(opened));
  if (!opened.is_ok()) {
    return;
  }
  DrainedTrace read_back;
  std::string failure;
  NVARCHSIM_CHECK_MSG(failures,
                      nvarchsim::test::drain(&reader, &read_back, &failure), failure);
  std::string difference;
  NVARCHSIM_CHECK_MSG(failures,
                      nvarchsim::test::drained_equal(
                          as_drained(request), read_back, &difference),
                      difference);

  StaticTableStorage v1_statics;
  V1WriteRequest v1_request;
  const Status v1_built =
      nvarchsim::test::build_sample_request(0, &v1_statics, &v1_request);
  NVARCHSIM_CHECK_MSG(failures, v1_built.is_ok(), describe(v1_built));
  if (v1_built.is_ok()) {
    for (std::size_t event = 0; event < v1_request.events.size(); ++event) {
      if (v1_request.events[event].event.kind == EventKind::MemcpyHtoD) {
        v1_request.events[event].event.memcpy.offset = 1;
        v1_request.events[event].event.memcpy.length -= 1;
        break;
      }
    }
    const Status v1_refused =
        nvarchsim::trace::write_v1_container(v1_request, &bytes);
    NVARCHSIM_CHECK_MSG(failures,
                        is_error(v1_refused, ids::kIntegrity),
                        describe(v1_refused));
  }
}

// Step 1 through step 6 of spec-01 s.7.5, over the two encodings of one run,
// under both block index selections. The operand records are left out: the same
// stream in a v1 container is a container the v1 reader refuses, and the
// procedure compares what two readers deliver rather than what one refuses.
void check_conformance(Failures& failures, const ConfigTree& config, std::uint8_t block_index) {
  StaticTableStorage v1_statics;
  V1WriteRequest v1_request;
  const Status v1_built = nvarchsim::test::build_sample_request(0, &v1_statics, &v1_request);
  NVARCHSIM_CHECK_MSG(failures, v1_built.is_ok(), describe(v1_built));
  std::vector<std::uint8_t> v1_bytes;
  const Status v1_written = nvarchsim::trace::write_v1_container(v1_request, &v1_bytes);
  NVARCHSIM_CHECK_MSG(failures, v1_written.is_ok(), describe(v1_written));

  StaticTableStorage v2_statics;
  V2WriteRequest v2_request;
  // Seed 3 rather than seed 0, so the two containers are built from the tables
  // in different input orders. Canonical order is what makes them the same
  // tables, and a conformance run over one order would not say so.
  const Status v2_built = build_request(3, false, block_index, &v2_statics, &v2_request);
  NVARCHSIM_CHECK_MSG(failures, v2_built.is_ok(), describe(v2_built));
  std::vector<std::uint8_t> v2_bytes;
  const Status v2_written = nvarchsim::trace::write_v2_container(v2_request, &v2_bytes);
  NVARCHSIM_CHECK_MSG(failures, v2_written.is_ok(), describe(v2_written));
  if (!v1_written.is_ok() || !v2_written.is_ok()) {
    return;
  }

  V1Reader v1_reader(config);
  const Status v1_opened = v1_reader.open_bytes(v1_bytes, "v1 sample");
  NVARCHSIM_CHECK_MSG(failures, v1_opened.is_ok(), describe(v1_opened));
  V2Reader v2_reader(config);
  const Status v2_opened = v2_reader.open_bytes(v2_bytes, "v2 sample");
  NVARCHSIM_CHECK_MSG(failures, v2_opened.is_ok(), describe(v2_opened));
  if (!v1_opened.is_ok() || !v2_opened.is_ok()) {
    return;
  }

  std::string difference;
  NVARCHSIM_CHECK_MSG(failures,
                      nvarchsim::test::statics_equal(v1_reader.statics(), v2_reader.statics(),
                                                     &difference),
                      difference);

  DrainedTrace from_v1;
  DrainedTrace from_v2;
  std::string failure;
  NVARCHSIM_CHECK_MSG(failures, nvarchsim::test::drain(&v1_reader, &from_v1, &failure), failure);
  NVARCHSIM_CHECK_MSG(failures, nvarchsim::test::drain(&v2_reader, &from_v2, &failure), failure);
  NVARCHSIM_CHECK_MSG(failures, nvarchsim::test::drained_equal(from_v1, from_v2, &difference),
                      difference);
}

void check_conformance_observes_allocation_metadata(Failures& failures) {
  StaticTableStorage plain_statics;
  V2WriteRequest plain_request;
  NVARCHSIM_CHECK(failures,
                  nvarchsim::test::build_v2_sample_request(
                      0, false, v2::kStageNull, &plain_statics, &plain_request).is_ok());
  StaticTableStorage metadata_statics;
  V2WriteRequest metadata_request;
  NVARCHSIM_CHECK(failures,
                  nvarchsim::test::build_v2_sample_request(
                      0, false, v2::kStageNull, &metadata_statics, &metadata_request, true).is_ok());
  std::string difference;
  NVARCHSIM_CHECK_MSG(
      failures,
      !nvarchsim::test::statics_equal(plain_statics.tables(), metadata_statics.tables(),
                                      &difference) &&
          difference.find("allocation") != std::string::npos,
      "allocation metadata produced no conformance difference: " + difference);
}

// spec-01 s.7.5 requires each reader to refuse the other encoding by version
// rather than to misread it. Both directions, because a reader that accepted
// the other's bytes would be found by whichever direction it accepted.
void check_cross_version(Failures& failures, const ConfigTree& config) {
  StaticTableStorage v1_statics;
  V1WriteRequest v1_request;
  const Status v1_built = nvarchsim::test::build_sample_request(0, &v1_statics, &v1_request);
  NVARCHSIM_CHECK_MSG(failures, v1_built.is_ok(), describe(v1_built));
  std::vector<std::uint8_t> v1_bytes;
  NVARCHSIM_CHECK(failures, nvarchsim::trace::write_v1_container(v1_request, &v1_bytes).is_ok());

  StaticTableStorage v2_statics;
  V2WriteRequest v2_request;
  NVARCHSIM_CHECK(
      failures, build_request(0, true, v2::kBlockIndexSorted, &v2_statics, &v2_request).is_ok());
  std::vector<std::uint8_t> v2_bytes;
  NVARCHSIM_CHECK(failures, nvarchsim::trace::write_v2_container(v2_request, &v2_bytes).is_ok());

  V1Reader v1_over_v2(config);
  const Status refused_v2 = v1_over_v2.open_bytes(v2_bytes, "v2 sample");
  NVARCHSIM_CHECK_MSG(failures, is_error(refused_v2, ids::kUnsupportedVersion),
                      describe(refused_v2));

  V2Reader v2_over_v1(config);
  const Status refused_v1 = v2_over_v1.open_bytes(v1_bytes, "v1 sample");
  NVARCHSIM_CHECK_MSG(failures, is_error(refused_v1, ids::kUnsupportedVersion),
                      describe(refused_v1));
}

// Every warp's run, retrieved through the index rather than by scanning. Shared
// by the committed section 8 row below and by the stage sweep, so that the two
// compare the same thing and a stage that broke retrieval could not pass one by
// being checked more loosely than the other.
void retrieve_by_index(Failures& failures, V2Reader* reader, DrainedTrace* out) {
  for (WarpHandle handle = 0; handle < reader->warp_count(); ++handle) {
    std::uint64_t block_offset = 0;
    std::uint64_t stream_offset = 0;
    const Status located = reader->warp_location(handle, &block_offset, &stream_offset);
    NVARCHSIM_CHECK_MSG(failures, located.is_ok(), describe(located));
    NVARCHSIM_CHECK(failures, block_offset != 0 && stream_offset > block_offset);

    nvarchsim::trace::WarpCursor cursor;
    const Status sought = reader->seek_warp(handle, &cursor);
    NVARCHSIM_CHECK_MSG(failures, sought.is_ok(), describe(sought));
    if (!sought.is_ok()) {
      continue;
    }
    const std::string key = nvarchsim::test::warp_key_text(reader->warp_key(handle));
    // The same capacities the sequential drain uses, and for the same reason
    // stated at nvarchsim::test::drain: each is the smallest the format admits
    // and no smaller. 32 is a warp's lanes and what
    // trace.reader.max_addresses_per_record ships as; 192 is v2::kOperandLanes
    // times the six that validate_static_tables holds a region's operand_count
    // at. Smaller than that is not a stricter test of the resume path, it is a
    // drain that ends at NVTRC-E-LIMIT-EXCEEDED on the first record wider than
    // the capacity, which is what indexed retrieval over a real container meets.
    nvarchsim::trace::TraceEvent events[3];
    nvarchsim::trace::LaneAddress addrs[32];
    nvarchsim::trace::LaneOperand operands[192];
    for (;;) {
      nvarchsim::trace::EventBatch batch;
      batch.events = events;
      batch.event_capacity = sizeof(events) / sizeof(events[0]);
      batch.event_count = 0;
      batch.addrs = addrs;
      batch.addr_capacity = sizeof(addrs) / sizeof(addrs[0]);
      batch.addr_count = 0;
      batch.operands = operands;
      batch.operand_capacity = sizeof(operands) / sizeof(operands[0]);
      batch.operand_count = 0;
      const Status stepped = reader->next_in_warp(&cursor, &batch);
      NVARCHSIM_CHECK_MSG(failures, stepped.is_ok(), describe(stepped));
      if (!stepped.is_ok() || batch.event_count == 0) {
        break;
      }
      for (std::size_t i = 0; i < batch.event_count; ++i) {
        const nvarchsim::trace::TraceEvent& event = batch.events[i];
        DrainedTrace::WarpEvent held;
        held.event = event;
        if (event.kind == EventKind::Instruction) {
          for (std::size_t a = 0; a < event.instruction.addr_count; ++a) {
            held.addrs.push_back(batch.addrs[event.instruction.addr_first + a]);
          }
        } else if (event.kind == EventKind::SpinloopOperand) {
          for (std::size_t o = 0; o < event.spinloop_operand.operand_count; ++o) {
            held.operands.push_back(batch.operands[event.spinloop_operand.operand_first + o]);
          }
        }
        out->by_warp[key].push_back(held);
      }
    }
  }
}

// The committed row of spec-01 section 8: what the index retrieves agrees with
// what a linear scan delivers. Both sides come from the same container and the
// same reader, so a disagreement is between the two access modes and not
// between two containers.
void check_indexed_access(Failures& failures, const ConfigTree& config) {
  StaticTableStorage statics;
  V2WriteRequest request;
  NVARCHSIM_CHECK(failures,
                  build_request(0, true, v2::kBlockIndexSorted, &statics, &request).is_ok());
  std::vector<std::uint8_t> bytes;
  NVARCHSIM_CHECK(failures, nvarchsim::trace::write_v2_container(request, &bytes).is_ok());

  V2Reader reader(config);
  const Status opened = reader.open_bytes(bytes, "v2 sample");
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), describe(opened));
  if (!opened.is_ok()) {
    return;
  }
  NVARCHSIM_CHECK(failures, reader.supports_warp_access());
  NVARCHSIM_CHECK(failures, reader.block_count() > 1);
  NVARCHSIM_CHECK(failures, reader.warp_count() == request.warp_keys.size());

  DrainedTrace sequential;
  std::string failure;
  NVARCHSIM_CHECK_MSG(failures, nvarchsim::test::drain(&reader, &sequential, &failure), failure);

  DrainedTrace indexed;
  retrieve_by_index(failures, &reader, &indexed);

  DrainedTrace scanned;
  scanned.by_warp = sequential.by_warp;
  std::string difference;
  NVARCHSIM_CHECK_MSG(failures, nvarchsim::test::drained_equal(scanned, indexed, &difference),
                      difference);

  // A cursor the reader never filled names block 0, and no warp's run is there.
  nvarchsim::trace::WarpCursor blank;
  for (std::size_t w = 0; w < 8; ++w) {
    blank.reader_state[w] = 0;
  }
  nvarchsim::trace::TraceEvent one_event;
  nvarchsim::trace::LaneAddress one_addr;
  nvarchsim::trace::LaneOperand one_operand;
  nvarchsim::trace::EventBatch batch;
  batch.events = &one_event;
  batch.event_capacity = 1;
  batch.event_count = 0;
  batch.addrs = &one_addr;
  batch.addr_capacity = 1;
  batch.addr_count = 0;
  batch.operands = &one_operand;
  batch.operand_capacity = 1;
  batch.operand_count = 0;
  const Status blank_cursor = reader.next_in_warp(&blank, &batch);
  NVARCHSIM_CHECK_MSG(failures, is_error(blank_cursor, ids::kIntegrity), describe(blank_cursor));
  NVARCHSIM_CHECK(failures, batch.event_count == 0);
}

// The other side of plan-l3-smcore AC-9's comparison. A v2 container written
// with the block index stage null is a stream, and the reader has to say so
// rather than build an index of its own from what it scanned.
void check_index_null(Failures& failures, const ConfigTree& config) {
  StaticTableStorage statics;
  V2WriteRequest request;
  NVARCHSIM_CHECK(failures, build_request(0, true, v2::kStageNull, &statics, &request).is_ok());
  std::vector<std::uint8_t> bytes;
  NVARCHSIM_CHECK(failures, nvarchsim::trace::write_v2_container(request, &bytes).is_ok());

  V2Reader reader(config);
  const Status opened = reader.open_bytes(bytes, "v2 sample, index null");
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), describe(opened));
  if (!opened.is_ok()) {
    return;
  }
  NVARCHSIM_CHECK(failures, !reader.supports_warp_access());
  NVARCHSIM_CHECK(failures, reader.block_count() == 0);
  NVARCHSIM_CHECK(failures, reader.warp_count() == request.warp_keys.size());

  // The same events as the indexed container, which is what makes the two
  // selections a stage and not a format: the file differs in the bytes a stage
  // produced and not in what the reader had to know to parse it.
  DrainedTrace read_back;
  std::string failure;
  NVARCHSIM_CHECK_MSG(failures, nvarchsim::test::drain(&reader, &read_back, &failure), failure);
  std::string difference;
  NVARCHSIM_CHECK_MSG(failures,
                      nvarchsim::test::drained_equal(as_drained(request), read_back, &difference),
                      difference);

  nvarchsim::trace::WarpCursor cursor;
  const Status sought = reader.seek_warp(0, &cursor);
  NVARCHSIM_CHECK_MSG(failures, is_error(sought, ids::kAccessModeUnavailable), describe(sought));

  nvarchsim::trace::TraceEvent one_event;
  nvarchsim::trace::LaneAddress one_addr;
  nvarchsim::trace::LaneOperand one_operand;
  nvarchsim::trace::EventBatch batch;
  batch.events = &one_event;
  batch.event_capacity = 1;
  batch.event_count = 0;
  batch.addrs = &one_addr;
  batch.addr_capacity = 1;
  batch.addr_count = 0;
  batch.operands = &one_operand;
  batch.operand_capacity = 1;
  batch.operand_count = 0;
  const Status stepped = reader.next_in_warp(&cursor, &batch);
  NVARCHSIM_CHECK_MSG(failures, is_error(stepped, ids::kAccessModeUnavailable), describe(stepped));
  // spec-01 section 5: the diagnostic exists so that an empty batch is never
  // what a caller has to interpret.
  NVARCHSIM_CHECK(failures, batch.event_count == 0);

  const Status refused = reader.warp_location(0, nullptr, nullptr);
  NVARCHSIM_CHECK_MSG(failures, is_error(refused, ids::kAccessModeUnavailable), describe(refused));
}

// A container on disk, read through open(). The bytes reach the reader by a
// different path than open_bytes takes, and it is the path a run uses.
void check_file_path(Failures& failures, const ConfigTree& config, const std::string& scratch) {
  StaticTableStorage statics;
  V2WriteRequest request;
  if (!build_request(0, true, v2::kBlockIndexSorted, &statics, &request).is_ok()) {
    return;
  }
  std::vector<std::uint8_t> bytes;
  if (!nvarchsim::trace::write_v2_container(request, &bytes).is_ok()) {
    return;
  }
  const std::string path = scratch + "/sample-v2.nvtrc";
  std::FILE* file = std::fopen(path.c_str(), "wb");
  NVARCHSIM_CHECK(failures, file != nullptr);
  if (file == nullptr) {
    return;
  }
  std::fwrite(bytes.data(), 1, bytes.size(), file);
  std::fclose(file);

  V2Reader reader(config);
  const Status opened = reader.open(path);
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), describe(opened));
  NVARCHSIM_CHECK(failures, reader.supports_warp_access());

  V2Reader missing(config);
  const Status absent = missing.open(scratch + "/no-such-container.nvtrc");
  NVARCHSIM_CHECK_MSG(failures, is_error(absent, ids::kFileUnreadable), describe(absent));
}

// Two non-monotonic address lists in the same indexed frame. Only the
// distance from the smallest offset has to fit in 32 bits. Crossing that
// boundary by one byte must preserve all 64 bits through the explicit path.
void check_relative_offset_boundary(Failures& failures, const ConfigTree& config) {
  auto program = nvarchsim::test::sample_program();
  program.allocations[0].length = 1ull << 36;
  StaticTableStorage statics;
  const Status built = nvarchsim::test::build_statics(program, 0, &statics);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), describe(built));
  if (!built.is_ok()) return;

  const auto poll = nvarchsim::test::sample_static_id(statics.tables(), "spin_consumer", 0x30);
  std::uint64_t sizes[2] = {};
  for (std::size_t variant = 0; variant < 2; ++variant) {
    V2WriteRequest request = {};
    request.statics = &statics;
    request.events = nvarchsim::test::sample_events(statics.tables(), &request.warp_keys);
    request.stages.block_index = v2::kBlockIndexSorted;
    request.warps_per_block = 2;
    std::uint64_t base = 1ull << 33;
    for (auto& held : request.events) {
      if (held.event.kind != EventKind::Instruction ||
          held.event.instruction.static_id != poll) continue;
      auto& row = held.event.instruction;
      row.active_mask = row.predicate_mask = 0x80080009u;
      row.addr_count = 4;
      held.addrs = {{0, 1, base + 12}, {3, 1, base},
                    {19, 1, base + 0xffffffffull + variant}, {31, 1, base + 4}};
      base += 128;
    }
    std::vector<std::uint8_t> bytes;
    const Status written = nvarchsim::trace::write_v2_container(request, &bytes);
    NVARCHSIM_CHECK_MSG(failures, written.is_ok(), describe(written));
    if (!written.is_ok()) return;
    V2Reader reader(config);
    const Status opened = reader.open_bytes(bytes, "relative offset boundary");
    NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), describe(opened));
    if (!opened.is_ok()) return;
    DrainedTrace expected;
    expected.by_warp = as_drained(request).by_warp;
    DrainedTrace retrieved;
    retrieve_by_index(failures, &reader, &retrieved);
    std::string difference;
    NVARCHSIM_CHECK_MSG(failures,
                        nvarchsim::test::drained_equal(expected, retrieved, &difference),
                        difference);
    sizes[variant] = reader.performance_stats().compact_decoded_bytes;
  }
  // Both descriptors have the same size. Each of the eight lanes saves
  // the lane, reserved byte, allocation ID, and the upper four offset bytes.
  NVARCHSIM_CHECK(failures, sizes[1] == sizes[0] + 8 * 8);
}

// Every admitted selection of the three byte-changing stages, over both block
// index selections. What is checked for each is the whole obligation spec-01
// s.7.2 and s.7.5 put on a stage:
//
//   the bytes  stage_inverse of the stored container is the null-stage container
//              of the same request byte for byte. This is
//              the exact-equality obligation of spec-01 s.2 -- not an equivalent
//              record stream, the same bytes -- and it is what makes a stage a
//              re-encoding rather than a second format
//   the trace  the reader delivers the events the request was built from, so
//              step 2 through step 6 of the s.7.5 procedure hold under the
//              selection and not only under the null one
//   the index  spec-01 section 8's row again: indexed retrieval agrees with the
//              linear scan under every selection, which is what "the stages
//              preserve the index" means as something a run can fail
//
// The sweep is a loop over the stated sets rather than a chosen handful. The
// three stages are independent by construction and a combination that broke one
// of them -- a transformation that decoded correctly only when the decomposition
// was also selected, a compressor that spanned two frames -- would be invisible
// to any subset that did not contain it.
void check_stage_selections(Failures& failures, const ConfigTree& config,
                            std::uint8_t block_index) {
  StaticTableStorage statics;
  V2WriteRequest request;
  NVARCHSIM_CHECK(failures, build_request(0, true, block_index, &statics, &request).is_ok());
  bool made_non_affine = false;
  bool made_mixed_allocation = false;
  for (std::size_t i = 0; i < request.events.size(); ++i) {
    if (request.events[i].event.kind != EventKind::Instruction ||
        request.events[i].addrs.size() != 4) {
      continue;
    }
    if (!made_non_affine) {
      // Keep a valid ascending lane list while making its offsets non-affine.
      request.events[i].addrs[2].offset = 16;
      request.events[i].addrs[3].offset = 20;
      made_non_affine = true;
      continue;
    }
    if (!made_mixed_allocation) {
      // Shared-memory bounds do not use allocation identity, so this remains a
      // valid event while requiring the explicit mixed-allocation form.
      request.events[i].addrs[2].allocation_id = 0;
      made_mixed_allocation = true;
      break;
    }
  }
  NVARCHSIM_CHECK(failures, made_non_affine && made_mixed_allocation);
  const DrainedTrace expected = as_drained(request);

  std::vector<std::uint8_t> canonical;
  NVARCHSIM_CHECK(failures, nvarchsim::trace::write_v2_container(request, &canonical).is_ok());

  for (std::uint8_t d = v2::kStageNull; d <= v2::kDecomposeFour; ++d) {
    for (std::uint8_t t = v2::kStageNull; t <= v2::kTransformAll; ++t) {
      for (std::uint8_t c = v2::kStageNull; c <= v2::kCompressorZstd; ++c) {
        const std::string named = "D" + std::to_string(d) + " T" + std::to_string(t) + " C" +
                                  std::to_string(c) + " index" + std::to_string(block_index);
        request.stages.substream_decomposition = d;
        request.stages.substream_transformation = t;
        request.stages.generic_compressor = c;
        std::vector<std::uint8_t> stored;
        const Status written = nvarchsim::trace::write_v2_container(request, &stored);
        NVARCHSIM_CHECK_MSG(failures, written.is_ok(), named + ": " + describe(written));
        if (!written.is_ok()) {
          continue;
        }

        std::vector<std::uint8_t> rebuilt;
        const Status inverted = v2::stage_inverse(stored, &rebuilt);
        NVARCHSIM_CHECK_MSG(failures, inverted.is_ok(), named + ": " + describe(inverted));
        if (inverted.is_ok()) {
          NVARCHSIM_CHECK_MSG(failures, rebuilt == canonical,
                              named + ": the inverse did not reproduce the null-stage container");
        }

        V2Reader reader(config);
        const Status opened = reader.open_bytes(stored, named);
        NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), named + ": " + describe(opened));
        if (!opened.is_ok()) {
          continue;
        }
        std::string difference;
        NVARCHSIM_CHECK_MSG(
            failures, nvarchsim::test::statics_equal(statics.tables(), reader.statics(),
                                                     &difference),
            named + ": " + difference);
        DrainedTrace read_back;
        std::string failure;
        NVARCHSIM_CHECK_MSG(failures, nvarchsim::test::drain(&reader, &read_back, &failure),
                            named + ": " + failure);
        NVARCHSIM_CHECK_MSG(failures,
                            nvarchsim::test::drained_equal(expected, read_back, &difference),
                            named + ": " + difference);

        const bool indexed = block_index != v2::kStageNull;
        NVARCHSIM_CHECK_MSG(failures, reader.supports_warp_access() == indexed, named);
        if (!indexed) {
          continue;
        }
        const nvarchsim::trace::TraceReaderStats reader_stats =
            reader.performance_stats();
        const bool transient_canonical_expected =
            d == v2::kStageNull && t == v2::kStageNull &&
            c != v2::kStageNull;
        NVARCHSIM_CHECK_MSG(
            failures, reader_stats.canonical_bytes_materialized == 0, named);
        NVARCHSIM_CHECK_MSG(
            failures,
            (reader_stats.peak_canonical_bytes_materialized != 0) ==
                transient_canonical_expected,
            named);
        NVARCHSIM_CHECK_MSG(failures, reader.block_count() > 1, named);
        DrainedTrace retrieved;
        retrieve_by_index(failures, &reader, &retrieved);
        DrainedTrace scanned;
        scanned.by_warp = read_back.by_warp;
        NVARCHSIM_CHECK_MSG(failures,
                            nvarchsim::test::drained_equal(scanned, retrieved, &difference),
                            named + ": " + difference);
      }
    }
  }
}

// Frame encoding runs on host workers once the canonical dynamic section is
// large enough to amortise them. Completion order is deliberately unspecified;
// the writer still has one canonical frame order, so two schedules over one
// request must produce exactly the same bytes.
void check_parallel_encoding_is_deterministic(Failures& failures) {
  StaticTableStorage statics;
  V2WriteRequest request;
  const Status built = build_request(0, false, v2::kBlockIndexSorted, &statics, &request);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), describe(built));
  if (!built.is_ok()) {
    return;
  }

  const std::vector<V1Event> sample = request.events;
  request.events.clear();
  constexpr std::uint32_t kRepeats = 16384;
  request.events.reserve(sample.size() * kRepeats);
  for (std::size_t i = 0; i < sample.size(); ++i) {
    const V1Event& held = sample[i];
    if (held.event.kind != EventKind::Instruction) {
      request.events.push_back(held);
      continue;
    }
    for (std::uint32_t repeat = 0; repeat < kRepeats; ++repeat) {
      V1Event copy = held;
      copy.event.instruction.warp_ordinal =
          held.event.instruction.warp_ordinal * kRepeats + repeat;
      if (!copy.addrs.empty()) {
        const nvarchsim::trace::LaneAddress first = copy.addrs[0];
        const std::uint64_t executing = copy.event.instruction.active_mask &
                                        copy.event.instruction.predicate_mask;
        copy.addrs.clear();
        for (std::uint8_t lane = 0; lane < 32; ++lane) {
          if ((executing & (1ull << lane)) == 0) {
            continue;
          }
          nvarchsim::trace::LaneAddress address = first;
          address.lane = lane;
          address.offset = first.offset + static_cast<std::uint64_t>(lane) * 4u;
          copy.addrs.push_back(address);
        }
      }
      request.events.push_back(std::move(copy));
    }
  }
  request.warps_per_block = 1;

  std::vector<std::uint8_t> canonical;
  const Status canonical_written = nvarchsim::trace::write_v2_container(request, &canonical);
  NVARCHSIM_CHECK_MSG(failures, canonical_written.is_ok(), describe(canonical_written));
  NVARCHSIM_CHECK_MSG(failures, canonical.size() > (static_cast<std::size_t>(24u) << 20),
                      "the worker determinism fixture no longer reaches the parallel threshold");

  request.stages.substream_decomposition = v2::kDecomposeFour;
  request.stages.substream_transformation = v2::kTransformAll;
  request.stages.generic_compressor = v2::kCompressorZstd;

  std::vector<std::uint8_t> first;
  std::vector<std::uint8_t> second;
  const Status first_written = nvarchsim::trace::write_v2_container(request, &first);
  const Status second_written = nvarchsim::trace::write_v2_container(request, &second);
  NVARCHSIM_CHECK_MSG(failures, first_written.is_ok(), describe(first_written));
  NVARCHSIM_CHECK_MSG(failures, second_written.is_ok(), describe(second_written));
  NVARCHSIM_CHECK_MSG(failures, first == second,
                      "two worker schedules produced different v2 container bytes");

  std::vector<std::uint8_t> rebuilt;
  const Status inverted = v2::stage_inverse(first, &rebuilt);
  NVARCHSIM_CHECK_MSG(failures, inverted.is_ok(), describe(inverted));
  if (inverted.is_ok()) {
    NVARCHSIM_CHECK_MSG(failures, rebuilt == canonical,
                        "parallel stages did not invert to the canonical container");
  }
}

// A writer that produced a container its own reader refuses would put the
// refusal at the far end of a run rather than at the point the request was
// made. Every stage of spec-01 s.7.2 has a stated set of selections; a value
// outside one is refused before a byte is written, at the first value past each
// set's end.
void check_unimplemented_stage_refused(Failures& failures) {
  StaticTableStorage statics;
  V2WriteRequest request;
  NVARCHSIM_CHECK(failures,
                  build_request(0, false, v2::kBlockIndexSorted, &statics, &request).is_ok());
  std::vector<std::uint8_t> bytes;

  const std::uint8_t past_the_end[4] = {v2::kDecomposeFour + 1u, v2::kTransformAll + 1u,
                                        v2::kCompressorZstd + 1u, v2::kBlockIndexSorted + 1u};
  std::uint8_t* field[4] = {&request.stages.substream_decomposition,
                            &request.stages.substream_transformation,
                            &request.stages.generic_compressor, &request.stages.block_index};
  for (std::size_t s = 0; s < 4; ++s) {
    const std::uint8_t held = *field[s];
    *field[s] = past_the_end[s];
    const Status refused = nvarchsim::trace::write_v2_container(request, &bytes);
    NVARCHSIM_CHECK_MSG(failures, is_error(refused, ids::kReservedValue), describe(refused));
    *field[s] = held;
  }

  request.target_id = 99;
  const Status unsupported_target =
      nvarchsim::trace::write_v2_container(request, &bytes);
  NVARCHSIM_CHECK_MSG(
      failures, is_error(unsupported_target, ids::kDecoderUnavailable),
      describe(unsupported_target));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 6) {
    std::fprintf(
        stderr, "usage: %s <trace_reader> <trace_reader_sm80> <trace_v2_writer> "
                "<trace_reader_sm120> <scratch>\n",
        argv[0]);
    return 2;
  }
  const std::string scratch = argv[5];
  Failures failures;
  Status reader_loaded;
  const ConfigTree reader_config = load_one(argv[1], &reader_loaded);
  NVARCHSIM_CHECK_MSG(failures, reader_loaded.is_ok(), describe(reader_loaded));
  Status sm80_reader_loaded;
  const ConfigTree sm80_reader_config = load_one(argv[2], &sm80_reader_loaded);
  NVARCHSIM_CHECK_MSG(failures, sm80_reader_loaded.is_ok(),
                      describe(sm80_reader_loaded));
  Status writer_loaded;
  const ConfigTree writer_config = load_one(argv[3], &writer_loaded);
  NVARCHSIM_CHECK_MSG(failures, writer_loaded.is_ok(), describe(writer_loaded));
  Status sm120_loaded;
  const ConfigTree sm120_config = load_one(argv[4], &sm120_loaded);
  NVARCHSIM_CHECK_MSG(failures, sm120_loaded.is_ok(), describe(sm120_loaded));

  if (writer_loaded.is_ok()) {
    check_write_options(failures, writer_config);
  }
  if (reader_loaded.is_ok()) {
    check_round_trip(failures, reader_config, nvarchsim::trace::kTargetSm89);
    check_mixed_function_targets(failures, reader_config);
    check_same_name_different_target_functions(failures);
    check_unused_footer_is_ignored(failures, reader_config);
    check_memcpy_offsets(failures, reader_config);
    check_conformance(failures, reader_config, v2::kBlockIndexSorted);
    check_conformance(failures, reader_config, v2::kStageNull);
    check_cross_version(failures, reader_config);
    check_indexed_access(failures, reader_config);
    check_relative_offset_boundary(failures, reader_config);
    check_index_null(failures, reader_config);
    check_stage_selections(failures, reader_config, v2::kBlockIndexSorted);
    check_stage_selections(failures, reader_config, v2::kStageNull);
    check_file_path(failures, reader_config, scratch);
  }
  if (sm80_reader_loaded.is_ok()) {
    check_round_trip(failures, sm80_reader_config, nvarchsim::trace::kTargetSm80);
  }
  if (sm120_loaded.is_ok()) {
    check_sm120_round_trip(failures, sm120_config);
  }
  check_parallel_encoding_is_deterministic(failures);
  check_conformance_observes_allocation_metadata(failures);
  check_unimplemented_stage_refused(failures);
  return failures.report("trace-v2-container");
}
