// The v1 reader, against the writer of the same encoding.
//
// The two checks that matter are the two halves of spec-01 s.7.5 with the
// encoding step in between: the bytes a reader produces when it re-encodes what
// it read, and the logical events it hands out compared against the ones the
// writer was given. The first would pass on its own for a reader and a writer
// that shared a misreading of the format, which is what the literal wire
// vectors in v1_writer_test.cpp are for; the second would pass on its own for a
// pair that agreed on the schema and disagreed about the bytes.
//
// The limits come from the shipped config/trace_reader.txt, passed in by CMake,
// so a change to that file that put a bound below what this project's own
// sample needs fails here rather than on a trace someone is waiting for.

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "check.h"
#include "conformance.h"
#include "sample_program.h"
#include "support/config_tree.h"
#include "support/diagnostic.h"
#include "support/status.h"
#include "trace/v1_layout.h"
#include "trace/v1_reader.h"
#include "trace/v1_writer.h"

namespace {

namespace ids = nvarchsim::support::diagnostic_id;
using nvarchsim::support::ConfigTree;
using nvarchsim::support::Status;
using nvarchsim::test::DrainedTrace;
using nvarchsim::test::Failures;
using nvarchsim::trace::EventKind;
using nvarchsim::trace::StaticTableStorage;
using nvarchsim::trace::V1Event;
using nvarchsim::trace::V1Reader;
using nvarchsim::trace::V1WriteRequest;
using nvarchsim::trace::WarpKey;

bool is_error(const Status& status, const char* identifier) {
  return !status.is_ok() && std::string(status.identifier()) == std::string(identifier);
}

std::string describe(const Status& status) {
  if (status.is_ok()) {
    return "ok";
  }
  return std::string(status.identifier()) + ": " + status.detail();
}

ConfigTree load_one(const std::string& path, Status* status) {
  std::vector<std::string> paths;
  paths.push_back(path);
  ConfigTree tree;
  *status = nvarchsim::support::load_config(paths, &tree);
  return tree;
}

std::string write_config(const std::string& directory, const std::string& name,
                         const std::string& body) {
  const std::string path = directory + "/" + name;
  std::FILE* file = std::fopen(path.c_str(), "wb");
  if (file != nullptr) {
    std::fwrite(body.data(), 1, body.size(), file);
    std::fclose(file);
  }
  return path;
}

// The seven keys with one of them replaced, so that a check about one bound
// does not silently also change another.
std::string config_body(const char* key, std::uint64_t value) {
  struct Setting {
    const char* key;
    std::uint64_t value;
  };
  Setting settings[] = {
      {"trace.reader.max_function_count", 4096},
      {"trace.reader.max_allocation_count", 65536},
      {"trace.reader.max_instruction_rows", 1048576},
      {"trace.reader.max_record_length", 4096},
      {"trace.reader.max_addresses_per_record", 32},
      {"trace.reader.max_total_records", 1000000000},
      {"trace.reader.accepted_target_id", 1},
  };
  std::string body;
  for (std::size_t i = 0; i < sizeof(settings) / sizeof(settings[0]); ++i) {
    const bool replaced = std::string(settings[i].key) == std::string(key);
    body += settings[i].key;
    body += " = ";
    body += std::to_string(replaced ? value : settings[i].value);
    body += "\n";
  }
  return body;
}

// Reads a container back into the form the writer takes. The event's addr_first
// indexes the batch, so the addresses are copied out before the batch is
// refilled; that is the whole reason spec-01 s.3.7 has the caller own the side
// arrays.
bool read_stream(V1Reader* reader, std::vector<V1Event>* out, std::string* failure) {
  nvarchsim::trace::TraceEvent events[3];
  nvarchsim::trace::LaneAddress addrs[7];
  nvarchsim::trace::LaneOperand operands[2];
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

    const Status status = reader->next(&batch);
    if (!status.is_ok()) {
      *failure = describe(status);
      return false;
    }
    if (batch.event_count == 0) {
      return true;
    }
    for (std::size_t i = 0; i < batch.event_count; ++i) {
      V1Event held;
      held.event = batch.events[i];
      if (held.event.kind == EventKind::Instruction) {
        for (std::size_t a = 0; a < held.event.instruction.addr_count; ++a) {
          held.addrs.push_back(batch.addrs[held.event.instruction.addr_first + a]);
        }
      }
      out->push_back(held);
    }
  }
}

// The writer's input in the form the conformance procedure compares. Step 2 of
// s.7.5 buckets by warp key rather than by handle, which is what lets the two
// sides number their warps differently.
DrainedTrace drained_input(const V1WriteRequest& request) {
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

// Re-encodes what a reader read. Everything below comes from the reader and
// nothing from the request that produced the container, which is what makes the
// comparison a round trip rather than a rewrite of the original input.
Status rewrite(const V1Reader& reader, const std::vector<V1Event>& events,
               std::vector<std::uint8_t>* out) {
  V1WriteRequest request;
  request.statics = &reader.storage();
  request.producer_id = reader.facts().producer_id;
  request.producer_version = reader.facts().producer_version;
  for (std::size_t handle = 0; handle < reader.warp_count(); ++handle) {
    request.warp_keys.push_back(reader.warp_key(static_cast<std::uint32_t>(handle)));
  }
  request.events = events;
  return nvarchsim::trace::write_v1_container(request, out);
}

std::string first_difference(const std::vector<std::uint8_t>& a,
                             const std::vector<std::uint8_t>& b) {
  if (a.size() != b.size()) {
    return "lengths differ: " + std::to_string(a.size()) + " against " + std::to_string(b.size());
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) {
      return "byte " + std::to_string(i) + ": " + std::to_string(a[i]) + " against " +
             std::to_string(b[i]);
    }
  }
  return std::string();
}

// Written, read, rewritten. AC-3.
void check_round_trip(Failures& failures, const ConfigTree& config) {
  StaticTableStorage statics;
  V1WriteRequest request;
  const Status built = nvarchsim::test::build_sample_request(0, &statics, &request);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), describe(built));
  if (!built.is_ok()) {
    return;
  }
  std::vector<std::uint8_t> first;
  const Status written = nvarchsim::trace::write_v1_container(request, &first);
  NVARCHSIM_CHECK_MSG(failures, written.is_ok(), describe(written));
  if (!written.is_ok()) {
    return;
  }

  V1Reader reader(config);
  const Status opened = reader.open_bytes(first, "sample");
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), describe(opened));
  if (!opened.is_ok()) {
    return;
  }

  // What the container states about itself, against what went into it.
  NVARCHSIM_CHECK(failures, reader.facts().schema_version == 1);
  NVARCHSIM_CHECK(failures, reader.facts().target_id == nvarchsim::trace::v1::kTargetSm89);
  NVARCHSIM_CHECK(failures, reader.facts().producer_id == request.producer_id);
  NVARCHSIM_CHECK(failures, reader.facts().file_bytes == first.size());
  NVARCHSIM_CHECK(failures, reader.warp_count() == request.warp_keys.size());

  std::string failure;
  std::vector<V1Event> events;
  NVARCHSIM_CHECK_MSG(failures, read_stream(&reader, &events, &failure), failure);
  NVARCHSIM_CHECK_MSG(failures, events.size() == request.events.size(),
                      "read " + std::to_string(events.size()) + " events, wrote " +
                          std::to_string(request.events.size()));

  std::vector<std::uint8_t> second;
  const Status again = rewrite(reader, events, &second);
  NVARCHSIM_CHECK_MSG(failures, again.is_ok(), describe(again));
  NVARCHSIM_CHECK_MSG(failures, first_difference(first, second).empty(),
                      first_difference(first, second));

  // The other half: the schema, not the bytes. A reader is opened again rather
  // than rewound, because a reader that could only be drained once would
  // otherwise pass this by being drained once.
  V1Reader compared(config);
  NVARCHSIM_CHECK(failures, compared.open_bytes(first, "sample").is_ok());
  std::string difference;
  NVARCHSIM_CHECK_MSG(
      failures, nvarchsim::test::statics_equal(statics.tables(), compared.statics(), &difference),
      difference);
  DrainedTrace produced;
  NVARCHSIM_CHECK_MSG(failures, nvarchsim::test::drain(&compared, &produced, &failure), failure);
  const DrainedTrace expected = drained_input(request);
  NVARCHSIM_CHECK_MSG(failures, nvarchsim::test::drained_equal(expected, produced, &difference),
                      difference);
}

void check_unused_footer_is_ignored(Failures& failures, const ConfigTree& config) {
  StaticTableStorage statics;
  V1WriteRequest request;
  const Status built = nvarchsim::test::build_sample_request(0, &statics, &request);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), describe(built));
  if (!built.is_ok()) {
    return;
  }
  std::vector<std::uint8_t> bytes;
  const Status written = nvarchsim::trace::write_v1_container(request, &bytes);
  NVARCHSIM_CHECK_MSG(failures, written.is_ok(), describe(written));
  if (!written.is_ok()) {
    return;
  }
  const std::size_t footer = bytes.size() - nvarchsim::trace::v1::kFooterSize;
  bytes[footer + nvarchsim::trace::v1::kFooterUnused] = 0xA5;
  bytes[footer + nvarchsim::trace::v1::kFooterUnused +
        nvarchsim::trace::v1::kFooterUnusedBytes - 1] = 0x5A;

  V1Reader reader(config);
  const Status opened = reader.open_bytes(bytes, "v1 container with legacy footer payload");
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), describe(opened));
}

// A container on disk, read through open(). AC-3's artefact is a file, and the
// path that reads one is not the path the checks above take.
void check_file_path(Failures& failures, const ConfigTree& config, const std::string& scratch) {
  StaticTableStorage statics;
  V1WriteRequest request;
  if (!nvarchsim::test::build_sample_request(0, &statics, &request).is_ok()) {
    return;
  }
  std::vector<std::uint8_t> bytes;
  if (!nvarchsim::trace::write_v1_container(request, &bytes).is_ok()) {
    return;
  }
  const std::string path = scratch + "/sample.nvtrc";
  std::FILE* file = std::fopen(path.c_str(), "wb");
  NVARCHSIM_CHECK(failures, file != nullptr);
  if (file == nullptr) {
    return;
  }
  std::fwrite(bytes.data(), 1, bytes.size(), file);
  std::fclose(file);

  V1Reader reader(config);
  const Status opened = reader.open(path);
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), describe(opened));
  NVARCHSIM_CHECK(failures, reader.facts().file_bytes == bytes.size());
  NVARCHSIM_CHECK(failures, reader.facts().record_count > 0);

  V1Reader missing(config);
  const Status absent = missing.open(scratch + "/no-such-container.nvtrc");
  NVARCHSIM_CHECK_MSG(failures, is_error(absent, ids::kFileUnreadable), describe(absent));
  NVARCHSIM_CHECK(failures, !missing.status().is_ok());
}

// DR-0011: the bounds are the configuration's and never the file's. The same
// bytes open under one configuration and are refused under another, which is
// the only way to state that without asking the reader what it thinks its
// limits are. AC-4.
void check_limits_come_from_config(Failures& failures, const std::string& scratch) {
  StaticTableStorage statics;
  V1WriteRequest request;
  if (!nvarchsim::test::build_sample_request(0, &statics, &request).is_ok()) {
    return;
  }
  std::vector<std::uint8_t> bytes;
  if (!nvarchsim::trace::write_v1_container(request, &bytes).is_ok()) {
    return;
  }

  Status loaded;
  const ConfigTree generous =
      load_one(write_config(scratch, "generous.txt",
                            config_body("trace.reader.max_instruction_rows", 1048576)),
               &loaded);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), describe(loaded));
  V1Reader accepts(generous);
  NVARCHSIM_CHECK(failures, accepts.open_bytes(bytes, "sample").is_ok());

  const ConfigTree strict = load_one(
      write_config(scratch, "strict.txt", config_body("trace.reader.max_instruction_rows", 3)),
      &loaded);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), describe(loaded));
  V1Reader refuses(strict);
  const Status refused = refuses.open_bytes(bytes, "sample");
  NVARCHSIM_CHECK_MSG(failures, is_error(refused, ids::kLimitExceeded), describe(refused));
  NVARCHSIM_CHECK_MSG(failures, refused.detail().find("the configured bound is 3") !=
                                    std::string::npos,
                      refused.detail());

  // A bound that is not in the configuration is not a bound with a default. The
  // reader fails before it reads a byte, so a run cannot proceed under a limit
  // nobody stated.
  const ConfigTree incomplete =
      load_one(write_config(scratch, "incomplete.txt",
                            "trace.reader.max_function_count = 4096\n"
                            "trace.reader.accepted_target_id = 1\n"),
               &loaded);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), describe(loaded));
  V1Reader unstated(incomplete);
  const Status unusable = unstated.open_bytes(bytes, "sample");
  NVARCHSIM_CHECK_MSG(failures, is_error(unusable, ids::kConfigKeyMissing), describe(unusable));
}

// A reader that answers false to supports_warp_access fails both indexed calls
// and returns no batch, empty or otherwise. AC-4.
void check_access_mode(Failures& failures, const ConfigTree& config) {
  StaticTableStorage statics;
  V1WriteRequest request;
  if (!nvarchsim::test::build_sample_request(0, &statics, &request).is_ok()) {
    return;
  }
  std::vector<std::uint8_t> bytes;
  if (!nvarchsim::trace::write_v1_container(request, &bytes).is_ok()) {
    return;
  }
  V1Reader reader(config);
  NVARCHSIM_CHECK(failures, reader.open_bytes(bytes, "sample").is_ok());
  NVARCHSIM_CHECK(failures, !reader.supports_warp_access());

  nvarchsim::trace::WarpCursor cursor;
  for (std::size_t i = 0; i < 8; ++i) {
    cursor.reader_state[i] = 0xA5A5A5A5A5A5A5A5ull;
  }
  const Status sought = reader.seek_warp(0, &cursor);
  NVARCHSIM_CHECK_MSG(failures, is_error(sought, ids::kAccessModeUnavailable), describe(sought));
  NVARCHSIM_CHECK(failures, cursor.reader_state[0] == 0xA5A5A5A5A5A5A5A5ull);

  // The batch carries values no reader would produce. A reader that answered
  // with an empty batch would leave the counts at zero, and one that filled it
  // would leave them elsewhere; both are visible as a change.
  nvarchsim::trace::TraceEvent events[2];
  nvarchsim::trace::LaneAddress addrs[2];
  nvarchsim::trace::LaneOperand operands[2];
  nvarchsim::trace::EventBatch batch;
  batch.events = events;
  batch.event_capacity = 2;
  batch.event_count = 7;
  batch.addrs = addrs;
  batch.addr_capacity = 2;
  batch.addr_count = 9;
  batch.operands = operands;
  batch.operand_capacity = 2;
  batch.operand_count = 11;
  const Status stepped = reader.next_in_warp(&cursor, &batch);
  NVARCHSIM_CHECK_MSG(failures, is_error(stepped, ids::kAccessModeUnavailable), describe(stepped));
  NVARCHSIM_CHECK(failures, batch.event_count == 7);
  NVARCHSIM_CHECK(failures, batch.addr_count == 9);
  NVARCHSIM_CHECK(failures, batch.operand_count == 11);
}

// A configuration that accepts a target this build has no extractor for. The
// container states that target too, so the check is a lookup that fails and not
// a mismatch between the file and the configuration.
void check_decoder_unavailable(Failures& failures, const std::string& scratch) {
  StaticTableStorage statics;
  V1WriteRequest request;
  if (!nvarchsim::test::build_sample_request(0, &statics, &request).is_ok()) {
    return;
  }
  std::vector<std::uint8_t> bytes;
  if (!nvarchsim::trace::write_v1_container(request, &bytes).is_ok()) {
    return;
  }
  nvarchsim::trace::v1::store_u32(bytes.data() + nvarchsim::trace::v1::kHeaderTargetId, 5);

  Status loaded;
  const ConfigTree config = load_one(
      write_config(scratch, "other-target.txt", config_body("trace.reader.accepted_target_id", 5)),
      &loaded);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), describe(loaded));
  V1Reader reader(config);
  const Status opened = reader.open_bytes(bytes, "sample");
  NVARCHSIM_CHECK_MSG(failures, is_error(opened, ids::kDecoderUnavailable), describe(opened));
}

void check_sm120_round_trip(Failures& failures, const std::string& scratch) {
  StaticTableStorage statics;
  V1WriteRequest request;
  const Status built = nvarchsim::test::build_sample_request(
      0, &statics, &request, nvarchsim::trace::kTargetSm120);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), describe(built));
  if (!built.is_ok()) return;
  NVARCHSIM_CHECK(failures,
                  statics.tables().target_id == nvarchsim::trace::kTargetSm120);
  std::vector<std::uint8_t> bytes;
  const Status written = nvarchsim::trace::write_v1_container(request, &bytes);
  NVARCHSIM_CHECK_MSG(failures, written.is_ok(), describe(written));
  if (!written.is_ok()) return;

  Status loaded;
  const ConfigTree config = load_one(
      write_config(scratch, "sm120-target.txt",
                   config_body("trace.reader.accepted_target_id",
                               nvarchsim::trace::kTargetSm120)),
      &loaded);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), describe(loaded));
  if (!loaded.is_ok()) return;
  V1Reader reader(config);
  const Status opened = reader.open_bytes(bytes, "sm120-sample");
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), describe(opened));
  if (opened.is_ok()) {
    NVARCHSIM_CHECK(failures,
                    reader.facts().target_id == nvarchsim::trace::kTargetSm120);
  }
}

// A batch too small to hold the record in front of it. Returning ok with no
// events is what a reader does at the end of the stream, so a reader that did
// it here would drop the rest of the trace and report success.
void check_batch_too_small(Failures& failures, const ConfigTree& config) {
  StaticTableStorage statics;
  V1WriteRequest request;
  if (!nvarchsim::test::build_sample_request(0, &statics, &request).is_ok()) {
    return;
  }
  std::vector<std::uint8_t> bytes;
  if (!nvarchsim::trace::write_v1_container(request, &bytes).is_ok()) {
    return;
  }
  V1Reader reader(config);
  NVARCHSIM_CHECK(failures, reader.open_bytes(bytes, "sample").is_ok());

  nvarchsim::trace::TraceEvent events[4];
  nvarchsim::trace::LaneAddress addrs[1];
  nvarchsim::trace::LaneOperand operands[1];
  Status last = Status::ok();
  for (std::size_t round = 0; round < 64 && last.is_ok(); ++round) {
    nvarchsim::trace::EventBatch batch;
    batch.events = events;
    batch.event_capacity = 4;
    batch.event_count = 0;
    batch.addrs = addrs;
    batch.addr_capacity = 1;
    batch.addr_count = 0;
    batch.operands = operands;
    batch.operand_capacity = 1;
    batch.operand_count = 0;
    last = reader.next(&batch);
    if (last.is_ok() && batch.event_count == 0) {
      break;
    }
  }
  // The sample's first shared-memory read carries four addresses and one slot
  // is one, so the drain cannot complete and must say so.
  NVARCHSIM_CHECK_MSG(failures, is_error(last, ids::kLimitExceeded), describe(last));

  V1Reader zero(config);
  NVARCHSIM_CHECK(failures, zero.open_bytes(bytes, "sample").is_ok());
  nvarchsim::trace::EventBatch empty;
  empty.events = events;
  empty.event_capacity = 0;
  empty.event_count = 0;
  empty.addrs = addrs;
  empty.addr_capacity = 0;
  empty.addr_count = 0;
  empty.operands = operands;
  empty.operand_capacity = 0;
  empty.operand_count = 0;
  const Status nothing = zero.next(&empty);
  NVARCHSIM_CHECK_MSG(failures, is_error(nothing, ids::kLimitExceeded), describe(nothing));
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
  if (loaded.is_ok()) {
    check_round_trip(failures, config);
    check_unused_footer_is_ignored(failures, config);
    check_file_path(failures, config, scratch);
    check_access_mode(failures, config);
    check_batch_too_small(failures, config);
  }
  check_limits_come_from_config(failures, scratch);
  check_decoder_unavailable(failures, scratch);
  check_sm120_round_trip(failures, scratch);
  return failures.report("trace-v1-reader");
}
