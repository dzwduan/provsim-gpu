#ifndef NVARCHSIM_TRACE_V1_WRITER_H
#define NVARCHSIM_TRACE_V1_WRITER_H

#include <cstdint>
#include <vector>

#include "support/status.h"
#include "trace/static_tables.h"
#include "trace/trace_seam.h"
#include "trace/v1_layout.h"

// The v1 writer. It takes the schema of spec-01 section 3 and produces the
// bytes of section 4, and it is the only thing in this project that produces
// them.
//
// It is a free function over a request and not a class with a session, because
// a container is written in one pass from tables that are already complete:
// canonical order fixes every identifier before the first record is written, so
// there is no state to carry between calls and nothing a half-written container
// could usefully be. DR-0011 records the cost of that -- a streaming producer
// must make a prepass or spool -- and pays it here rather than in the format.
//
// What it will not do is emit a container the reader rejects. The static tables
// go through the same validate_static_tables the reader runs, so the twelve
// fixtures of spec-01 section 5 are mutations of a container that was valid
// when it was written, rather than a second opinion about validity. The one
// stated exception is the SpinloopOperand record: spec-01 s.4.4 puts it in v1's
// record set and DR-0016 has v1's validation reject it, so the writer emits one
// when the request contains one, and the reader names DR-0016 when it reads it.

namespace nvarchsim {
namespace trace {

// One event with its payload attached. The event's addr_first, addr_count,
// operand_first and operand_count are the reader's output form and are not read
// here; the two vectors are the payload.
struct V1Event {
  TraceEvent event;
  std::vector<LaneAddress> addrs;
  std::vector<LaneOperand> operands;
};

struct V1WriteRequest {
  const StaticTableStorage* statics;
  std::uint32_t target_id = v1::kTargetSm89;
  std::uint64_t producer_id;
  std::uint64_t producer_version;

  // Indexed by WarpHandle. The writer materialises identity as ContextSelect
  // records, which is an encoding decision spec-01 s.4.4 states and s.3.6 does
  // not: the schema attributes identity to every instruction event.
  std::vector<WarpKey> warp_keys;

  std::vector<V1Event> events;
};

support::Status write_v1_container(const V1WriteRequest& request, std::vector<std::uint8_t>* out);

}  // namespace trace
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACE_V1_WRITER_H
