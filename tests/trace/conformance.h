#ifndef NVARCHSIM_TESTS_TRACE_CONFORMANCE_H
#define NVARCHSIM_TESTS_TRACE_CONFORMANCE_H

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "trace/trace_seam.h"

// The conformance procedure of spec-01 s.7.5, which decides whether two
// containers of one run are the same trace. It compares over the schema and
// never consults either encoding, so the same procedure decides any future
// encoding, and it is what makes spec-01 section 3 a contract rather than a
// description.
//
// It lives in the test tree because nothing that ships calls it: it is a
// harness whose cost is a full drain of both containers into memory, which
// s.7.5 states is why the engine does not run it.
//
// The two permitted reorderings are the two the encodings genuinely differ on:
// the interleaving of events belonging to different warps, and the numbering of
// warp handles. Everything else is compared in order.

namespace nvarchsim {
namespace test {

// One drained container in the form step 2 of the procedure asks for.
struct DrainedTrace {
  std::vector<trace::TraceEvent> launches;  // LaunchBegin and LaunchEnd, in stream order
  std::vector<trace::TraceEvent> memcpys;   // MemcpyHtoD and MemcpyDtoH, in stream order

  // Bucketed by WarpKey and not by WarpHandle: the handle is reader-assigned
  // and two conforming readers may number the same warps differently.
  struct WarpEvent {
    trace::TraceEvent event;
    std::vector<trace::LaneAddress> addrs;
    std::vector<trace::LaneOperand> operands;
  };
  std::map<std::string, std::vector<WarpEvent> > by_warp;
};

inline std::string warp_key_text(const trace::WarpKey& key) {
  std::string text = std::to_string(key.launch_seq);
  text += "/";
  text += std::to_string(key.cta[0]);
  text += ",";
  text += std::to_string(key.cta[1]);
  text += ",";
  text += std::to_string(key.cta[2]);
  text += "/";
  text += std::to_string(key.warp_in_cta);
  return text;
}

// Step 1. Row counts must be equal and row i must equal row i. Names are
// compared as strings and not as (offset, length) pairs, since the blob layout
// is an encoding choice.
bool statics_equal(const trace::StaticTables& a, const trace::StaticTables& b,
                   std::string* difference);

// Steps 3 to 6, over two drained containers.
bool drained_equal(const DrainedTrace& a, const DrainedTrace& b, std::string* difference);

// Drains a reader into the form above. The batch capacities are the smallest
// the format admits for one record, so a reader which only fills a batch
// correctly when it has room for a whole record is visible here, and a container
// a real kernel produces still drains rather than stopping at a capacity.
bool drain(trace::TraceReader* reader, DrainedTrace* out, std::string* failure);

}  // namespace test
}  // namespace nvarchsim

#endif  // NVARCHSIM_TESTS_TRACE_CONFORMANCE_H
