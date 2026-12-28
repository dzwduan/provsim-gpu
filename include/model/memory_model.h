#ifndef NVARCHSIM_MODEL_MEMORY_MODEL_H
#define NVARCHSIM_MODEL_MEMORY_MODEL_H

#include <memory>

#include "engine/engine_seam.h"
#include "engine/statistics.h"
#include "model/memory_types.h"
#include "support/config_tree.h"
#include "support/status.h"

// What sits below the coalescer, and the interface the three fidelities of
// spec-05 section 8 are substituted at.
//
// The unit here is a line and nothing above it is visible: no lanes, no warp,
// no access. That is what lets fixed_latency, null and Stage 6's two_level be
// exchanged by configuration, and it is why this interface takes a
// MemoryRequest and a latency row rather than a MemoryAccess.
//
// A fixed-latency fidelity can return an arrival cycle immediately. A hierarchy
// whose lower levels are shared cannot: a future L2 request must enter the
// engine before it reserves a channel, otherwise an SM visited first can book a
// later time ahead of an earlier request from an SM visited second. MemoryIssue
// represents those two completion modes without changing the line request.

namespace nvarchsim {
namespace model {

class MemoryLineCompletionSink {
 public:
  virtual ~MemoryLineCompletionSink() {}
  virtual void on_memory_line_complete(engine::Cycle now,
                                       std::uint32_t cookie) = 0;
};

struct MemoryIssue {
  bool asynchronous;
  engine::Cycle arrival;
};

class MemoryModel {
 public:
  virtual ~MemoryModel() {}

  // The fidelity's registered name, used as the component name its statistics
  // are emitted under, so a report says which fidelity produced its numbers.
  virtual const char* name() const = 0;

  // Starts one line request. A synchronous issue returns its arrival and the
  // caller schedules it. An asynchronous issue schedules every remaining hop
  // itself and calls sink exactly once with cookie when the line completes.
  //
  // The row is passed in rather than looked up here because the section 4 table
  // is keyed partly on the address-register kind of the static instruction,
  // which is a property of the access and not of the line: MemoryRequest
  // carries no such field and spec-05 section 9 fixes its field set. Every
  // latency a model applies still comes from that table by lookup and none is a
  // literal in the request path, which is what makes spec-05 section 11's
  // fidelity-substitution check configurable.
  virtual MemoryIssue issue(engine::Cycle now, const MemoryRequest& request,
                            const LatencyRow& row,
                            engine::Cycle completion_delay,
                            MemoryLineCompletionSink* sink,
                            std::uint32_t cookie) = 0;

  // Whether the access port is occupied at now. This is a query and not a
  // rejection: the environment reports it through would_accept, and an access
  // submitted while it is true is still served, at a later arrival.
  virtual bool port_would_block(engine::Cycle now) const = 0;
  virtual engine::Cycle port_ready_cycle(engine::Cycle now) const = 0;

  // Invalidates this model view's private L1 contents. Fidelities without
  // cache contents implement this as a no-op.
  virtual void invalidate_l1(engine::Cycle now) = 0;

  virtual void emit(engine::StatisticsSink& sink) const = 0;
};

// A model or the reason there is none.
//
// engine::Registry calls a factory and returns ok, so a fidelity that is
// declared but not built at this stage has nowhere to put its reason unless the
// product carries one. This is that place: the name resolves, the construction
// refuses, and the refusal says why rather than arriving as a null pointer the
// caller must interpret.
struct MemoryModelHandle {
  support::Status status;  // ok only when model is non-null
  std::unique_ptr<MemoryModel> model;
};

// This plan's factory interface, not the seam's.
//
// It takes one argument because engine::Registry deduces its product from a
// one-argument create, per spec-03 section 6. The seam's SmEnvironmentFactory
// takes two and is adapted in memory_environment.h; the reasoning is there.
class MemoryModelFactory {
 public:
  virtual ~MemoryModelFactory() {}
  virtual MemoryModelHandle create(const support::ConfigTree& config) = 0;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_MEMORY_MODEL_H
