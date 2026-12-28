#ifndef NVARCHSIM_MODEL_REPLAY_SUPPLY_H
#define NVARCHSIM_MODEL_REPLAY_SUPPLY_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include "model/replay_delivery.h"
#include "model/sm_core.h"
#include "support/config_tree.h"
#include "support/status.h"
#include "trace/trace_seam.h"

// The trace-supply mechanism: one batch of events at a time, read from the
// reader and routed into the SM until the SM has enough rows ahead of it.
//
// The batch is this class's storage, which is what makes the side arrays of
// spec-01 section 3.7 usable: an event indexes them, so they have to stay valid
// while the event is being routed, and the reader may not be asked for the next
// batch until the current one is spent. An event the SM cannot take yet is left
// where it is and offered again on a later cycle -- there is no queue of held
// events, and the memory the driver holds for the stream is one batch.
//
// Which of spec-03 section 8's two supply paths is taken is the reader's answer
// and not an assumption:
//
//   supports_warp_access() == false        supports_warp_access() == true
//   -----------------------------------    -----------------------------------
//   next() drains the container in the      seek_warp once per warp when that
//   order it stores events, and each        warp is reached, then next_in_warp
//   event is routed to the warp its         for the warp whose rows the SM
//                                           holds none of. No
//   handle names. The budget below          budget is consulted, no supply
//   bounds the SM's per-warp streams,       stall is possible, and no warp's
//   and reaching it with no warp able       events are read to reach another
//   to issue is                             warp's.
//   NVSIM-E-TRACE-SUPPLY-EXHAUSTED.
//
// The budget is stated in rows rather than in events, because it exists to keep
// the SM's own per-warp streams from growing without bound and those hold rows.
// It exists on the sequential path only: nothing on the indexed path has to
// hold a row it cannot place, since the reader is asked for the warp the model
// wants rather than for the container's next event.

namespace nvarchsim {
namespace model {

struct ReplaySupplyStats {
  ReplaySupplyStats();

  std::uint64_t batches;
  std::uint64_t events_routed;
  std::uint64_t cycles_blocked;  // a cycle in which the SM could take nothing

  // spec-03 section 8's back-pressure on the reader, kept apart from every
  // stall the model reports: a cycle in which the supply stopped reading with
  // the container still holding events, because the budget was full. It is the
  // only form the condition takes on the sequential path -- a pump reads up to
  // the budget within its own cycle, so a warp whose next event has not been
  // reached while the budget still has room is a state no cycle boundary falls
  // in. It is not a stall: the SM may well issue on such a cycle, and whether
  // it does is spec-04's and spec-05's to say. It stays zero on the indexed
  // path, which has no budget to reach.
  std::uint64_t cycles_at_budget;

  // seek_warp calls, which is the indexed path's own count and stays zero on
  // the sequential path. It is what makes "the model asked the reader" a fact
  // a test can read rather than an intention.
  std::uint64_t warps_sought;
};

struct ReplaySupplyParameters {
  std::size_t batch_events;
  std::size_t batch_addresses;
  std::size_t batch_operands;
  std::size_t rows_ahead;  // the supply budget, in undelivered rows
};

support::Status load_replay_supply_parameters(const support::ConfigTree& config,
                                              ReplaySupplyParameters* out);

class ReplaySupply {
 public:
  ReplaySupply();

  support::Status configure(const support::ConfigTree& config);
  void bind(trace::TraceReader* reader, ReplayDelivery* delivery, SmPipeline* pipeline);

  // Routes what the current batch still holds and reads more while the SM is
  // under budget. Returns an error when the reader fails, which ends the run --
  // a container that stops being decodable half way through has no remainder to
  // replay -- and when the budget is full of rows the SM will not consume,
  // which is spec-03 section 8's NVSIM-E-TRACE-SUPPLY-EXHAUSTED.
  support::Status pump();

  // The container ended and everything read from it has been routed.
  bool exhausted() const;

  // True when the last pump could place nothing it holds. Together with an idle
  // SM this is a state that cannot change by itself, and the driver ends the
  // run on it rather than scheduling the same cycle forever.
  bool blocked() const { return blocked_; }

  const ReplaySupplyStats& stats() const { return stats_; }

  // Which path bind() took, which is the reader's answer and not a setting.
  bool indexed() const { return indexed_; }

 private:
  // Asked at the budget, and only there. spec-03 section 8's condition is the
  // budget being full while the warp the model wants to issue is empty, and
  // both halves are exact: the depth against rows_ahead here, and the warps'
  // own states in SmPipeline::waits_for_supply. Neither is a count of cycles or
  // of attempts, because a budget that is merely tight is indistinguishable
  // from one that is spent for any number of them.
  support::Status decide_at_budget() const;

  // Routes what the batch still holds. Stops on the first event the SM will not
  // take, leaving it and everything after it for a later cycle. Both paths use
  // it, because holding one batch is the property that makes the side arrays
  // usable and neither path may hold two.
  bool route_batch();

  support::Status pump_sequential();
  support::Status pump_indexed();

  // The indexed path separates the CUDA envelope from warp runs once, then
  // opens one indexed launch range at a time. A later LaunchBegin is not
  // delivered until the preceding launch has drained from the SM.
  support::Status prepare_indexed();
  support::Status open_indexed_launch();
  support::Status close_indexed_launch();

  struct IndexedLaunch {
    std::uint32_t launch_seq;
    std::size_t first_warp;
    std::size_t warp_end;
  };

  trace::TraceReader* reader_;
  ReplayDelivery* delivery_;
  SmPipeline* pipeline_;

  ReplaySupplyParameters parameters_;
  std::vector<trace::TraceEvent> events_;
  std::vector<trace::LaneAddress> addrs_;
  std::vector<trace::LaneOperand> operands_;
  trace::EventBatch batch_;
  std::size_t next_;  // the first event of the batch not yet routed

  // Indexed-only state. envelope_ holds no warp event and therefore indexes no
  // batch side array. launches_ is derived from the reader's sorted warp index.
  bool indexed_;
  bool opened_;
  std::vector<trace::TraceEvent> envelope_;
  std::size_t envelope_next_;
  std::vector<IndexedLaunch> launches_;
  std::size_t launch_;
  bool launch_draining_;
  trace::WarpCursor cursor_;
  bool cursor_open_;
  std::size_t warp_;

  bool ended_;
  bool blocked_;
  ReplaySupplyStats stats_;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_REPLAY_SUPPLY_H
