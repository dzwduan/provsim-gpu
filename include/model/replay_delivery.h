#ifndef NVARCHSIM_MODEL_REPLAY_DELIVERY_H
#define NVARCHSIM_MODEL_REPLAY_DELIVERY_H

#include <cstddef>
#include <cstdint>
#include <map>

#include "model/model_seam.h"
#include "model/sm_core.h"
#include "trace/trace_seam.h"

// Trace events into pipeline calls. This is the whole of what the replay driver
// knows about the container's event stream, and it is the only place in the SM
// model that reads a trace::TraceEvent.
//
// It lives under model/ and not under engine/ because it names three trace
// types -- the event, the warp handle and the lane address -- and spec-03
// section 1 requires engine/ to compile with no trace/ header. It is separate
// from the driver because the seam's SmCore is a second caller with the same
// conversion to do and a narrower input, and one conversion with two callers is
// what keeps the two from disagreeing about what an event means.

namespace nvarchsim {
namespace model {

struct ReplayDeliveryStats {
  ReplayDeliveryStats();

  std::uint64_t launches;
  std::uint64_t warps_launched;
  std::uint64_t rows_delivered;
  std::uint64_t lane_addresses_delivered;
  std::uint64_t operands_delivered;

  // The single-SM stage has one CTA slot, so a launch of more than one CTA is
  // replayed for the first CTA and the rest are counted here. A report that
  // does not read these two alongside the cycle count is reading the cycles of
  // a fraction of the launch.
  std::uint64_t warps_outside_resident_cta;
  std::uint64_t rows_outside_resident_cta;

  // A container that violates its own ordering. Each is counted rather than
  // failing the run, because the count says how much of the stream was not
  // replayed and a single failure says only that something was wrong.
  std::uint64_t launches_without_end;
  std::uint64_t rows_before_launch;
  std::uint64_t rows_unknown_static_id;
  std::uint64_t operands_for_absent_warp;
  std::uint64_t memcpy_events;

  // An event whose payload sits in one of the batch's side arrays and is not
  // reachable: either the caller does not have the array, or the event names no
  // entry in it. Both callers hold the batch, so a non-zero value here is a
  // container whose event names a range its batch does not have.
  std::uint64_t events_without_side_arrays;
};

// Why the last Retry was returned. Retry has exactly two producers -- the
// environment refusing a CTA slot and the SM having no free warp slot in the
// sub-core the CTA's warp belongs to -- and neither answers a reason:
// SmEnvironment::acquire_cta_slot and SmPipeline::launch_warp both answer bool.
// A caller that has to end the run needs to say which, so it is kept here.
enum class RetryReason { None, CtaSlotRefused, WarpSlotUnavailable };

class ReplayDelivery {
 public:
  ReplayDelivery();

  // The key source may be null, and then a warp is taken to be warp number
  // handle of the launch's only CTA. That is what a caller with no reader can
  // know; both callers in this tree bind one.
  void bind(SmPipeline* pipeline, SmEnvironment* environment, const trace::StaticTables* tables,
            const WarpKeySource* warps);

  // addrs and operands are the batch's side arrays, indexed by the event's
  // addr_first and operand_first. Null is legal only for an event whose count
  // is zero; an event that needs an array the caller does not have is dropped
  // and counted, because supplying a memory instruction with no addresses
  // would produce a run that is quietly missing its memory traffic.
  DeliveryResult deliver(const trace::TraceEvent& event, const trace::LaneAddress* addrs,
                         const trace::LaneOperand* operands);

  // Every resident warp's stream has ended. Idempotent: the driver calls it at
  // LaunchEnd and again when the reader reports the container's end.
  void end_all_streams();

  // Frees the CTA slot once the launch it was taken for has drained. Called
  // once per cycle by the driver, after the tick that may have drained it.
  void release_slot_if_drained();

  bool launch_open() const { return launch_open_; }
  const ReplayDeliveryStats& stats() const { return stats_; }

  // What produced the most recent Retry. None until one is returned; it is not
  // cleared by a later Accepted, because the caller reads it after the retry
  // that did not resolve.
  RetryReason last_retry_reason() const { return last_retry_; }

 private:
  struct WarpRecord {
    bool admitted;  // false: a CTA this stage is not running
    std::uint32_t warp_in_cta;
  };

  trace::WarpKey key_of(trace::WarpHandle handle) const;

  // Decides once per handle whether the warp belongs to the CTA this SM is
  // running, admitting the first CTA the launch produces a warp for.
  const WarpRecord& classify(trace::WarpHandle handle);

  bool hold_slot(const trace::WarpKey& key);

  SmPipeline* pipeline_;
  SmEnvironment* environment_;
  const trace::StaticTables* tables_;
  const WarpKeySource* warps_source_;

  bool launch_open_;
  trace::TraceEvent::LaunchBegin launch_;

  bool cta_chosen_;
  std::uint32_t cta_[3];
  bool slot_held_;
  CtaSlot slot_;

  // The launch's streams have been ended, so the warps still resident are
  // draining and the CTA slot is freed when the last of them goes.
  bool streams_ended_;

  RetryReason last_retry_;

  std::map<trace::WarpHandle, WarpRecord> warps_;
  ReplayDeliveryStats stats_;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_REPLAY_DELIVERY_H
