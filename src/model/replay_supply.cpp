#include "model/replay_supply.h"

#include <sstream>
#include <string>

#include "support/diagnostic.h"

namespace nvarchsim {
namespace model {
namespace {

support::Status get_size(const support::ConfigTree& config, const char* key, std::size_t* out) {
  std::uint64_t value = 0;
  const support::Status status = config.get_u64(key, &value);
  if (!status.is_ok()) {
    return status;
  }
  if (value == 0) {
    // The value parsed; it is the domain that rejects it.
    return support::Status::error(support::diagnostic_id::kParameterDomain,
                                  std::string(key) + " is zero, and a supply that reads nothing "
                                                     "cannot replay anything");
  }
  *out = static_cast<std::size_t>(value);
  return support::Status::ok();
}

}  // namespace

ReplaySupplyStats::ReplaySupplyStats()
    : batches(0), events_routed(0), cycles_blocked(0), cycles_at_budget(0), warps_sought(0) {}

support::Status load_replay_supply_parameters(const support::ConfigTree& config,
                                              ReplaySupplyParameters* out) {
  ReplaySupplyParameters loaded;
  support::Status status = get_size(config, "replay.batch.events", &loaded.batch_events);
  if (!status.is_ok()) {
    return status;
  }
  status = get_size(config, "replay.batch.addresses", &loaded.batch_addresses);
  if (!status.is_ok()) {
    return status;
  }
  status = get_size(config, "replay.batch.operands", &loaded.batch_operands);
  if (!status.is_ok()) {
    return status;
  }
  status = get_size(config, "replay.supply.rows_ahead", &loaded.rows_ahead);
  if (!status.is_ok()) {
    return status;
  }
  *out = loaded;
  return support::Status::ok();
}

ReplaySupply::ReplaySupply()
    : reader_(nullptr),
      delivery_(nullptr),
      pipeline_(nullptr),
      parameters_(),
      events_(),
      addrs_(),
      operands_(),
      batch_(),
      next_(0),
      indexed_(false),
      opened_(false),
      envelope_(),
      envelope_next_(0),
      launches_(),
      launch_(0),
      launch_draining_(false),
      cursor_(),
      cursor_open_(false),
      warp_(0),
      ended_(false),
      blocked_(false),
      stats_() {
  parameters_.batch_events = 0;
  parameters_.batch_addresses = 0;
  parameters_.batch_operands = 0;
  parameters_.rows_ahead = 0;
  batch_.events = nullptr;
  batch_.event_capacity = 0;
  batch_.event_count = 0;
  batch_.addrs = nullptr;
  batch_.addr_capacity = 0;
  batch_.addr_count = 0;
  batch_.operands = nullptr;
  batch_.operand_capacity = 0;
  batch_.operand_count = 0;
}

support::Status ReplaySupply::configure(const support::ConfigTree& config) {
  const support::Status status = load_replay_supply_parameters(config, &parameters_);
  if (!status.is_ok()) {
    return status;
  }
  events_.resize(parameters_.batch_events);
  addrs_.resize(parameters_.batch_addresses);
  operands_.resize(parameters_.batch_operands);
  batch_.events = &events_[0];
  batch_.event_capacity = events_.size();
  batch_.event_count = 0;
  batch_.addrs = &addrs_[0];
  batch_.addr_capacity = addrs_.size();
  batch_.addr_count = 0;
  batch_.operands = &operands_[0];
  batch_.operand_capacity = operands_.size();
  batch_.operand_count = 0;
  next_ = 0;
  opened_ = false;
  envelope_.clear();
  envelope_next_ = 0;
  launches_.clear();
  launch_ = 0;
  launch_draining_ = false;
  cursor_open_ = false;
  warp_ = 0;
  ended_ = false;
  blocked_ = false;
  return support::Status::ok();
}

void ReplaySupply::bind(trace::TraceReader* reader, ReplayDelivery* delivery,
                        SmPipeline* pipeline) {
  reader_ = reader;
  delivery_ = delivery;
  pipeline_ = pipeline;
  // Asked once, here, because it is a property of the container the reader has
  // open and cannot change while it is open. spec-01 s.3.8.
  indexed_ = reader->supports_warp_access();
}

bool ReplaySupply::exhausted() const { return ended_ && next_ >= batch_.event_count; }

support::Status ReplaySupply::decide_at_budget() const {
  trace::WarpHandle blocked = 0;
  if (!pipeline_->waits_for_supply(&blocked)) {
    // The SM will issue one of the rows it holds, so the depth falls and the
    // next cycle reads further into the container. A budget reached is the
    // back-pressure of spec-03 section 8 and not a failure.
    return support::Status::ok();
  }

  // The container has more events -- the end of the stream is read above and
  // this point is past it -- and the only way to reach them is to store rows
  // ahead of the ones the SM is holding, which is what the budget forbids.
  // Raising it here would answer the failure with the one thing spec-03
  // section 8 rules out, so it is named instead, with the bound that was
  // reached and the warp that cannot leave the state.
  const trace::WarpKey key = reader_->warp_key(blocked);
  std::ostringstream detail;
  detail << "the supply budget replay.supply.rows_ahead = " << parameters_.rows_ahead
         << " is full of rows no resident warp will consume, and warp " << key.warp_in_cta
         << " of cta (" << key.cta[0] << "," << key.cta[1] << "," << key.cta[2] << ") in launch "
         << key.launch_seq << " waits for a release the budget leaves no room to read";
  return support::Status::error(support::diagnostic_id::kTraceSupplyExhausted, detail.str());
}

bool ReplaySupply::route_batch() {
  while (next_ < batch_.event_count) {
    const DeliveryResult result =
        delivery_->deliver(batch_.events[next_], batch_.addrs, batch_.operands);
    if (result == DeliveryResult::Retry) {
      blocked_ = true;
      stats_.cycles_blocked += 1;
      return false;
    }
    next_ += 1;
    stats_.events_routed += 1;
  }
  return true;
}

support::Status ReplaySupply::pump() {
  blocked_ = false;
  return indexed_ ? pump_indexed() : pump_sequential();
}

support::Status ReplaySupply::pump_sequential() {
  for (;;) {
    if (!route_batch()) {
      return support::Status::ok();
    }
    if (ended_) {
      return support::Status::ok();
    }
    // The budget is checked between batches and not between events, because a
    // batch is the unit the reader resumes at and holding half of one would
    // mean holding the side arrays it indexes as well.
    if (pipeline_->supplied_depth() >= parameters_.rows_ahead) {
      stats_.cycles_at_budget += 1;
      return decide_at_budget();
    }

    const support::Status status = reader_->next(&batch_);
    if (!status.is_ok()) {
      return status;
    }
    next_ = 0;
    stats_.batches += 1;
    if (batch_.event_count == 0) {
      // spec-01 section 3.7: ok with no events is the end of the stream. What
      // is resident at that point has no more rows coming, and saying so is
      // what lets the warps drain and their slots go.
      ended_ = true;
      delivery_->end_all_streams();
      return support::Status::ok();
    }
  }
}

support::Status ReplaySupply::prepare_indexed() {
  if (!reader_->supports_global_event_access()) {
    return support::Status::error(
        support::diagnostic_id::kAccessModeUnavailable,
        "indexed replay requires direct access to the container's global events");
  }
  const trace::GlobalEventRange globals = reader_->global_events();
  envelope_.clear();
  if (globals.count != 0) {
    envelope_.assign(globals.events, globals.events + globals.count);
  }

  for (std::size_t handle = 0; handle < reader_->warp_count(); ++handle) {
    const trace::WarpKey key = reader_->warp_key(static_cast<trace::WarpHandle>(handle));
    if (launches_.empty() || launches_.back().launch_seq != key.launch_seq) {
      IndexedLaunch launch;
      launch.launch_seq = key.launch_seq;
      launch.first_warp = handle;
      launch.warp_end = handle + 1;
      launches_.push_back(launch);
    } else {
      launches_.back().warp_end = handle + 1;
    }
  }

  opened_ = true;
  envelope_next_ = 0;
  launch_ = 0;
  launch_draining_ = false;
  cursor_open_ = false;
  next_ = 0;
  batch_.event_count = 0;
  return support::Status::ok();
}

support::Status ReplaySupply::open_indexed_launch() {
  if (launch_ >= launches_.size()) {
    while (envelope_next_ < envelope_.size()) {
      delivery_->deliver(envelope_[envelope_next_++], nullptr, nullptr);
      stats_.events_routed += 1;
    }
    ended_ = true;
    return support::Status::ok();
  }

  const IndexedLaunch& target = launches_[launch_];
  while (envelope_next_ < envelope_.size()) {
    const trace::TraceEvent& event = envelope_[envelope_next_++];
    delivery_->deliver(event, nullptr, nullptr);
    stats_.events_routed += 1;
    if (event.kind == trace::EventKind::LaunchBegin &&
        event.launch_begin.launch_seq == target.launch_seq) {
      warp_ = target.first_warp;
      return support::Status::ok();
    }
  }

  return support::Status::error(
      support::diagnostic_id::kIntegrity,
      "the warp index names launch " + std::to_string(target.launch_seq) +
          " and the container envelope has no matching LaunchBegin");
}

support::Status ReplaySupply::close_indexed_launch() {
  const std::uint32_t sequence = launches_[launch_].launch_seq;
  while (envelope_next_ < envelope_.size()) {
    const trace::TraceEvent& event = envelope_[envelope_next_++];
    delivery_->deliver(event, nullptr, nullptr);
    stats_.events_routed += 1;
    if (event.kind == trace::EventKind::LaunchEnd && event.launch_end.launch_seq == sequence) {
      return support::Status::ok();
    }
  }
  return support::Status::error(
      support::diagnostic_id::kIntegrity,
      "launch " + std::to_string(sequence) + " has indexed warp runs and no LaunchEnd");
}

support::Status ReplaySupply::pump_indexed() {
  if (ended_) {
    return support::Status::ok();
  }
  if (!opened_) {
    support::Status status = prepare_indexed();
    if (!status.is_ok()) {
      return status;
    }
    status = open_indexed_launch();
    if (!status.is_ok() || ended_) {
      return status;
    }
  }

  for (;;) {
    if (launch_draining_) {
      if (pipeline_->busy() || pipeline_->resident_warps() != 0) {
        return support::Status::ok();
      }
      launch_draining_ = false;
      const support::Status status = open_indexed_launch();
      if (!status.is_ok() || ended_) {
        return status;
      }
    }

    if (!route_batch()) {
      return support::Status::ok();
    }
    const IndexedLaunch& current = launches_[launch_];
    if (warp_ >= current.warp_end) {
      break;
    }
    // A warp is read when the SM holds none of its rows, and there is no budget
    // to stop the read, so it runs to the end of that warp's stream. Each warp
    // is therefore read once, which is why the trigger is a position in the
    // handle range and not a depth: after the read the warp holds rows or has
    // ended, and either way it is not asked for again.
    if (!cursor_open_) {
      const support::Status sought = reader_->seek_warp(
          static_cast<trace::WarpHandle>(warp_), &cursor_);
      if (!sought.is_ok()) {
        return sought;
      }
      cursor_open_ = true;
      stats_.warps_sought += 1;
    }
    const support::Status status = reader_->next_in_warp(&cursor_, &batch_);
    if (!status.is_ok()) {
      return status;
    }
    next_ = 0;
    stats_.batches += 1;
    if (batch_.event_count == 0) {
      cursor_open_ = false;
      warp_ += 1;
    }
  }

  if (!launch_draining_) {
    delivery_->end_all_streams();
    const support::Status closed = close_indexed_launch();
    if (!closed.is_ok()) {
      return closed;
    }
    launch_ += 1;
    if (launch_ >= launches_.size()) {
      return open_indexed_launch();
    }
    launch_draining_ = true;
  }
  return support::Status::ok();
}

}  // namespace model
}  // namespace nvarchsim
