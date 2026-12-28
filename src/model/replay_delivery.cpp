#include "model/replay_delivery.h"

#include <utility>
#include <vector>

namespace nvarchsim {
namespace model {

ReplayDeliveryStats::ReplayDeliveryStats()
    : launches(0),
      warps_launched(0),
      rows_delivered(0),
      lane_addresses_delivered(0),
      operands_delivered(0),
      warps_outside_resident_cta(0),
      rows_outside_resident_cta(0),
      launches_without_end(0),
      rows_before_launch(0),
      rows_unknown_static_id(0),
      operands_for_absent_warp(0),
      memcpy_events(0),
      events_without_side_arrays(0) {}

ReplayDelivery::ReplayDelivery()
    : pipeline_(nullptr),
      environment_(nullptr),
      tables_(nullptr),
      warps_source_(nullptr),
      launch_open_(false),
      launch_(),
      cta_chosen_(false),
      cta_(),
      slot_held_(false),
      slot_(),
      streams_ended_(false),
      last_retry_(RetryReason::None),
      warps_(),
      stats_() {
  launch_.function_id = 0;
  launch_.launch_seq = 0;
  launch_.grid[0] = 0;
  launch_.grid[1] = 0;
  launch_.grid[2] = 0;
  launch_.block[0] = 0;
  launch_.block[1] = 0;
  launch_.block[2] = 0;
  launch_.shared_bytes = 0;
  launch_.stream = 0;
  cta_[0] = 0;
  cta_[1] = 0;
  cta_[2] = 0;
  slot_.sm_id = 0;
  slot_.slot_index = 0;
}

void ReplayDelivery::bind(SmPipeline* pipeline, SmEnvironment* environment,
                          const trace::StaticTables* tables, const WarpKeySource* warps) {
  pipeline_ = pipeline;
  environment_ = environment;
  tables_ = tables;
  warps_source_ = warps;
}

trace::WarpKey ReplayDelivery::key_of(trace::WarpHandle handle) const {
  if (warps_source_ != nullptr) {
    return warps_source_->warp_key_of(handle);
  }
  // Without a key source the handle is all there is. It is dense over the
  // container's warps, so for a launch of one CTA it agrees with the index
  // within the CTA, which is the field spec-04 section 2 assigns the sub-core
  // from; for a launch of several it does not.
  trace::WarpKey key;
  key.launch_seq = launch_.launch_seq;
  key.cta[0] = 0;
  key.cta[1] = 0;
  key.cta[2] = 0;
  key.warp_in_cta = static_cast<std::uint16_t>(handle);
  return key;
}

const ReplayDelivery::WarpRecord& ReplayDelivery::classify(trace::WarpHandle handle) {
  std::map<trace::WarpHandle, WarpRecord>::iterator at = warps_.find(handle);
  if (at != warps_.end()) {
    return at->second;
  }

  const trace::WarpKey id = key_of(handle);
  WarpRecord record;
  record.warp_in_cta = id.warp_in_cta;
  if (!cta_chosen_) {
    cta_chosen_ = true;
    cta_[0] = id.cta[0];
    cta_[1] = id.cta[1];
    cta_[2] = id.cta[2];
  }
  record.admitted = id.cta[0] == cta_[0] && id.cta[1] == cta_[1] && id.cta[2] == cta_[2];
  if (!record.admitted) {
    stats_.warps_outside_resident_cta += 1;
  }
  return warps_.insert(std::make_pair(handle, record)).first->second;
}

bool ReplayDelivery::hold_slot(const trace::WarpKey& id) {
  if (slot_held_) {
    return true;
  }
  CtaDescriptor request;
  request.launch_seq = id.launch_seq;
  request.cta[0] = id.cta[0];
  request.cta[1] = id.cta[1];
  request.cta[2] = id.cta[2];
  request.block[0] = launch_.block[0];
  request.block[1] = launch_.block[1];
  request.block[2] = launch_.block[2];
  request.shared_bytes = launch_.shared_bytes;
  request.register_count = 0;
  if (tables_ != nullptr && launch_.function_id < tables_->function_count) {
    request.register_count = tables_->functions[launch_.function_id].register_count;
    request.shared_bytes += tables_->functions[launch_.function_id].shared_bytes;
  }
  slot_held_ = environment_->acquire_cta_slot(request, &slot_);
  return slot_held_;
}

void ReplayDelivery::end_all_streams() {
  streams_ended_ = true;
  for (std::map<trace::WarpHandle, WarpRecord>::const_iterator it = warps_.begin();
       it != warps_.end(); ++it) {
    if (it->second.admitted) {
      pipeline_->end_of_stream(it->first);
    }
  }
}

void ReplayDelivery::release_slot_if_drained() {
  if (!slot_held_ || !streams_ended_ || pipeline_->resident_warps() != 0) {
    return;
  }
  environment_->release_cta_slot(slot_);
  slot_held_ = false;
}

DeliveryResult ReplayDelivery::deliver(const trace::TraceEvent& event,
                                       const trace::LaneAddress* addrs,
                                       const trace::LaneOperand* operands) {
  switch (event.kind) {
    case trace::EventKind::LaunchBegin: {
      // A container that begins a launch before ending the previous one is
      // replayed as though it had ended it. Waiting for the previous launch
      // instead would be the only other bounded choice, and it would make the
      // one state this driver cannot distinguish -- an SM that is idle because
      // it is waiting and an SM that is idle because it is stuck -- reachable
      // from a container defect. The two launches' warps overlap for as long as
      // the old ones take to drain, which is the imprecision this counts.
      if (pipeline_->resident_warps() != 0) {
        end_all_streams();
        stats_.launches_without_end += 1;
      }
      release_slot_if_drained();
      launch_ = event.launch_begin;
      launch_open_ = true;
      streams_ended_ = false;
      cta_chosen_ = false;
      warps_.clear();
      stats_.launches += 1;
      return DeliveryResult::Accepted;
    }

    case trace::EventKind::LaunchEnd: {
      end_all_streams();
      launch_open_ = false;
      return DeliveryResult::Accepted;
    }

    case trace::EventKind::Instruction: {
      const trace::TraceEvent::Instruction& in = event.instruction;
      if (!launch_open_) {
        stats_.rows_before_launch += 1;
        return DeliveryResult::Dropped;
      }
      if (tables_ == nullptr || in.static_id >= tables_->instruction_count) {
        stats_.rows_unknown_static_id += 1;
        return DeliveryResult::Dropped;
      }
      if (in.addr_count != 0 && addrs == nullptr) {
        // The addresses are in the batch's side array and the caller does not
        // have it. Supplying the row without them would submit no memory
        // access for an instruction that has one, so the row is dropped where a
        // report can see it instead.
        stats_.events_without_side_arrays += 1;
        return DeliveryResult::Dropped;
      }

      const WarpRecord& record = classify(in.warp);
      if (!record.admitted) {
        stats_.rows_outside_resident_cta += 1;
        return DeliveryResult::Dropped;
      }
      if (!pipeline_->warp_resident(in.warp)) {
        if (!hold_slot(key_of(in.warp))) {
          last_retry_ = RetryReason::CtaSlotRefused;
          return DeliveryResult::Retry;
        }
        if (!pipeline_->launch_warp(in.warp, record.warp_in_cta)) {
          last_retry_ = RetryReason::WarpSlotUnavailable;
          return DeliveryResult::Retry;
        }
        stats_.warps_launched += 1;
      }

      std::vector<trace::LaneAddress>* lanes = pipeline_->lane_store(in.warp);
      WarpInstruction row;
      row.row = &tables_->instructions[in.static_id];
      row.static_id = in.static_id;
      row.warp_ordinal = in.warp_ordinal;
      row.active_mask = in.active_mask;
      row.predicate_mask = in.predicate_mask;
      row.lane_first = pipeline_->lane_store_end(in.warp);
      row.lane_count = in.addr_count;
      for (std::uint16_t i = 0; i < in.addr_count; ++i) {
        lanes->push_back(addrs[in.addr_first + i]);
      }
      pipeline_->supply(in.warp, row);
      stats_.rows_delivered += 1;
      stats_.lane_addresses_delivered += in.addr_count;
      return DeliveryResult::Accepted;
    }

    case trace::EventKind::SpinloopOperand: {
      const trace::TraceEvent::SpinloopOperand& op = event.spinloop_operand;
      if (operands == nullptr || op.operand_count == 0) {
        stats_.events_without_side_arrays += 1;
        return DeliveryResult::Dropped;
      }
      const std::map<trace::WarpHandle, WarpRecord>::const_iterator at = warps_.find(op.warp);
      if (at != warps_.end() && !at->second.admitted) {
        return DeliveryResult::Dropped;
      }
      // One value per event. spec-01 section 3.6 records the operand per lane,
      // and what the exit condition of spec-04 section 10.4 reads is one value
      // at one address: the release map holds a value per address, and the
      // waiting warp leaves when that address becomes visible. Lane 0 is the
      // one the poll address is taken from in sm_spinloop.cpp, so it is the one
      // taken here.
      if (!pipeline_->supply_spinloop_operand(op.warp, op.static_id,
                                              operands[op.operand_first].value)) {
        stats_.operands_for_absent_warp += 1;
        return DeliveryResult::Dropped;
      }
      stats_.operands_delivered += 1;
      return DeliveryResult::Accepted;
    }

    case trace::EventKind::MemcpyHtoD:
    case trace::EventKind::MemcpyDtoH: {
      // The host copies bracket the launch and cost the SM nothing. They are
      // counted so that a report can say the container carried them.
      stats_.memcpy_events += 1;
      return DeliveryResult::Accepted;
    }
  }
  return DeliveryResult::Dropped;
}

}  // namespace model
}  // namespace nvarchsim
