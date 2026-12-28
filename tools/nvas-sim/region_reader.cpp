#include "region_reader.h"

#include <sstream>

#include "support/diagnostic.h"

namespace nvarchsim {
namespace tools {

namespace {

// The inner batch. It is this filter's and not the caller's: a batch of
// prologue rows produces no output at all, so the two sizes are unrelated and
// sharing one would make the caller's capacity bound the input as well as the
// output.
constexpr std::size_t kInnerEvents = 4096;
constexpr std::size_t kInnerAddresses = 32768;
constexpr std::size_t kInnerOperands = 4096;

constexpr std::uint32_t kNoFunction = 0xFFFFFFFFu;

}  // namespace

RegionFilterStats::RegionFilterStats()
    : warps_seen(0),
      warps_with_region(0),
      warps_unclosed(0),
      rows_in_region(0),
      rows_outside_region(0),
      operands_in_region(0),
      operands_dropped(0) {}

RegionReader::RegionReader(trace::TraceReader* inner, const RegionBounds& bounds)
    : inner_(inner),
      bounds_(bounds),
      function_id_(kNoFunction),
      inner_events_(kInnerEvents),
      inner_addrs_(kInnerAddresses),
      inner_operands_(kInnerOperands),
      inner_next_(0),
      inner_count_(0),
      phase_(),
      stats_(),
      fault_(support::Status::ok()),
      inner_ended_(false),
      indexed_started_(false),
      indexed_phases_() {
  phase_.assign(inner_->warp_count(), Phase::kBefore);
  stats_.warps_seen = inner_->warp_count();

  const trace::StaticTables& tables = inner_->statics();
  std::size_t matches = 0;
  std::ostringstream names;
  for (std::size_t i = 0; i < tables.function_count; ++i) {
    const std::string name(tables.functions[i].name);
    names << (i == 0 ? "" : ", ") << name;
    if (name.find(bounds_.function) != std::string::npos) {
      function_id_ = tables.functions[i].function_id;
      matches += 1;
    }
  }
  if (matches != 1) {
    std::ostringstream detail;
    detail << "the region names function \"" << bounds_.function << "\" and the container holds "
           << matches << " function" << (matches == 1 ? "" : "s") << " whose name contains it, of "
           << tables.function_count << " in total: " << names.str();
    fault_ = support::Status::error(support::diagnostic_id::kRegionNotDelimited, detail.str());
    return;
  }
  if (bounds_.open_pc >= bounds_.close_pc) {
    std::ostringstream detail;
    detail << "the region opens at byte offset " << bounds_.open_pc << " and closes at "
           << bounds_.close_pc
           << "; the two clock reads are two distinct instructions and the first of them is the "
              "one that opens";
    fault_ = support::Status::error(support::diagnostic_id::kRegionNotDelimited, detail.str());
  }
}

support::Status RegionReader::open(const std::string& path) {
  return support::Status::error(
      support::diagnostic_id::kFileUnreadable,
      "the region filter reads an already open container and has no path of its own; " + path +
          " was handed to the filter rather than to the reader underneath it");
}

const trace::StaticTables& RegionReader::statics() const { return inner_->statics(); }

std::size_t RegionReader::warp_count() const { return inner_->warp_count(); }

trace::WarpKey RegionReader::warp_key(trace::WarpHandle handle) const {
  return inner_->warp_key(handle);
}

bool RegionReader::supports_warp_access() const { return inner_->supports_warp_access(); }

bool RegionReader::supports_global_event_access() const {
  return inner_->supports_global_event_access();
}

trace::GlobalEventRange RegionReader::global_events() const {
  return inner_->global_events();
}

support::Status RegionReader::seek_warp(trace::WarpHandle handle, trace::WarpCursor* out) {
  if (!supports_warp_access()) {
    return support::Status::error(
        support::diagnostic_id::kAccessModeUnavailable,
        "the reader under the region filter has no per-warp access mode");
  }
  if (!fault_.is_ok()) {
    return fault_;
  }
  support::Status status = inner_->seek_warp(handle, out);
  if (!status.is_ok()) {
    return status;
  }
  if (!indexed_started_) {
    stats_ = RegionFilterStats();
    stats_.warps_seen = inner_->warp_count();
    indexed_started_ = true;
  }
  set_indexed_phase(out, Phase::kBefore);

  trace::EventBatch one;
  one.events = &inner_events_[0];
  one.event_capacity = 1;
  one.event_count = 0;
  one.addrs = &inner_addrs_[0];
  one.addr_capacity = inner_addrs_.size();
  one.addr_count = 0;
  one.operands = &inner_operands_[0];
  one.operand_capacity = inner_operands_.size();
  one.operand_count = 0;

  for (;;) {
    status = inner_->next_in_warp(out, &one);
    if (!status.is_ok()) {
      return status;
    }
    if (one.event_count == 0) {
      set_indexed_phase(out, Phase::kAfter);
      return support::Status::ok();
    }
    const trace::TraceEvent& event = one.events[0];
    if (event.kind == trace::EventKind::Instruction) {
      stats_.rows_outside_region += 1;
      if (row_at(event.instruction.static_id, bounds_.open_pc)) {
        stats_.warps_with_region += 1;
        set_indexed_phase(out, Phase::kInside);
        return support::Status::ok();
      }
    } else if (event.kind == trace::EventKind::SpinloopOperand) {
      stats_.operands_dropped += event.spinloop_operand.operand_count;
    }
  }
}

support::Status RegionReader::drain_indexed_tail(trace::WarpCursor* cursor) {
  trace::EventBatch one;
  one.events = &inner_events_[0];
  one.event_capacity = 1;
  one.event_count = 0;
  one.addrs = &inner_addrs_[0];
  one.addr_capacity = inner_addrs_.size();
  one.addr_count = 0;
  one.operands = &inner_operands_[0];
  one.operand_capacity = inner_operands_.size();
  one.operand_count = 0;
  for (;;) {
    const support::Status status = inner_->next_in_warp(cursor, &one);
    if (!status.is_ok() || one.event_count == 0) {
      return status;
    }
    if (one.events[0].kind == trace::EventKind::Instruction) {
      stats_.rows_outside_region += 1;
    } else if (one.events[0].kind == trace::EventKind::SpinloopOperand) {
      stats_.operands_dropped += one.events[0].spinloop_operand.operand_count;
    }
  }
}

support::Status RegionReader::next_in_warp(trace::WarpCursor* cursor,
                                           trace::EventBatch* batch) {
  batch->event_count = 0;
  batch->addr_count = 0;
  batch->operand_count = 0;
  if (!supports_warp_access()) {
    return support::Status::error(
        support::diagnostic_id::kAccessModeUnavailable,
        "the reader under the region filter has no per-warp access mode");
  }
  if (!fault_.is_ok()) {
    return fault_;
  }
  if (indexed_phase(cursor) != Phase::kInside) {
    return support::Status::ok();
  }

  trace::EventBatch one;
  one.events = &inner_events_[0];
  one.event_capacity = 1;
  one.event_count = 0;
  one.addrs = &inner_addrs_[0];
  one.addr_capacity = inner_addrs_.size();
  one.addr_count = 0;
  one.operands = &inner_operands_[0];
  one.operand_capacity = inner_operands_.size();
  one.operand_count = 0;

  while (batch->event_count < batch->event_capacity) {
    const trace::WarpCursor before = *cursor;
    const support::Status status = inner_->next_in_warp(cursor, &one);
    if (!status.is_ok()) {
      return status;
    }
    if (one.event_count == 0) {
      set_indexed_phase(cursor, Phase::kAfter);
      stats_.warps_unclosed += 1;
      return support::Status::ok();
    }

    trace::TraceEvent event = one.events[0];
    if (event.kind == trace::EventKind::Instruction) {
      if (row_at(event.instruction.static_id, bounds_.close_pc)) {
        stats_.rows_outside_region += 1;
        set_indexed_phase(cursor, Phase::kAfter);
        const support::Status drained = drain_indexed_tail(cursor);
        return drained;
      }
      if (batch->addr_count + one.addr_count > batch->addr_capacity) {
        *cursor = before;
        if (batch->event_count != 0) {
          return support::Status::ok();
        }
        return support::Status::error(
            support::diagnostic_id::kLimitExceeded,
            "the region filter's caller cannot hold one indexed instruction's lane addresses");
      }
      event.instruction.addr_first = static_cast<std::uint32_t>(batch->addr_count);
      for (std::size_t i = 0; i < one.addr_count; ++i) {
        batch->addrs[batch->addr_count + i] = one.addrs[i];
      }
      batch->addr_count += one.addr_count;
      stats_.rows_in_region += 1;
    } else if (event.kind == trace::EventKind::SpinloopOperand) {
      if (batch->operand_count + one.operand_count > batch->operand_capacity) {
        *cursor = before;
        if (batch->event_count != 0) {
          return support::Status::ok();
        }
        return support::Status::error(
            support::diagnostic_id::kLimitExceeded,
            "the region filter's caller cannot hold one indexed operand event");
      }
      event.spinloop_operand.operand_first = static_cast<std::uint32_t>(batch->operand_count);
      for (std::size_t i = 0; i < one.operand_count; ++i) {
        batch->operands[batch->operand_count + i] = one.operands[i];
      }
      batch->operand_count += one.operand_count;
      stats_.operands_in_region += one.operand_count;
    } else {
      continue;
    }
    batch->events[batch->event_count] = event;
    batch->event_count += 1;
  }
  return support::Status::ok();
}

support::Status RegionReader::status() const {
  if (!fault_.is_ok()) {
    return fault_;
  }
  return inner_->status();
}

RegionReader::Phase& RegionReader::phase_of(trace::WarpHandle handle) {
  if (handle >= phase_.size()) {
    phase_.resize(static_cast<std::size_t>(handle) + 1, Phase::kBefore);
  }
  return phase_[handle];
}

bool RegionReader::row_at(std::uint32_t static_id, std::uint32_t pc) const {
  const trace::StaticTables& tables = inner_->statics();
  return static_id < tables.instruction_count &&
         tables.instructions[static_id].function_id == function_id_ &&
         tables.instructions[static_id].pc_offset == pc;
}

RegionReader::Phase RegionReader::indexed_phase(const trace::WarpCursor* cursor) const {
  const std::map<const trace::WarpCursor*, Phase>::const_iterator at = indexed_phases_.find(cursor);
  return at == indexed_phases_.end() ? Phase::kBefore : at->second;
}

void RegionReader::set_indexed_phase(const trace::WarpCursor* cursor, Phase phase) {
  indexed_phases_[cursor] = phase;
}

bool RegionReader::step(trace::WarpHandle warp, std::uint32_t static_id) {
  Phase& phase = phase_of(warp);
  if (phase == Phase::kAfter) {
    return false;
  }

  const trace::StaticTables& tables = inner_->statics();
  // A row the static tables do not describe cannot be placed on either side of
  // a delimiter, so it is kept or dropped by the phase it arrived in and moves
  // nothing.
  const bool described = static_id < tables.instruction_count;
  const bool delimiter_candidate =
      described && tables.instructions[static_id].function_id == function_id_;
  const std::uint32_t pc = delimiter_candidate ? tables.instructions[static_id].pc_offset : 0;

  if (phase == Phase::kBefore) {
    if (delimiter_candidate && pc == bounds_.open_pc) {
      phase = Phase::kInside;
      if (!indexed_started_) {
        stats_.warps_with_region += 1;
      }
    }
    return false;  // the opening read itself is not in the region
  }

  if (delimiter_candidate && pc == bounds_.close_pc) {
    phase = Phase::kAfter;
    return false;  // nor is the closing one
  }
  return true;
}

support::Status RegionReader::next(trace::EventBatch* batch) {
  batch->event_count = 0;
  batch->addr_count = 0;
  batch->operand_count = 0;
  if (!fault_.is_ok()) {
    return fault_;
  }

  for (;;) {
    while (inner_next_ < inner_count_) {
      if (batch->event_count == batch->event_capacity) {
        return support::Status::ok();
      }
      const trace::TraceEvent& in = inner_events_[inner_next_];

      if (in.kind == trace::EventKind::Instruction) {
        if (!step(in.instruction.warp, in.instruction.static_id)) {
          if (!indexed_started_) {
            stats_.rows_outside_region += 1;
          }
          inner_next_ += 1;
          continue;
        }
        // The side array travels with the event, so the addresses are copied
        // into the caller's array and the index is rewritten; the inner index
        // means nothing outside the inner batch.
        const std::size_t addrs = in.instruction.addr_count;
        if (batch->addr_count + addrs > batch->addr_capacity) {
          if (batch->event_count == 0) {
            std::ostringstream detail;
            detail << "one instruction carries " << addrs
                   << " lane addresses and the caller's batch holds " << batch->addr_capacity
                   << ", so no batch this filter produces could carry it";
            fault_ =
                support::Status::error(support::diagnostic_id::kLimitExceeded, detail.str());
            return fault_;
          }
          return support::Status::ok();  // resume from this event next call
        }
        trace::TraceEvent out = in;
        out.instruction.addr_first = static_cast<std::uint32_t>(batch->addr_count);
        for (std::size_t i = 0; i < addrs; ++i) {
          batch->addrs[batch->addr_count + i] = inner_addrs_[in.instruction.addr_first + i];
        }
        batch->addr_count += addrs;
        batch->events[batch->event_count] = out;
        batch->event_count += 1;
        if (!indexed_started_) {
          stats_.rows_in_region += 1;
        }
        inner_next_ += 1;
        continue;
      }

      if (in.kind == trace::EventKind::SpinloopOperand) {
        const std::size_t operands = in.spinloop_operand.operand_count;
        if (!step(in.spinloop_operand.warp, in.spinloop_operand.static_id)) {
          if (!indexed_started_) {
            stats_.operands_dropped += operands;
          }
          inner_next_ += 1;
          continue;
        }
        if (batch->operand_count + operands > batch->operand_capacity) {
          if (batch->event_count == 0) {
            std::ostringstream detail;
            detail << "one spinloop operand event carries " << operands
                   << " values and the caller's batch holds " << batch->operand_capacity;
            fault_ =
                support::Status::error(support::diagnostic_id::kLimitExceeded, detail.str());
            return fault_;
          }
          return support::Status::ok();
        }
        trace::TraceEvent out = in;
        out.spinloop_operand.operand_first = static_cast<std::uint32_t>(batch->operand_count);
        for (std::size_t i = 0; i < operands; ++i) {
          batch->operands[batch->operand_count + i] =
              inner_operands_[in.spinloop_operand.operand_first + i];
        }
        batch->operand_count += operands;
        batch->events[batch->event_count] = out;
        batch->event_count += 1;
        if (!indexed_started_) {
          stats_.operands_in_region += operands;
        }
        inner_next_ += 1;
        continue;
      }

      // LaunchBegin, LaunchEnd and Memcpy are the launch's own bookkeeping and
      // belong to no warp's region. They pass through: the CTA admission and
      // the end of the container are what the driver reads them for.
      batch->events[batch->event_count] = in;
      batch->event_count += 1;
      inner_next_ += 1;
    }

    if (inner_ended_) {
      // The end of the stream is an ok batch with no events, and it is reported
      // only once everything the filter kept has been handed over.
      return support::Status::ok();
    }

    trace::EventBatch inner;
    inner.events = &inner_events_[0];
    inner.event_capacity = inner_events_.size();
    inner.event_count = 0;
    inner.addrs = &inner_addrs_[0];
    inner.addr_capacity = inner_addrs_.size();
    inner.addr_count = 0;
    inner.operands = &inner_operands_[0];
    inner.operand_capacity = inner_operands_.size();
    inner.operand_count = 0;

    const support::Status status = inner_->next(&inner);
    if (!status.is_ok()) {
      return status;
    }
    inner_count_ = inner.event_count;
    inner_next_ = 0;
    if (inner_count_ == 0) {
      // The inner stream has ended. Whatever the filter already kept is handed
      // over now, and the empty batch that says the stream ended is the next
      // call's answer.
      inner_ended_ = true;
      // A warp still inside the region at the end of the container never ran
      // the closing read, so every row it produced after the opening one was
      // charged to the region. That is a fact about the container and the
      // report states it rather than the filter correcting for it.
      for (std::size_t i = 0; i < phase_.size(); ++i) {
        if (phase_[i] == Phase::kInside) {
          if (!indexed_started_) {
            stats_.warps_unclosed += 1;
          }
        }
      }
      return support::Status::ok();
    }
  }
}

}  // namespace tools
}  // namespace nvarchsim
