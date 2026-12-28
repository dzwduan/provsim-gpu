#include "model/sm_core.h"

#include <algorithm>
#include <new>
#include <sstream>
#include <utility>

#include "support/diagnostic.h"
#include "warp_mask.h"

namespace nvarchsim {
namespace model {

SmPipeline::SmPipeline()
    : parameters_(),
      stats_(),
      mechanisms_(),
      layout_(),
      tables_(nullptr),
      environment_(nullptr),
      arbiter_(),
      resolver_(),
      divergence_(),
      spinloop_(),
      cta_barriers_enabled_(false),
      cta_barriers_(),
      constant_tags_(),
      icache_(),
      double_precision_(),
      tensor_params_(),
      tensor_(),
      tokens_(),
      memory_port_(),
      sm_id_(0),
      fault_(),
      sub_cores_(),
      residents_(),
      drained_warps_(),
      drain_candidate_masks_(),
      resident_warp_visits_(0),
      supplied_depth_(0),
      supply_generation_(0) {}

SmPipeline::~SmPipeline() {}

void SmPipeline::reset() {
  this->~SmPipeline();
  new (this) SmPipeline();
}

SmStats& SmPipeline::stats() {
  return stats_;
}

const SmStats& SmPipeline::stats() const {
  return statistics_snapshot();
}

void SmPipeline::finalize_statistics() {
  for (const std::unique_ptr<SubCore>& sub_core : sub_cores_) {
    sub_core->flush_issue_statistics();
  }
}

void SmPipeline::enable_cta_barriers() { cta_barriers_enabled_ = true; }

support::Status SmPipeline::configure(const support::ConfigTree& config,
                                      SmEnvironment& environment,
                                      std::uint32_t sm_id,
                                      std::uint32_t target_sm_version) {
  support::Status status = load_sm_parameters(config, &parameters_);
  if (!status.is_ok()) {
    return status;
  }
  status = mechanisms_.create_arbiter(config, &arbiter_);
  if (!status.is_ok()) {
    return status;
  }
  status = mechanisms_.create_resolver(config, &resolver_);
  if (!status.is_ok()) {
    return status;
  }
  status = mechanisms_.create_divergence(config, &divergence_);
  if (!status.is_ok()) {
    return status;
  }
  status = mechanisms_.create_spinloop(config, &spinloop_);
  if (!status.is_ok()) {
    return status;
  }

  // The replay owner resolves and checks the trace/model target before this
  // pipeline is constructed. The SM receives that result explicitly; it never
  // infers an architecture from a missing config layer.
  TensorTarget tensor_target = TensorTarget::Sm89;
  if (target_sm_version == 80) {
    tensor_target = TensorTarget::Sm80;
  } else if (target_sm_version == 120) {
    tensor_target = TensorTarget::Sm120;
  } else if (target_sm_version != 89) {
    return support::Status::error(
        support::diagnostic_id::kFidelityUnavailable,
        "SM pipeline has no tensor target for compute capability " +
            std::to_string(target_sm_version));
  }
  status = TensorPipeParams::build(config, tensor_target, &tensor_params_);
  if (!status.is_ok()) {
    return status;
  }
  tensor_.reset(new TensorPipe(*tensor_params_));
  cta_barriers_.bind_stats(&stats_);
  cta_barriers_.bind_supply_generation(&supply_generation_);

  icache_.reset(new SharedInstructionCache(parameters_, &stats_));
  environment_ = &environment;
  sm_id_ = sm_id;
  tokens_.configure(sm_id);
  residents_.reserve(parameters_.warps_per_sm);
  supplied_depth_ = 0;
  supply_generation_ = 0;
  resident_warp_visits_ = 0;
  for (std::size_t i = 0; i < kSubCoreCount; ++i) {
    drain_candidate_masks_[i] = 0;
  }
  fault_ = support::Status::ok();

  const std::size_t per_sub_core = parameters_.warps_per_sm / kSubCoreCount;
  SubCore::Context context;
  context.parameters = &parameters_;
  context.layout = &layout_;
  context.icache = icache_.get();
  context.constant_tags = &constant_tags_;
  context.arbiter = arbiter_.get();
  context.resolver = resolver_.get();
  context.divergence = divergence_.get();
  context.spinloop = spinloop_.get();
  context.cta_barriers = cta_barriers_enabled_ ? &cta_barriers_ : nullptr;
  context.shared_pipe = &double_precision_;
  context.tensor = tensor_.get();
  context.stats = &stats_;
  context.environment = &environment;
  context.tokens = &tokens_;
  context.memory_port = &memory_port_;
  context.supplied_depth = &supplied_depth_;
  context.supply_generation = &supply_generation_;
  context.drain_candidate_mask = nullptr;
  context.sm_id = sm_id;
  context.fault = &fault_;

  sub_cores_.clear();
  for (std::uint32_t i = 0; i < kSubCoreCount; ++i) {
    context.drain_candidate_mask = &drain_candidate_masks_[i];
    std::unique_ptr<RegisterFile> register_file;
    status = mechanisms_.create_register_file(config, &register_file);
    if (!status.is_ok()) {
      return status;
    }
    sub_cores_.push_back(std::unique_ptr<SubCore>(
        new SubCore(i, context, std::move(register_file), per_sub_core)));
  }
  return support::Status::ok();
}

const TensorStats* SmPipeline::tensor_stats() const {
  return tensor_ == nullptr ? nullptr : &tensor_->stats();
}

void SmPipeline::set_static_tables(const trace::StaticTables* tables) {
  tables_ = tables;
  for (std::size_t i = 0; i < sub_cores_.size(); ++i) {
    sub_cores_[i]->set_static_tables(tables);
  }
  if (tables_ == nullptr) {
    return;
  }
  layout_.build(*tables_, parameters_.instruction_bytes, parameters_.icache_line_bytes);
  // spec-04 section 10.4 asks for the spinloop counts per region rather than
  // summed, so the per-region rows exist as soon as the region table does.
  stats_.resize_regions(tables_->spinloop_region_count);
}

void SmPipeline::bind_constant_caches(ConstantCacheGroup* caches) { constant_tags_.bind(caches); }

SmPipeline::Residence* SmPipeline::find_residence(trace::WarpHandle handle) {
  std::vector<Residence>::iterator at =
      std::lower_bound(residents_.begin(), residents_.end(), handle,
                       [](const Residence& resident, trace::WarpHandle wanted) {
                         return resident.handle < wanted;
                       });
  return at != residents_.end() && at->handle == handle ? &*at : nullptr;
}

const SmPipeline::Residence* SmPipeline::find_residence(trace::WarpHandle handle) const {
  std::vector<Residence>::const_iterator at =
      std::lower_bound(residents_.begin(), residents_.end(), handle,
                       [](const Residence& resident, trace::WarpHandle wanted) {
                         return resident.handle < wanted;
                       });
  return at != residents_.end() && at->handle == handle ? &*at : nullptr;
}

WarpSlot* SmPipeline::find(trace::WarpHandle handle) {
  Residence* at = find_residence(handle);
  if (at == nullptr) {
    return nullptr;
  }
  return &sub_cores_[at->sub_core]->warp(at->local);
}

const WarpSlot* SmPipeline::find(trace::WarpHandle handle) const {
  const Residence* at = find_residence(handle);
  if (at == nullptr) {
    return nullptr;
  }
  return &sub_cores_[at->sub_core]->warp(at->local);
}

SmPipeline::WarpSupplyState SmPipeline::warp_supply_state(trace::WarpHandle handle) const {
  const WarpSlot* slot = find(handle);
  WarpSupplyState state = {false, false, 0};
  if (slot != nullptr) {
    state.resident = true;
    state.waits_at_cta_barrier = slot->barrier_waiting;
    state.supplied_depth = slot->stream.size() + slot->buffer_occupancy();
  }
  return state;
}

bool SmPipeline::warp_resident(trace::WarpHandle handle) const {
  return find_residence(handle) != nullptr;
}

std::size_t SmPipeline::warp_supplied_depth(trace::WarpHandle handle) const {
  return warp_supply_state(handle).supplied_depth;
}

bool SmPipeline::waits_for_supply(trace::WarpHandle* blocked) const {
  bool waiting = false;
  for (std::size_t i = 0; i < sub_cores_.size(); ++i) {
    const SubCore& sub_core = *sub_cores_[i];
    sub_core.refresh_supply_wait_masks();
    if (sub_core.supply_wait_progress_mask() != 0) {
      // At least one warp either holds a row or has an instruction in flight,
      // so the SM can reduce the supply depth or publish a release itself.
      return false;
    }
    waiting = waiting || sub_core.supply_waiting_mask() != 0;
  }
  if (!waiting || blocked == nullptr) {
    return waiting;
  }

  // The error path retains the previous handle order. The common not-blocked
  // path above reads four masks and never visits the resident objects.
  for (std::size_t i = 0; i < residents_.size(); ++i) {
    const Residence& resident = residents_[i];
    const std::uint64_t bit = std::uint64_t{1} << resident.local;
    if ((sub_cores_[resident.sub_core]->supply_waiting_mask() & bit) != 0) {
      *blocked = resident.handle;
      break;
    }
  }
  return true;
}

bool SmPipeline::quiescent_profile(engine::Cycle next_cycle,
                                   QuiescentProfile* profile) const {
  profile->memory_queue_stall_sub_cores = 0;
  profile->memory_environment_stall_sub_cores = 0;
  profile->address_calculation_stall_sub_cores = 0;
  profile->admission_block = MemoryAdmissionBlock::None;
  profile->supplied_rows = supplied_depth_ != 0;
  profile->has_local_wake = false;
  profile->local_wake = 0;
  profile->issue_local_wake = false;
  profile->decode_local_wake = false;
  profile->address_local_wake = false;
  profile->execution_local_wake = false;
  profile->warp_timer_local_wake = false;
  if (residents_.empty()) return false;
  const engine::Cycle current_cycle = next_cycle == 0 ? 0 : next_cycle - 1;
  const auto note_wake = [profile](engine::Cycle at, bool issue,
                                   bool decode, bool address,
                                   bool execution, bool warp_timer) {
    if (!profile->has_local_wake || at < profile->local_wake) {
      profile->has_local_wake = true;
      profile->local_wake = at;
      profile->issue_local_wake = issue;
      profile->decode_local_wake = decode;
      profile->address_local_wake = address;
      profile->execution_local_wake = execution;
      profile->warp_timer_local_wake = warp_timer;
    } else if (at == profile->local_wake) {
      profile->issue_local_wake = profile->issue_local_wake || issue;
      profile->decode_local_wake = profile->decode_local_wake || decode;
      profile->address_local_wake =
          profile->address_local_wake || address;
      profile->execution_local_wake =
          profile->execution_local_wake || execution;
      profile->warp_timer_local_wake =
          profile->warp_timer_local_wake || warp_timer;
    }
  };
  std::uint32_t queued_sub_cores = 0;
  std::uint32_t ready_sub_cores = 0;
  std::uint32_t admission_blocked_sub_cores = 0;
  for (std::size_t i = 0; i < sub_cores_.size(); ++i) {
    SubCore::QuiescentProfile* local = &profile->sub_core[i];
    if (!sub_cores_[i]->quiescent_profile(current_cycle, local)) {
      return false;
    }
    if (local->has_local_wake) {
      note_wake(local->local_wake, local->issue_local_wake,
                local->decode_local_wake, false, false,
                local->warp_timer_local_wake);
    }

    SubCore::MemoryWaitState memory = {};
    if (!sub_cores_[i]->memory_wait_state(current_cycle, &memory)) {
      return false;
    }
    queued_sub_cores += memory.queued ? 1 : 0;
    ready_sub_cores += memory.ready ? 1 : 0;
    profile->address_calculation_stall_sub_cores +=
        memory.address_stall ? 1 : 0;
    if (memory.has_local_wake) {
      note_wake(memory.local_wake, false, false,
                memory.address_local_wake,
                memory.execution_local_wake, false);
    }
    const MemoryAdmission& admission =
        sub_cores_[i]->last_memory_admission();
    if (!admission.accepted) {
      if (admission.block != MemoryAdmissionBlock::PrtFull &&
          admission.block != MemoryAdmissionBlock::PortBusy) {
        return false;
      }
      if (profile->admission_block != MemoryAdmissionBlock::None &&
          profile->admission_block != admission.block) {
        return false;
      }
      profile->admission_block = admission.block;
      admission_blocked_sub_cores += 1;
      if (admission.block == MemoryAdmissionBlock::PortBusy) {
        if (!admission.has_ready_cycle ||
            admission.ready_cycle <= current_cycle) {
          return false;
        }
        note_wake(admission.ready_cycle, false, false, false, false,
                  false);
      }
    }
  }
  if (ready_sub_cores != 0) {
    if (admission_blocked_sub_cores == 0) return false;
    profile->memory_environment_stall_sub_cores =
        admission_blocked_sub_cores;
    profile->memory_queue_stall_sub_cores =
        ready_sub_cores - admission_blocked_sub_cores;
  } else if (queued_sub_cores != 0 && !profile->has_local_wake) {
    return false;
  }
  if (profile->has_local_wake && profile->local_wake <= next_cycle) {
    return false;
  }
  return true;
}

void SmPipeline::account_quiescent_wait(
    engine::Cycle cycles, const QuiescentProfile& profile) {
  for (std::size_t i = 0; i < sub_cores_.size(); ++i) {
    sub_cores_[i]->account_quiescent_wait(cycles, profile.sub_core[i]);
  }
  stats_.add(SmStats::kMemoryQueueStructuralStalls,
             cycles * profile.memory_queue_stall_sub_cores);
  stats_.add(SmStats::kMemoryEnvironmentStructuralStalls,
             cycles * profile.memory_environment_stall_sub_cores);
  stats_.add(SmStats::kAddressCalculationStalls,
             cycles * profile.address_calculation_stall_sub_cores);
  if (environment_ != nullptr) {
    environment_->account_admission_wait(profile.admission_block, cycles);
  }
}

bool SmPipeline::launch_warp(trace::WarpHandle handle, std::uint32_t warp_id_within_cta) {
  if (sub_cores_.empty() || find_residence(handle) != nullptr) {
    return false;
  }
  const std::uint32_t sub_core = warp_id_within_cta % kSubCoreCount;
  SubCore& target = *sub_cores_[sub_core];
  const std::size_t local = target.free_slot();
  if (local == target.warp_capacity()) {
    return false;
  }

  WarpSlot& slot = target.warp(local);
  slot = WarpSlot();
  slot.active = true;
  slot.handle = handle;
  slot.warp_id_within_cta = warp_id_within_cta;
  // The hardware warp slot on the SM remains ordered with the local slot. The
  // issue arbiter selects the local-slot eligibility mask directly.
  slot.identifier = static_cast<std::uint32_t>(local * kSubCoreCount + sub_core);
  target.reset_spinloop(local);
  target.activate_slot(local);

  Residence residence;
  residence.handle = handle;
  residence.sub_core = sub_core;
  residence.local = local;
  const std::vector<Residence>::iterator at =
      std::lower_bound(residents_.begin(), residents_.end(), handle,
                       [](const Residence& resident, trace::WarpHandle wanted) {
                         return resident.handle < wanted;
                       });
  residents_.insert(at, residence);
  supply_generation_ += 1;
  return true;
}

void SmPipeline::register_cta(std::uint32_t slot,
                              const std::vector<trace::WarpHandle>& warps) {
  cta_barriers_.register_cta(slot, warps);
}

void SmPipeline::register_cta(std::uint32_t slot,
                              trace::WarpHandle warp_first,
                              std::size_t warp_count) {
  cta_barriers_.register_cta(slot, warp_first, warp_count);
}

void SmPipeline::unregister_cta(std::uint32_t slot) { cta_barriers_.unregister_cta(slot); }

bool SmPipeline::supply(trace::WarpHandle handle, const WarpInstruction& instruction) {
  Residence* resident = find_residence(handle);
  if (resident == nullptr) {
    return false;
  }
  WarpSlot* slot = &sub_cores_[resident->sub_core]->warp(resident->local);
  slot->stream.push_back(instruction);
  sub_cores_[resident->sub_core]->mark_frontend_dirty(resident->local);
  supplied_depth_ += 1;
  return true;
}

bool SmPipeline::supply_spinloop_operand(trace::WarpHandle handle, std::uint32_t static_id,
                                         std::uint64_t value) {
  Residence* at = find_residence(handle);
  if (at == nullptr) {
    return false;
  }
  SpinloopOperandValue operand;
  operand.static_id = static_id;
  operand.value = value;
  sub_cores_[at->sub_core]->supply_spinloop_operand(at->local, operand);
  return true;
}

std::vector<trace::LaneAddress>* SmPipeline::lane_store(trace::WarpHandle handle) {
  WarpSlot* slot = find(handle);
  return slot == nullptr ? nullptr : &slot->lanes;
}

std::uint32_t SmPipeline::lane_store_end(trace::WarpHandle handle) const {
  const WarpSlot* slot = find(handle);
  return slot == nullptr
             ? 0
             : slot->lanes_base + static_cast<std::uint32_t>(slot->lanes.size());
}

void SmPipeline::end_of_stream(trace::WarpHandle handle) {
  Residence* resident = find_residence(handle);
  if (resident != nullptr) {
    sub_cores_[resident->sub_core]->warp(resident->local).exited = true;
    sub_cores_[resident->sub_core]->mark_frontend_dirty(resident->local);
    sub_cores_[resident->sub_core]->mark_drain_candidate(resident->local);
  }
}

void SmPipeline::release_drained(engine::Cycle now) {
  for (std::size_t sub_core_index = 0; sub_core_index < sub_cores_.size();
       ++sub_core_index) {
    std::uint64_t candidates = drain_candidate_masks_[sub_core_index];
    drain_candidate_masks_[sub_core_index] = 0;
    while (candidates != 0) {
      const std::size_t local = warp_mask::pop_first(candidates);
      SubCore& sub_core = *sub_cores_[sub_core_index];
      WarpSlot& slot = sub_core.warp(local);
      if (!slot.active) {
        continue;
      }
      resident_warp_visits_ += 1;
      const bool drained =
          slot.exited && slot.stream.empty() && slot.buffer_occupancy() == 0 &&
          !sub_core.warp_in_flight(local);
      if (!drained) {
        continue;
      }
      Residence* found = find_residence(slot.handle);
      if (found == nullptr) {
        continue;
      }
      const std::size_t at = static_cast<std::size_t>(found - residents_.data());
      const Residence resident = *found;
      cta_barriers_.retire_warp(now, resident.handle);
      drained_warps_.push_back(resident.handle);
      sub_core.deactivate_slot(local);
      slot.active = false;
      residents_.erase(residents_.begin() + static_cast<std::ptrdiff_t>(at));
    }
  }
}

void SmPipeline::take_drained_warps(std::vector<trace::WarpHandle>* out) {
  out->insert(out->end(), drained_warps_.begin(), drained_warps_.end());
  drained_warps_.clear();
}

void SmPipeline::tick(engine::Cycle now) {
  // The way into the memory hierarchy is decided before any sub-core runs.
  // Rotating the tick order below shares it only if it is free every cycle:
  // spec-05 section 6 makes it free every second cycle, and a rotation by the
  // cycle takes only two of its four values on cycles of one parity, so two
  // sub-cores would never be first and would starve. spec-04 section 9's table
  // is the measurement that separates the two arrangements.
  bool requesting[kSubCoreCount];
  for (std::uint32_t i = 0; i < kSubCoreCount; ++i) {
    requesting[i] = i < sub_cores_.size() && sub_cores_[i]->wants_memory_port(now);
  }
  memory_port_.arbitrate(requesting, kSubCoreCount);

  // The four contend for the shared instruction cache port and for the
  // double-precision pipe, and spec-04 states no arbitration between them. A
  // fixed order would give sub-core 0 both resources whenever two want them in
  // one cycle, which is a bias no part of the hardware has, so the order
  // rotates with the cycle.
  for (std::uint32_t i = 0; i < sub_cores_.size(); ++i) {
    const std::size_t at = (now + i) % sub_cores_.size();
    SubCore& core = *sub_cores_[at];
    if (!core.skip_idle_tick(now)) core.tick(now);
  }
  release_drained(now);
}

bool SmPipeline::on_memory_complete(engine::Cycle now, const MemoryCompletion& completion) {
  OutstandingAccess access;
  if (!tokens_.take(completion.token, &access)) {
    stats_.count(SmStats::kMemoryCompletionUnknownToken);
    if (fault_.is_ok()) {
      std::ostringstream detail;
      detail << "SM " << sm_id_ << " received completion for unknown token 0x"
             << std::hex << completion.token << std::dec << " at cycle " << now;
      fault_ = support::Status::error(support::diagnostic_id::kIntegrity,
                                      detail.str());
      finalize_statistics();
    }
    return false;
  }
  if (access.sub_core >= sub_cores_.size()) {
    if (fault_.is_ok()) {
      std::ostringstream detail;
      detail << "SM " << sm_id_ << " completion token 0x" << std::hex
             << completion.token << std::dec << " names sub-core "
             << access.sub_core << " outside the configured SM";
      fault_ = support::Status::error(support::diagnostic_id::kIntegrity,
                                      detail.str());
      finalize_statistics();
    }
    return false;
  }
  sub_cores_[access.sub_core]->on_completion(now, access);
  return true;
}

bool SmPipeline::busy() const {
  for (std::size_t i = 0; i < sub_cores_.size(); ++i) {
    if (sub_cores_[i]->busy()) {
      return true;
    }
  }
  return false;
}

std::uint64_t SmPipeline::issue_row_cache_hits() const {
  std::uint64_t total = 0;
  for (const std::unique_ptr<SubCore>& sub_core : sub_cores_) {
    total += sub_core->issue_row_cache_hits();
  }
  return total;
}

std::uint64_t SmPipeline::issue_row_cache_misses() const {
  std::uint64_t total = 0;
  for (const std::unique_ptr<SubCore>& sub_core : sub_cores_) {
    total += sub_core->issue_row_cache_misses();
  }
  return total;
}

std::uint64_t SmPipeline::issue_cycles() const {
  std::uint64_t total = 0;
  for (const std::unique_ptr<SubCore>& sub_core : sub_cores_) {
    total += sub_core->issue_cycles();
  }
  return total;
}

std::uint64_t SmPipeline::skipped_sub_core_ticks() const {
  std::uint64_t total = 0;
  for (const auto& sub_core : sub_cores_) {
    total += sub_core->skipped_ticks();
  }
  return total;
}

std::uint64_t SmPipeline::issue_slot_reclassifications() const {
  std::uint64_t total = 0;
  for (const std::unique_ptr<SubCore>& sub_core : sub_cores_) {
    total += sub_core->issue_slot_reclassifications();
  }
  return total;
}

std::uint64_t SmPipeline::issue_candidate_materializations() const {
  std::uint64_t total = 0;
  for (const std::unique_ptr<SubCore>& sub_core : sub_cores_) {
    total += sub_core->issue_candidate_materializations();
  }
  return total;
}

std::uint64_t SmPipeline::fetch_candidate_materializations() const {
  std::uint64_t total = 0;
  for (const std::unique_ptr<SubCore>& sub_core : sub_cores_) {
    total += sub_core->fetch_candidate_materializations();
  }
  return total;
}

std::uint64_t SmPipeline::decode_candidate_materializations() const {
  std::uint64_t total = 0;
  for (const std::unique_ptr<SubCore>& sub_core : sub_cores_) {
    total += sub_core->decode_candidate_materializations();
  }
  return total;
}

std::uint64_t SmPipeline::inflight_records_visited() const {
  std::uint64_t total = 0;
  for (const std::unique_ptr<SubCore>& sub_core : sub_cores_) {
    total += sub_core->inflight_records_visited();
  }
  return total;
}

std::uint64_t SmPipeline::completion_records_visited() const {
  std::uint64_t total = 0;
  for (const std::unique_ptr<SubCore>& sub_core : sub_cores_) {
    total += sub_core->completion_records_visited();
  }
  return total;
}

std::uint64_t SmPipeline::inflight_max_size() const {
  std::uint64_t total = 0;
  for (const std::unique_ptr<SubCore>& sub_core : sub_cores_) {
    total += sub_core->inflight_max_size();
  }
  return total;
}

std::uint64_t SmPipeline::completion_max_size() const {
  std::uint64_t total = 0;
  for (const std::unique_ptr<SubCore>& sub_core : sub_cores_) {
    total += sub_core->completion_max_size();
  }
  return total;
}

}  // namespace model
}  // namespace nvarchsim
