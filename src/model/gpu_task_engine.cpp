#include "model/gpu_task_engine.h"

#include <algorithm>
#include <limits>
#include <sstream>
#include <string>
#include <utility>

#include "support/diagnostic.h"
#include "support/parameter_provenance.h"
#include "model/target_tiers.h"

namespace nvarchsim {
namespace model {
namespace {

support::Status read_u32(const support::ConfigTree& config, const char* key,
                         std::uint32_t* out) {
  std::uint64_t value = 0;
  const support::Status read = config.get_u64(key, &value);
  if (!read.is_ok()) {
    return read;
  }
  if (value == 0 || value > std::numeric_limits<std::uint32_t>::max()) {
    return support::Status::error(support::diagnostic_id::kParameterDomain,
                                  std::string(key) + " is not a positive 32-bit value");
  }
  *out = static_cast<std::uint32_t>(value);
  return support::Status::ok();
}

std::uint32_t round_up(std::uint32_t value, std::uint32_t granularity) {
  return ((value + granularity - 1u) / granularity) * granularity;
}

}  // namespace

support::Status load_gpu_target_parameters(const support::ConfigTree& config,
                                           GpuTargetParameters* out) {
  GpuTargetParameters params = {};
  struct Field {
    const char* key;
    std::uint32_t* value;
  };
  const Field fields[] = {
      {"target.sm_count", &params.sm_count},
      {"target.sms_per_tpc", &params.sms_per_tpc},
      {"target.warp_size", &params.warp_size},
      {"target.max_threads_per_block", &params.max_threads_per_block},
      {"target.max_threads_per_sm", &params.max_threads_per_sm},
      {"target.max_warps_per_sm", &params.max_warps_per_sm},
      {"target.max_ctas_per_sm", &params.max_ctas_per_sm},
      {"target.registers_per_sm", &params.registers_per_sm},
      {"target.register_allocation_granularity", &params.register_allocation_granularity},
      {"target.register_subpartitions", &params.register_subpartitions},
      {"target.shared_memory_per_sm_bytes", &params.shared_memory_per_sm_bytes},
      {"target.shared_allocation_granularity", &params.shared_allocation_granularity},
      {"target.reserved_shared_memory_per_block_bytes",
       &params.reserved_shared_memory_per_block_bytes},
      {"target.shared_memory_per_block_optin_bytes",
       &params.shared_memory_per_block_optin_bytes},
      {"target.kernel_activation_cycles", &params.kernel_activation_cycles},
  };

  std::vector<std::string> hardware_keys;
  for (std::size_t i = 0; i < sizeof(fields) / sizeof(fields[0]); ++i) {
    const support::Status read = read_u32(config, fields[i].key, fields[i].value);
    if (!read.is_ok()) {
      return read;
    }
    hardware_keys.push_back(fields[i].key);
  }
  const support::Status carveouts = load_indexed_byte_tiers(
      config, "target.shared_carveout", &params.shared_carveout_bytes);
  if (!carveouts.is_ok()) return carveouts;
  std::string placement_kind;
  support::Status status =
      config.get_str("target.cta_placement.kind", &placement_kind);
  if (!status.is_ok()) {
    return status;
  }
  if (placement_kind == "tpc_cyclic") {
    params.cta_placement_kind = CtaPlacementKind::TpcCyclic;
    params.cta_raster_bundle_max = 1;
  } else if (placement_kind == "cwd_feedback") {
    params.cta_placement_kind = CtaPlacementKind::CwdFeedback;
    status = read_u32(config, "target.cta_placement.raster_bundle_max",
                      &params.cta_raster_bundle_max);
    if (!status.is_ok()) {
      return status;
    }
    hardware_keys.push_back("target.cta_placement.raster_bundle_max");
  } else {
    return support::Status::error(
        support::diagnostic_id::kParameterDomain,
        "target.cta_placement.kind is \"" + placement_kind +
            "\", expected tpc_cyclic or cwd_feedback");
  }
  const support::Status provenance =
      support::check_parameter_provenance(config, hardware_keys);
  if (!provenance.is_ok()) {
    return provenance;
  }
  if (params.registers_per_sm % params.register_subpartitions != 0 ||
      params.max_warps_per_sm % params.register_subpartitions != 0) {
    return support::Status::error(
        support::diagnostic_id::kParameterDomain,
        "target registers and resident warps must divide evenly across "
        "target.register_subpartitions");
  }
  if (params.sm_count % params.sms_per_tpc != 0) {
    return support::Status::error(
        support::diagnostic_id::kParameterDomain,
        "target.sm_count is not divisible by target.sms_per_tpc");
  }
  if (params.max_threads_per_sm / params.warp_size != params.max_warps_per_sm) {
    return support::Status::error(
        support::diagnostic_id::kParameterDomain,
        "target.max_threads_per_sm / target.warp_size does not equal target.max_warps_per_sm");
  }
  if (!std::is_sorted(params.shared_carveout_bytes.begin(),
                      params.shared_carveout_bytes.end()) ||
      std::adjacent_find(params.shared_carveout_bytes.begin(),
                         params.shared_carveout_bytes.end()) !=
          params.shared_carveout_bytes.end() ||
      params.shared_carveout_bytes.back() != params.shared_memory_per_sm_bytes) {
    return support::Status::error(
        support::diagnostic_id::kParameterDomain,
        "target shared carveout tiers must be strictly ascending and the maximum must equal "
        "target.shared_memory_per_sm_bytes");
  }
  *out = params;
  return support::Status::ok();
}

GpuTaskStats::GpuTaskStats()
    : admission_attempts(0),
      admitted_ctas(0),
      capacity_refusals(0),
      permanent_refusals(0),
      released_ctas(0),
      initial_wave_admissions(0),
      feedback_admissions(0) {}

GpuTaskEngine::GpuTaskEngine()
    : parameters_(),
      modeled_sm_count_(0),
      sms_(),
      sm_order_(),
      next_sm_order_(0),
      launch_active_(false),
      launch_seq_(0),
      launch_cta_count_(0),
      launch_admitted_(0),
      empty_sm_capacity_(0),
      raster_bundle_(1),
      initial_targets_(),
      feedback_targets_(),
      live_allocations_(),
      last_status_(),
      stats_() {}

support::Status GpuTaskEngine::configure(const support::ConfigTree& config,
                                         std::uint32_t modeled_sm_count) {
  if (launch_active_ || !live_allocations_.empty()) {
    return integrity_error(
        "task-engine configuration changed while a CTA placement is active");
  }
  const support::Status loaded = load_gpu_target_parameters(config, &parameters_);
  if (!loaded.is_ok()) {
    last_status_ = loaded;
    return loaded;
  }
  const std::uint32_t selected_sm_count =
      modeled_sm_count == 0 ? parameters_.sm_count : modeled_sm_count;
  if (selected_sm_count > parameters_.sm_count) {
    last_status_ = support::Status::error(
        support::diagnostic_id::kParameterDomain,
        "modeled SM count " + std::to_string(selected_sm_count) +
            " exceeds target.sm_count " + std::to_string(parameters_.sm_count));
    return last_status_;
  }
  if (selected_sm_count != 1 &&
      selected_sm_count % parameters_.sms_per_tpc != 0) {
    last_status_ = support::Status::error(
        support::diagnostic_id::kParameterDomain,
        "modeled SM count must be 1 or contain complete target TPCs of " +
            std::to_string(parameters_.sms_per_tpc) + " SMs");
    return last_status_;
  }
  modeled_sm_count_ = selected_sm_count;
  SmResources empty = {};
  empty.warps_per_subpartition.assign(parameters_.register_subpartitions, 0);
  empty.registers.assign(parameters_.register_subpartitions, 0);
  sms_.assign(modeled_sm_count_, empty);
  sm_order_.clear();
  for (std::uint32_t lane = 0; lane < parameters_.sms_per_tpc; ++lane) {
    for (std::uint32_t sm = lane; sm < modeled_sm_count_;
         sm += parameters_.sms_per_tpc) {
      sm_order_.push_back(sm);
    }
  }
  next_sm_order_ = 0;
  launch_active_ = false;
  launch_seq_ = 0;
  launch_cta_count_ = 0;
  launch_admitted_ = 0;
  empty_sm_capacity_ = 0;
  raster_bundle_ = 1;
  initial_targets_.clear();
  feedback_targets_.clear();
  live_allocations_.clear();
  last_status_ = support::Status::ok();
  stats_ = GpuTaskStats();
  return support::Status::ok();
}

support::Status GpuTaskEngine::integrity_error(const std::string& detail) {
  last_status_ = support::Status::error(support::diagnostic_id::kIntegrity, detail);
  return last_status_;
}

bool GpuTaskEngine::same_allocation(const CtaAllocation& left,
                                    const CtaAllocation& right) {
  return left.slot.sm_id == right.slot.sm_id &&
         left.slot.slot_index == right.slot.slot_index &&
         left.launch_seq == right.launch_seq && left.threads == right.threads &&
         left.warps == right.warps && left.shared_bytes == right.shared_bytes &&
         left.subcore_base == right.subcore_base &&
         left.registers_per_warp == right.registers_per_warp &&
         left.placement_phase == right.placement_phase &&
         left.warps_per_subpartition == right.warps_per_subpartition &&
         left.registers_per_subpartition == right.registers_per_subpartition;
}

const char* GpuTaskEngine::placement_kind() const {
  return parameters_.cta_placement_kind == CtaPlacementKind::CwdFeedback
             ? "cwd_feedback"
             : "tpc_cyclic";
}

support::Status GpuTaskEngine::resources_for(const CtaDescriptor& request,
                                             CtaAllocation* out) const {
  const std::uint64_t threads64 = static_cast<std::uint64_t>(request.block[0]) *
                                  request.block[1] * request.block[2];
  if (threads64 == 0 || threads64 > parameters_.max_threads_per_block) {
    return support::Status::error(
        support::diagnostic_id::kCtaNotAdmitted,
        "CTA thread count " + std::to_string(threads64) + " exceeds target.max_threads_per_block " +
            std::to_string(parameters_.max_threads_per_block));
  }
  if (request.shared_bytes > parameters_.shared_memory_per_block_optin_bytes) {
    return support::Status::error(
        support::diagnostic_id::kCtaNotAdmitted,
        "CTA shared memory " + std::to_string(request.shared_bytes) +
            " exceeds target.shared_memory_per_block_optin_bytes " +
            std::to_string(parameters_.shared_memory_per_block_optin_bytes));
  }

  CtaAllocation allocation = {};
  allocation.warps_per_subpartition.assign(parameters_.register_subpartitions, 0);
  allocation.registers_per_subpartition.assign(parameters_.register_subpartitions, 0);
  allocation.threads = static_cast<std::uint32_t>(threads64);
  allocation.warps =
      (allocation.threads + parameters_.warp_size - 1u) / parameters_.warp_size;
  allocation.shared_bytes = round_up(
      request.shared_bytes + parameters_.reserved_shared_memory_per_block_bytes,
      parameters_.shared_allocation_granularity);

  const std::uint64_t registers_per_warp64 =
      static_cast<std::uint64_t>(request.register_count) * parameters_.warp_size;
  if (registers_per_warp64 > std::numeric_limits<std::uint32_t>::max()) {
    return support::Status::error(support::diagnostic_id::kCtaNotAdmitted,
                                  "CTA register request does not fit 32-bit accounting");
  }
  allocation.registers_per_warp =
      round_up(static_cast<std::uint32_t>(registers_per_warp64),
               parameters_.register_allocation_granularity);
  const std::uint32_t registers_per_partition =
      parameters_.registers_per_sm / parameters_.register_subpartitions;
  if (allocation.registers_per_warp > registers_per_partition) {
    return support::Status::error(
        support::diagnostic_id::kCtaNotAdmitted,
        "one CTA warp requires more registers than one target register subpartition holds");
  }
  place_on_subpartition(0, &allocation);
  const std::uint32_t warps_per_partition =
      parameters_.max_warps_per_sm / parameters_.register_subpartitions;
  for (std::uint32_t p = 0; p < parameters_.register_subpartitions; ++p) {
    if (allocation.warps_per_subpartition[p] > warps_per_partition ||
        allocation.registers_per_subpartition[p] > registers_per_partition) {
      return support::Status::error(
          support::diagnostic_id::kCtaNotAdmitted,
          "CTA warp resources cannot fit in the target register subpartitions");
    }
  }
  if (allocation.shared_bytes > parameters_.shared_memory_per_sm_bytes ||
      allocation.warps > parameters_.max_warps_per_sm ||
      allocation.threads > parameters_.max_threads_per_sm) {
    return support::Status::error(support::diagnostic_id::kCtaNotAdmitted,
                                  "CTA cannot fit on an empty SM");
  }
  *out = allocation;
  return support::Status::ok();
}

void GpuTaskEngine::place_on_subpartition(std::uint32_t base,
                                         CtaAllocation* allocation) const {
  allocation->subcore_base = base;
  for (std::uint32_t p = 0; p < parameters_.register_subpartitions; ++p) {
    allocation->warps_per_subpartition[p] = 0;
    allocation->registers_per_subpartition[p] = 0;
  }
  for (std::uint32_t warp = 0; warp < allocation->warps; ++warp) {
    const std::uint32_t p = (base + warp) % parameters_.register_subpartitions;
    allocation->warps_per_subpartition[p] += 1;
    allocation->registers_per_subpartition[p] += allocation->registers_per_warp;
  }
}

bool GpuTaskEngine::fits_resources(const SmResources& sm, const CtaAllocation& allocation,
                                   bool include_shared) const {
  if (sm.ctas + 1u > parameters_.max_ctas_per_sm ||
      sm.threads + allocation.threads > parameters_.max_threads_per_sm ||
      sm.warps + allocation.warps > parameters_.max_warps_per_sm ||
      (include_shared &&
       sm.shared_bytes + allocation.shared_bytes > parameters_.shared_memory_per_sm_bytes)) {
    return false;
  }
  const std::uint32_t registers_per_partition =
      parameters_.registers_per_sm / parameters_.register_subpartitions;
  const std::uint32_t warps_per_partition =
      parameters_.max_warps_per_sm / parameters_.register_subpartitions;
  for (std::uint32_t p = 0; p < parameters_.register_subpartitions; ++p) {
    if (sm.warps_per_subpartition[p] + allocation.warps_per_subpartition[p] >
        warps_per_partition) {
      return false;
    }
    if (sm.registers[p] + allocation.registers_per_subpartition[p] >
        registers_per_partition) {
      return false;
    }
  }
  return true;
}

bool GpuTaskEngine::fits(std::uint32_t sm_id, const CtaAllocation& allocation) const {
  return fits_resources(sms_[sm_id], allocation, true);
}

std::uint32_t GpuTaskEngine::resident_capacity(
    const CtaAllocation& requested, bool include_shared) const {
  SmResources resident = {};
  resident.warps_per_subpartition.assign(parameters_.register_subpartitions, 0);
  resident.registers.assign(parameters_.register_subpartitions, 0);
  CtaAllocation allocation = requested;
  while (resident.ctas < parameters_.max_ctas_per_sm) {
    bool placed = false;
    for (std::uint32_t offset = 0; offset < parameters_.register_subpartitions;
         ++offset) {
      const std::uint32_t base =
          (resident.next_subpartition + offset) %
          parameters_.register_subpartitions;
      place_on_subpartition(base, &allocation);
      if (fits_resources(resident, allocation, include_shared)) {
        placed = true;
        break;
      }
    }
    if (!placed) {
      break;
    }
    resident.ctas += 1;
    resident.threads += allocation.threads;
    resident.warps += allocation.warps;
    resident.shared_bytes += allocation.shared_bytes;
    for (std::uint32_t p = 0; p < parameters_.register_subpartitions; ++p) {
      resident.warps_per_subpartition[p] +=
          allocation.warps_per_subpartition[p];
      resident.registers[p] += allocation.registers_per_subpartition[p];
    }
    resident.next_subpartition =
        (allocation.subcore_base + allocation.warps) %
        parameters_.register_subpartitions;
  }
  return resident.ctas;
}

void GpuTaskEngine::build_initial_targets(std::uint64_t cta_count,
                                          std::uint32_t resident_capacity) {
  const std::uint64_t wave_capacity =
      static_cast<std::uint64_t>(resident_capacity) * modeled_sm_count_;
  const std::uint64_t initial_count = std::min(cta_count, wave_capacity);
  const std::uint64_t grid_share =
      cta_count / modeled_sm_count_ +
      (cta_count % modeled_sm_count_ != 0 ? 1u : 0u);
  const std::uint64_t grid_bundle = grid_share > 1 ? grid_share - 1u : 1u;
  raster_bundle_ = static_cast<std::uint32_t>(std::min<std::uint64_t>(
      parameters_.cta_raster_bundle_max,
      std::min<std::uint64_t>(resident_capacity, grid_bundle)));

  std::vector<std::uint32_t> remaining(modeled_sm_count_, 0);
  const std::uint64_t quotient = initial_count / modeled_sm_count_;
  const std::uint64_t remainder = initial_count % modeled_sm_count_;
  for (std::size_t rank = 0; rank < remaining.size(); ++rank) {
    remaining[rank] = static_cast<std::uint32_t>(
        quotient + (rank < remainder ? 1u : 0u));
  }

  initial_targets_.clear();
  initial_targets_.reserve(static_cast<std::size_t>(initial_count));
  while (initial_targets_.size() < initial_count) {
    for (std::size_t rank = 0; rank < remaining.size(); ++rank) {
      const std::uint32_t assigned =
          std::min(raster_bundle_, remaining[rank]);
      for (std::uint32_t i = 0; i < assigned; ++i) {
        initial_targets_.push_back(sm_order_[rank]);
      }
      remaining[rank] -= assigned;
    }
  }
}

support::Status GpuTaskEngine::begin_launch(const CtaDescriptor& request,
                                            std::uint64_t cta_count) {
  if (modeled_sm_count_ == 0 || sms_.empty()) {
    return integrity_error(
        "CTA placement began before task-engine configuration completed");
  }
  if (launch_active_) {
    return integrity_error("CTA placement began launch " +
                           std::to_string(request.launch_seq) +
                           " while launch " + std::to_string(launch_seq_) +
                           " is active");
  }
  if (cta_count == 0) {
    return integrity_error("CTA placement began an empty launch");
  }
  for (std::size_t sm = 0; sm < sms_.size(); ++sm) {
    if (sms_[sm].ctas != 0) {
      return integrity_error(
          "CTA placement began a launch while an SM still owns a CTA");
    }
  }
  if (!live_allocations_.empty()) {
    return integrity_error(
        "CTA placement began a launch while an allocation is still live");
  }

  CtaAllocation allocation;
  const support::Status resources = resources_for(request, &allocation);
  if (!resources.is_ok()) {
    last_status_ = resources;
    return resources;
  }
  const std::uint32_t capacity = resident_capacity(allocation, true);
  if (capacity == 0) {
    last_status_ = support::Status::error(
        support::diagnostic_id::kCtaNotAdmitted,
        "CTA placement computed zero resident CTAs for launch " +
            std::to_string(request.launch_seq));
    return last_status_;
  }

  launch_active_ = true;
  launch_seq_ = request.launch_seq;
  launch_cta_count_ = cta_count;
  launch_admitted_ = 0;
  empty_sm_capacity_ = capacity;
  raster_bundle_ = 1;
  initial_targets_.clear();
  feedback_targets_.clear();
  if (parameters_.cta_placement_kind == CtaPlacementKind::CwdFeedback) {
    build_initial_targets(cta_count, capacity);
  }
  last_status_ = support::Status::ok();
  return support::Status::ok();
}

support::Status GpuTaskEngine::end_launch(std::uint32_t launch_seq) {
  if (!launch_active_ || launch_seq != launch_seq_) {
    return integrity_error("CTA placement ended launch " +
                           std::to_string(launch_seq) + " while launch " +
                           std::to_string(launch_seq_) + " is active");
  }
  if (launch_admitted_ != launch_cta_count_) {
    return integrity_error("CTA placement ended launch after admitting " +
                           std::to_string(launch_admitted_) + " of " +
                           std::to_string(launch_cta_count_) + " CTAs");
  }
  for (std::size_t sm = 0; sm < sms_.size(); ++sm) {
    if (sms_[sm].ctas != 0) {
      return integrity_error(
          "CTA placement ended a launch while an SM still owns a CTA");
    }
  }
  if (!live_allocations_.empty()) {
    return integrity_error(
        "CTA placement ended a launch while an allocation is still live");
  }
  launch_active_ = false;
  initial_targets_.clear();
  feedback_targets_.clear();
  last_status_ = support::Status::ok();
  return support::Status::ok();
}

support::Status GpuTaskEngine::select_shared_carveout(
    const CtaDescriptor& request, std::uint32_t* carveout_bytes) const {
  if (carveout_bytes == nullptr) {
    return support::Status::error(
        support::diagnostic_id::kIntegrity,
        "shared carveout selection was given a null destination");
  }
  if (modeled_sm_count_ == 0 || parameters_.shared_carveout_bytes.empty()) {
    return support::Status::error(
        support::diagnostic_id::kIntegrity,
        "shared carveout selection was attempted before task-engine configuration");
  }
  CtaAllocation allocation;
  support::Status status = resources_for(request, &allocation);
  if (!status.is_ok()) {
    return status;
  }

  const std::uint64_t requested =
      static_cast<std::uint64_t>(allocation.shared_bytes) *
      resident_capacity(allocation, false);
  for (std::uint32_t tier : parameters_.shared_carveout_bytes) {
    if (requested <= tier) {
      *carveout_bytes = tier;
      return support::Status::ok();
    }
  }
  *carveout_bytes = parameters_.shared_carveout_bytes.back();
  return support::Status::ok();
}

bool GpuTaskEngine::admit_to_sm(std::uint32_t sm_id,
                                CtaAllocation* allocation) {
  SmResources& sm = sms_[sm_id];
  bool placed = false;
  for (std::uint32_t base_offset = 0;
       base_offset < parameters_.register_subpartitions; ++base_offset) {
    const std::uint32_t base =
        (sm.next_subpartition + base_offset) %
        parameters_.register_subpartitions;
    place_on_subpartition(base, allocation);
    if (fits(sm_id, *allocation)) {
      placed = true;
      break;
    }
  }
  if (!placed) {
    return false;
  }
  sm.ctas += 1;
  sm.threads += allocation->threads;
  sm.warps += allocation->warps;
  sm.shared_bytes += allocation->shared_bytes;
  for (std::uint32_t p = 0; p < parameters_.register_subpartitions; ++p) {
    sm.warps_per_subpartition[p] += allocation->warps_per_subpartition[p];
    sm.registers[p] += allocation->registers_per_subpartition[p];
  }
  allocation->slot.sm_id = sm_id;
  allocation->slot.slot_index = sm.next_slot++;
  sm.next_subpartition =
      (allocation->subcore_base + allocation->warps) %
      parameters_.register_subpartitions;
  return true;
}

bool GpuTaskEngine::admit_to_sm_recorded(std::uint32_t sm_id,
                                         CtaAllocation* allocation) {
  // Reserve the identity before consuming resources. If placement is refused,
  // removing this provisional record restores the exact pre-admission state;
  // a duplicate identity is therefore never allowed to partially consume an
  // SM.
  allocation->slot.sm_id = sm_id;
  allocation->slot.slot_index = sms_[sm_id].next_slot;
  const std::pair<std::uint32_t, std::uint32_t> key(
      allocation->slot.sm_id, allocation->slot.slot_index);
  const std::pair<std::map<std::pair<std::uint32_t, std::uint32_t>, CtaAllocation>::iterator,
                  bool>
      inserted = live_allocations_.insert(std::make_pair(key, *allocation));
  if (!inserted.second) {
    integrity_error("CTA admission reused live slot " +
                    std::to_string(allocation->slot.slot_index) +
                    " on SM " + std::to_string(allocation->slot.sm_id));
    return false;
  }
  if (!admit_to_sm(sm_id, allocation)) {
    live_allocations_.erase(key);
    return false;
  }
  inserted.first->second = *allocation;
  return true;
}

bool GpuTaskEngine::admit(const CtaDescriptor& request, CtaAllocation* out) {
  stats_.admission_attempts += 1;
  if (out == nullptr) {
    stats_.permanent_refusals += 1;
    integrity_error("CTA admission was given a null allocation destination");
    return false;
  }
  if (sms_.empty()) {
    stats_.permanent_refusals += 1;
    integrity_error("CTA admission was attempted before task-engine configuration");
    return false;
  }
  CtaAllocation allocation;
  last_status_ = resources_for(request, &allocation);
  if (!last_status_.is_ok()) {
    stats_.permanent_refusals += 1;
    return false;
  }
  allocation.launch_seq = request.launch_seq;
  allocation.placement_phase = CtaAllocation::PlacementPhase::Legacy;

  if (!launch_active_ || request.launch_seq != launch_seq_) {
    stats_.permanent_refusals += 1;
    last_status_ = support::Status::error(
        support::diagnostic_id::kIntegrity,
        "CTA admission for launch " + std::to_string(request.launch_seq) +
            " has no matching placement envelope");
    return false;
  }
  if (launch_admitted_ >= launch_cta_count_) {
    stats_.permanent_refusals += 1;
    last_status_ = support::Status::error(
        support::diagnostic_id::kIntegrity,
        "CTA admission exceeds the declared count of launch " +
            std::to_string(request.launch_seq));
    return false;
  }

  if (parameters_.cta_placement_kind == CtaPlacementKind::CwdFeedback) {
    std::uint32_t sm_id = 0;
    bool consumes_feedback = false;
    if (launch_admitted_ < initial_targets_.size()) {
      sm_id = initial_targets_[static_cast<std::size_t>(launch_admitted_)];
      allocation.placement_phase = CtaAllocation::PlacementPhase::InitialWave;
    } else {
      if (feedback_targets_.empty()) {
        stats_.capacity_refusals += 1;
        last_status_ = support::Status::ok();
        return false;
      }
      sm_id = feedback_targets_.front();
      consumes_feedback = true;
      allocation.placement_phase = CtaAllocation::PlacementPhase::Feedback;
    }
    if (!admit_to_sm_recorded(sm_id, &allocation)) {
      if (!last_status_.is_ok()) {
        stats_.permanent_refusals += 1;
        return false;
      }
      stats_.capacity_refusals += 1;
      last_status_ = support::Status::ok();
      return false;
    }
    if (consumes_feedback) {
      feedback_targets_.pop_front();
      stats_.feedback_admissions += 1;
    } else {
      stats_.initial_wave_admissions += 1;
    }
    launch_admitted_ += 1;
    stats_.admitted_ctas += 1;
    last_status_ = support::Status::ok();
    *out = allocation;
    return true;
  }

  for (std::uint32_t offset = 0; offset < modeled_sm_count_; ++offset) {
    const std::uint32_t order =
        (next_sm_order_ + offset) % modeled_sm_count_;
    const std::uint32_t sm_id = sm_order_[order];
    if (!admit_to_sm_recorded(sm_id, &allocation)) {
      if (!last_status_.is_ok()) {
        stats_.permanent_refusals += 1;
        return false;
      }
      continue;
    }
    next_sm_order_ = (order + 1u) % modeled_sm_count_;
    launch_admitted_ += 1;
    stats_.admitted_ctas += 1;
    last_status_ = support::Status::ok();
    *out = allocation;
    return true;
  }

  stats_.capacity_refusals += 1;
  last_status_ = support::Status::ok();
  return false;
}

support::Status GpuTaskEngine::release(const CtaAllocation& allocation) {
  if (allocation.slot.sm_id >= sms_.size()) {
    return integrity_error("CTA release names SM " +
                           std::to_string(allocation.slot.sm_id) +
                           " outside the modeled target");
  }
  const std::pair<std::uint32_t, std::uint32_t> key(
      allocation.slot.sm_id, allocation.slot.slot_index);
  const std::map<std::pair<std::uint32_t, std::uint32_t>, CtaAllocation>::const_iterator
      live = live_allocations_.find(key);
  if (live == live_allocations_.end()) {
    return integrity_error("CTA release names slot " +
                           std::to_string(allocation.slot.slot_index) +
                           " on SM " + std::to_string(allocation.slot.sm_id) +
                           " which is not live");
  }
  if (!same_allocation(live->second, allocation)) {
    return integrity_error("CTA release does not match the allocation recorded for slot " +
                           std::to_string(allocation.slot.slot_index) +
                           " on SM " + std::to_string(allocation.slot.sm_id));
  }
  SmResources& sm = sms_[allocation.slot.sm_id];
  if (sm.ctas == 0 || sm.threads < allocation.threads || sm.warps < allocation.warps ||
      sm.shared_bytes < allocation.shared_bytes) {
    return integrity_error("CTA release would underflow SM resources on SM " +
                           std::to_string(allocation.slot.sm_id));
  }
  for (std::uint32_t p = 0; p < parameters_.register_subpartitions; ++p) {
    if (sm.warps_per_subpartition[p] < allocation.warps_per_subpartition[p] ||
        sm.registers[p] < allocation.registers_per_subpartition[p]) {
      return integrity_error("CTA release would underflow register resources on SM " +
                             std::to_string(allocation.slot.sm_id));
    }
  }
  sm.ctas -= 1;
  sm.threads -= allocation.threads;
  sm.warps -= allocation.warps;
  sm.shared_bytes -= allocation.shared_bytes;
  for (std::uint32_t p = 0; p < parameters_.register_subpartitions; ++p) {
    sm.warps_per_subpartition[p] -= allocation.warps_per_subpartition[p];
    sm.registers[p] -= allocation.registers_per_subpartition[p];
  }
  live_allocations_.erase(live);
  stats_.released_ctas += 1;
  if (launch_active_ &&
      parameters_.cta_placement_kind == CtaPlacementKind::CwdFeedback &&
      allocation.launch_seq == launch_seq_) {
    feedback_targets_.push_back(allocation.slot.sm_id);
  }
  last_status_ = support::Status::ok();
  return last_status_;
}

std::uint32_t GpuTaskEngine::resident_ctas(std::uint32_t sm_id) const {
  return sm_id < sms_.size() ? sms_[sm_id].ctas : 0;
}

}  // namespace model
}  // namespace nvarchsim
