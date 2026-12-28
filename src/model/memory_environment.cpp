#include "model/memory_environment.h"

#include <algorithm>
#include <sstream>
#include <utility>

#include "model/memory_coalescer.h"
#include "support/diagnostic.h"

namespace nvarchsim {
namespace model {

namespace {

bool release_precedes(std::uint32_t allocation_id, std::uint64_t offset,
                      std::uint32_t other_allocation, std::uint64_t other_offset) {
  if (allocation_id != other_allocation) {
    return allocation_id < other_allocation;
  }
  return offset < other_offset;
}

// The name a run selects a fidelity or an environment by. Neither key has a
// default in any file this plan ships, for the reason support::load_config
// refuses a key defined twice rather than overriding: a default here would make
// a run that varies either of them require an edit to a layer's file.
support::Status read_selection(const support::ConfigTree& config, const char* key,
                               std::string* out) {
  return config.get_str(key, out);
}

}  // namespace

SpinloopReleaseMap::SpinloopReleaseMap(std::uint32_t max_entries)
    : releases_(), max_entries_(max_entries) {}

bool SpinloopReleaseMap::publish(engine::Cycle now, std::uint32_t allocation_id,
                                 std::uint64_t offset, std::uint64_t value) {
  std::size_t at = 0;
  while (at < releases_.size() &&
         release_precedes(releases_[at].allocation_id, releases_[at].offset, allocation_id,
                          offset)) {
    ++at;
  }
  if (at < releases_.size() && releases_[at].allocation_id == allocation_id &&
      releases_[at].offset == offset) {
    releases_[at].value = value;
    releases_[at].visible_from = now;
    return true;
  }
  if (releases_.size() >= max_entries_) {
    return false;
  }

  Release release;
  release.allocation_id = allocation_id;
  release.offset = offset;
  release.value = value;
  release.visible_from = now;
  releases_.insert(releases_.begin() + static_cast<std::ptrdiff_t>(at), release);
  return true;
}

bool SpinloopReleaseMap::observe(engine::Cycle now, std::uint32_t allocation_id,
                                 std::uint64_t offset, std::uint64_t* out) const {
  for (std::size_t at = 0; at < releases_.size(); ++at) {
    if (releases_[at].allocation_id == allocation_id && releases_[at].offset == offset) {
      // Not observable before the cycle the releasing access completed. A wait
      // that ended early would be a value read before it was written.
      if (now < releases_[at].visible_from) {
        return false;
      }
      *out = releases_[at].value;
      return true;
    }
  }
  return false;
}

std::size_t SpinloopReleaseMap::size() const { return releases_.size(); }

SingleClientEnvironment::SingleClientEnvironment(engine::Engine& engine,
                                                 const MemoryParams& params,
                                                 const LatencyTable& table,
                                                 std::unique_ptr<MemoryModel> model)
    : engine_(engine),
      params_(params),
      table_(table),
      model_(std::move(model)),
      prt_(params.prt_entries),
      constants_(params),
      releases_(params.release_map_max_entries),
      release_map_(&releases_),
      translation_(nullptr),
      lines_of_slot_(params.prt_entries, 0),
      sink_(nullptr),
      fault_sink_(nullptr),
      sm_id_(0),
      attached_(false),
      cta_resident_(false),
      last_prt_wait_cycle_(0),
      last_port_wait_cycle_(0),
      had_prt_wait_(false),
      had_port_wait_(false),
      stats_(),
      last_error_() {}

SingleClientEnvironment::~SingleClientEnvironment() {}

void SingleClientEnvironment::record_fault(const support::Status& status) {
  if (!status.is_ok() && last_error_.is_ok()) {
    last_error_ = status;
    if (fault_sink_ != nullptr) {
      fault_sink_->on_environment_fault(last_error_);
    }
  }
}

void SingleClientEnvironment::attach(std::uint32_t sm_id, MemoryCompletionSink* sink) {
  sm_id_ = sm_id;
  sink_ = sink;
  attached_ = true;
}

void SingleClientEnvironment::bind_fault_sink(EnvironmentFaultSink* sink) {
  fault_sink_ = sink;
  if (fault_sink_ != nullptr && !last_error_.is_ok()) {
    fault_sink_->on_environment_fault(last_error_);
  }
}

MemoryAdmission SingleClientEnvironment::admission(std::uint32_t sm_id) const {
  MemoryAdmission result = {};
  result.block = MemoryAdmissionBlock::Unavailable;
  if (!attached_ || sm_id != sm_id_) {
    // This environment serves one SM. A second one is Stage 6's shared
    // environment, and admitting it here would give it a hierarchy with no
    // contention from the first, which is a wrong number rather than a refusal.
    return result;
  }

  const engine::Cycle now = engine_.now();

  if (!prt_.has_free_entry()) {
    if (!had_prt_wait_ || last_prt_wait_cycle_ != now) {
      stats_.prt_wait_cycles.add(1);
      last_prt_wait_cycle_ = now;
      had_prt_wait_ = true;
    }
    result.block = MemoryAdmissionBlock::PrtFull;
    return result;
  }

  const engine::Cycle port_ready = model_->port_ready_cycle(now);
  if (port_ready > now) {
    if (!had_port_wait_ || last_port_wait_cycle_ != now) {
      stats_.l1_port_wait_cycles.add(1);
      last_port_wait_cycle_ = now;
      had_port_wait_ = true;
    }
    result.block = MemoryAdmissionBlock::PortBusy;
    result.has_ready_cycle = true;
    result.ready_cycle = port_ready;
    return result;
  }

  result.accepted = true;
  result.block = MemoryAdmissionBlock::None;
  result.has_ready_cycle = true;
  result.ready_cycle = now;
  return result;
}

void SingleClientEnvironment::account_admission_wait(
    MemoryAdmissionBlock block, engine::Cycle cycles) {
  if (block == MemoryAdmissionBlock::PrtFull) {
    stats_.prt_wait_cycles.add(cycles);
    had_prt_wait_ = false;
  } else if (block == MemoryAdmissionBlock::PortBusy) {
    stats_.l1_port_wait_cycles.add(cycles);
    had_port_wait_ = false;
  }
}

std::uint32_t SingleClientEnvironment::line_bytes_for(trace::MemorySpace space) const {
  // The constant caches have their own line size, so a constant access
  // coalesces against that one. Every other space reads the L1 and L2 line of
  // architecture quantity A2.
  if (space == trace::MemorySpace::Constant) {
    return params_.constant_line_bytes;
  }
  return params_.line_bytes;
}

support::Status SingleClientEnvironment::submit(const MemoryAccess& access) {
  if (!attached_) {
    return support::Status::error(support::diagnostic_id::kAccessMalformed,
                                  "submit before attach: the environment has no sink to "
                                  "deliver the completion to");
  }
  if (access.sm_id != sm_id_) {
    std::ostringstream detail;
    detail << "access from sm " << access.sm_id << " submitted to the environment attached to sm "
           << sm_id_;
    return support::Status::error(support::diagnostic_id::kAccessMalformed, detail.str());
  }
  if (access.lane_count > kMaxLanesPerAccess) {
    std::ostringstream detail;
    detail << "access carries " << access.lane_count << " lane addresses and a warp has "
           << kMaxLanesPerAccess;
    return support::Status::error(support::diagnostic_id::kAccessMalformed, detail.str());
  }
  if (access.lane_count > 0 && access.lanes == nullptr) {
    return support::Status::error(support::diagnostic_id::kAccessMalformed,
                                  "access carries a lane count and no lane addresses");
  }

  // The row is read before anything is committed, so an access whose space or
  // kind the section 4 table does not measure is refused naming the row it
  // wanted rather than served from a neighbouring one.
  //
  // The address-register kind is the access's own. It is the fourth index of
  // the lookup and it is decided above the seam, because static_id is
  // attribution only and this layer never reads the static row: the SM is the
  // only side that can see which register file the address came from. Charging
  // every access the regular row would be conservative but wrong where it costs
  // most -- the constant rows are 29/29 regular against 10/26 immediate, and an
  // immediate constant offset is how a kernel reads its launch parameters.
  LatencyRow row;
  const support::Status found = table_.lookup(access.space, access.kind, access.width_log2,
                                              access.address_register, &row);
  if (!found.is_ok()) {
    return found;
  }

  if (!prt_.has_free_entry()) {
    // Not a structure refusing a legal submit, which spec-05 section 3 rules
    // out: this is a submit made after would_accept had already returned false.
    // Admitting it would make the table's bound unobservable, and the framework
    // has no retry path for the caller to use instead.
    return support::Status::error(support::diagnostic_id::kAccessMalformed,
                                  "submit while the pending request table is full: exhaustion "
                                  "is reported through would_accept and this access ignored it");
  }

  const engine::Cycle now = engine_.now();

  CoalescedLine lines[kMaxLineRequestsPerAccess];
  const std::size_t line_count =
      coalesce_lines(line_bytes_for(access.space), params_.sector_bytes,
                     1u << access.width_log2, access.lanes, access.lane_count, lines);
  // Shared memory is a banked warp-level request, not a set of cache lines. Its
  // lane offsets determine the number of serial bank phases below; an older
  // trace without those offsets still occupies the shared port once.
  const bool active_shared =
      access.space == trace::MemorySpace::Shared && access.executing_mask != 0;
  const std::uint32_t request_count =
      active_shared ? 1u : static_cast<std::uint32_t>(line_count);

  // A shared access is serialised by its bank conflict degree rather than by
  // its line count. The section 4 shared rows are a conflict-free access, so
  // the extra cost is the bank cycles beyond the first, computed exactly from
  // the offsets that are in the trace.
  engine::Cycle extra = 0;
  std::uint32_t shared_phases = 0;
  if (access.space == trace::MemorySpace::Shared) {
    const std::uint32_t degree = shared_conflict_degree(
        params_.shared_bank_count, params_.shared_bank_bytes, access.lanes, access.lane_count);
    if (degree > 0) {
      stats_.conflict_degree.observe(degree);
      shared_phases = degree;
    } else if (active_shared) {
      // Old containers have no shared offsets. They still occupy one phase, but
      // their conflict degree is unknown and remains visible in the report.
      shared_phases = 1;
      stats_.shared_conflict_unknown.add(1);
    }
    if (shared_phases > 0) {
      const engine::Cycle phase_cycles =
          (line_bytes_for(access.space) + params_.l1_port_bytes_per_cycle - 1u) /
          params_.l1_port_bytes_per_cycle;
      extra = phase_cycles * (shared_phases - 1u);
      stats_.shared_bank_phases.add(shared_phases);
    }
  } else if (line_count > 0) {
    stats_.coalescing_degree.observe(line_count);
  }

  // Translation is an owner between coalescing and the selected data-memory
  // fidelity. Validate every line before changing the uTLB or opening a PRT
  // entry, then reference them as one committed access.
  if (translation_ != nullptr && access.space != trace::MemorySpace::Shared &&
      access.space != trace::MemorySpace::Constant) {
    for (std::size_t index = 0; index < line_count; ++index) {
      const support::Status valid = translation_->validate(
          access.sm_id, lines[index].allocation_id, lines[index].offset);
      if (!valid.is_ok()) {
        return valid;
      }
    }
    for (std::size_t index = 0; index < line_count; ++index) {
      TranslationLookup lookup = TranslationLookup::IdealBypass;
      const support::Status translated = translation_->reference(
          access.sm_id, lines[index].allocation_id, lines[index].offset,
          &lookup);
      if (!translated.is_ok()) return translated;
    }
  }

  stats_.prt_occupancy.observe(prt_.in_use());

  // An access with no active lanes still owes exactly one completion. It holds
  // an entry and it produces no line request, so the completion's line count is
  // zero rather than one, which is what it cost the hierarchy.
  const std::uint32_t outstanding = request_count > 0 ? request_count : 1u;
  std::uint32_t slot = 0;
  prt_.open(access.token, access.static_id, outstanding, now, &slot);
  lines_of_slot_[slot] = request_count;

  stats_.accesses.add(1);
  stats_.line_requests.add(request_count);

  if (active_shared) {
    MemoryRequest request;
    request.token = access.token;
    request.sm_id = access.sm_id;
    request.sub_core = access.sub_core;
    request.static_id = access.static_id;
    request.space = access.space;
    request.kind = access.kind;
    request.allocation_id = 0;
    request.offset = access.lane_count == 0 ? 0 : access.lanes[0].offset;
    request.bytes = line_bytes_for(access.space) * shared_phases;
    request.sector_mask = 1;
    const MemoryIssue issued = model_->issue(now, request, row, extra, this, slot);
    if (!issued.asynchronous) {
      engine_.schedule(issued.arrival, this,
                       engine::EventTag{kLineArrivalEvent, slot});
    }
    return support::Status::ok();
  }

  if (line_count == 0) {
    const engine::Cycle latency = row.has_raw ? row.raw : row.war;
    engine_.schedule(now + latency + extra, this,
                     engine::EventTag{kLineArrivalEvent, slot});
    return support::Status::ok();
  }

  for (std::size_t index = 0; index < line_count; ++index) {
    MemoryRequest request;
    request.token = access.token;
    request.sm_id = access.sm_id;
    request.sub_core = access.sub_core;
    request.static_id = access.static_id;
    request.space = access.space;
    request.kind = access.kind;
    request.allocation_id = lines[index].allocation_id;
    request.offset = lines[index].offset;
    // The private L1 request port is charged once for the whole 128-byte line.
    // The sector mask still controls tag residency and lower-level traffic, so
    // an L1 miss can send only its absent 32-byte sectors through the L2 fabric.
    request.bytes = line_bytes_for(access.space);
    request.sector_mask = lines[index].sector_mask;

    // A constant line is looked up in this sub-core's L0 VL cache, and what a
    // miss costs is added to the section 4 row rather than replacing it: that
    // row measures a reference that hits. The allocation identifier is the
    // constant bank, which is how a constant address reaches this seam --
    // MemoryAccess carries an allocation and an offset, and spec-01's ConstBank
    // operand is a bank and a byte offset.
    engine::Cycle constant_penalty = 0;
    if (access.space == trace::MemorySpace::Constant) {
      constant_penalty = constants_.reference_variable_latency(
          access.sub_core, lines[index].allocation_id, lines[index].offset);
    }

    const MemoryIssue issued = model_->issue(
        now, request, row, extra + constant_penalty, this, slot);
    if (!issued.asynchronous) {
      engine_.schedule(issued.arrival, this,
                       engine::EventTag{kLineArrivalEvent, slot});
    }
  }

  return support::Status::ok();
}

void SingleClientEnvironment::invalidate_l1(engine::Cycle now,
                                            std::uint32_t sm_id) {
  static_cast<void>(sm_id);
  model_->invalidate_l1(now);
}

const char* SingleClientEnvironment::name() const { return "memory"; }

void SingleClientEnvironment::on_event(engine::Engine& engine, engine::Cycle now,
                                       const engine::EventTag& tag) {
  static_cast<void>(engine);
  if (tag.kind != kLineArrivalEvent) {
    std::ostringstream detail;
    detail << "memory environment received unknown event kind " << tag.kind;
    record_fault(support::Status::error(support::diagnostic_id::kIntegrity,
                                        detail.str()));
    return;
  }

  arrive_line(now, static_cast<std::uint32_t>(tag.payload));
}

void SingleClientEnvironment::on_memory_line_complete(engine::Cycle now,
                                                       std::uint32_t cookie) {
  arrive_line(now, cookie);
}

void SingleClientEnvironment::arrive_line(engine::Cycle now,
                                          std::uint32_t slot) {
  if (slot >= prt_.capacity() || !prt_.is_open(slot)) {
    std::ostringstream detail;
    detail << "memory line arrival names closed or invalid PRT slot " << slot;
    record_fault(support::Status::error(support::diagnostic_id::kIntegrity,
                                        detail.str()));
    return;
  }
  if (prt_.entry(slot).outstanding == 0) {
    std::ostringstream detail;
    detail << "memory line arrival over-completes PRT slot " << slot;
    record_fault(support::Status::error(support::diagnostic_id::kIntegrity,
                                        detail.str()));
    return;
  }
  if (!prt_.arrive(slot)) {
    return;
  }

  const PendingRequestEntry& entry = prt_.entry(slot);
  MemoryCompletion completion;
  completion.token = entry.token;
  completion.lines = lines_of_slot_[slot];
  completion.issued = entry.issued;

  // Freed before the completion is delivered, so an SM that submits from its
  // completion handler finds the entry this access was holding.
  prt_.close(slot);

  if (sink_ != nullptr) {
    sink_->on_memory_complete(now, completion);
  }
}

bool SingleClientEnvironment::acquire_cta_slot(const CtaDescriptor& request, CtaSlot* out) {
  if (out == nullptr) {
    record_fault(support::Status::error(
        support::diagnostic_id::kIntegrity,
        "CTA slot acquisition was given a null destination"));
    return false;
  }
  if (request.shared_bytes > params_.shared_block_optin_max_bytes) {
    // Refused and not clamped. spec-05 section 8: the device admits at most
    // memory.shared.block_optin_max_bytes per block, and a clamped launch would
    // run a kernel the hardware would not have started.
    //
    // Recorded as well as counted, and only in this branch: no later cycle
    // makes this request smaller, so the run is over and the caller needs the
    // reason. The refusal below is the opposite -- a slot another CTA holds is
    // back pressure that the other CTA's drain resolves -- and recording it
    // would end runs that were about to proceed.
    stats_.cta_carveout_refusals.add(1);
    if (last_error_.is_ok()) {
      std::ostringstream detail;
      detail << "a CTA of launch " << request.launch_seq << " asks for " << request.shared_bytes
             << " bytes of shared memory and memory.shared.block_optin_max_bytes is "
             << params_.shared_block_optin_max_bytes;
      record_fault(support::Status::error(support::diagnostic_id::kCtaNotAdmitted,
                                          detail.str()));
    }
    return false;
  }
  if (cta_resident_) {
    // One resident CTA at this stage, per DR-0006. The clock64 ground truth
    // rests on it, so a second concurrent CTA is refused rather than admitted
    // with a slot no timing accounts for.
    stats_.cta_slot_refusals.add(1);
    return false;
  }

  cta_resident_ = true;
  out->sm_id = sm_id_;
  out->slot_index = 0;
  return true;
}

void SingleClientEnvironment::release_cta_slot(const CtaSlot& slot) {
  if (slot.sm_id != sm_id_ || slot.slot_index != 0) {
    std::ostringstream detail;
    detail << "CTA slot release names SM " << slot.sm_id << " slot "
           << slot.slot_index << ", attached slot is SM " << sm_id_ << " slot 0";
    record_fault(support::Status::error(support::diagnostic_id::kIntegrity,
                                        detail.str()));
    return;
  }
  if (!cta_resident_) {
    record_fault(support::Status::error(
        support::diagnostic_id::kIntegrity,
        "CTA slot release occurred when the single-client slot was not resident"));
    return;
  }
  cta_resident_ = false;
}

void SingleClientEnvironment::publish_release(engine::Cycle now, std::uint32_t allocation_id,
                                              std::uint64_t offset, std::uint64_t value) {
  if (release_map_->publish(now, allocation_id, offset, value)) {
    return;
  }

  // publish_release returns void at the seam, so the bound being reached is
  // counted and held in the environment's first-fault status.
  stats_.release_map_full.add(1);
  if (last_error_.is_ok()) {
    std::ostringstream detail;
    detail << "the spinloop release map is at its bound of " << params_.release_map_max_entries
           << " entries and the release of allocation " << allocation_id << " offset " << offset
           << " was not recorded";
    record_fault(support::Status::error(support::diagnostic_id::kReleaseMapFull,
                                        detail.str()));
  }
}

bool SingleClientEnvironment::observe_release(engine::Cycle now, std::uint32_t allocation_id,
                                              std::uint64_t offset, std::uint64_t* out) const {
  return release_map_->observe(now, allocation_id, offset, out);
}

void SingleClientEnvironment::bind_release_map(SpinloopReleaseMap* releases) {
  release_map_ = releases == nullptr ? &releases_ : releases;
}

void SingleClientEnvironment::bind_translation_state(
    TranslationState* translation) {
  translation_ = translation;
}

void SingleClientEnvironment::emit_statistics(engine::StatisticsSink& sink) const {
  stats_.emit(name(), sink);
  model_->emit(sink);
  constants_.emit(sink);
}

const MemoryStats& SingleClientEnvironment::stats() const { return stats_; }

ConstantCacheGroup& SingleClientEnvironment::constant_caches() { return constants_; }

const support::Status& SingleClientEnvironment::last_error() const { return last_error_; }

const support::Status& SingleClientEnvironment::fault() const { return last_error_; }

MemoryFidelityRegistry::MemoryFidelityRegistry()
    : fixed_latency_(),
      null_(),
      registry_(),
      registration_() {
  registration_ = registry_.register_factory("fixed_latency", &fixed_latency_);
  if (registration_.is_ok()) {
    registration_ = registry_.register_factory("null", &null_);
  }
}

support::Status MemoryFidelityRegistry::create(const support::ConfigTree& config,
                                               std::unique_ptr<MemoryModel>* out) const {
  if (!registration_.is_ok()) {
    return registration_;
  }

  std::string kind;
  const support::Status selected = read_selection(config, "memory.kind", &kind);
  if (!selected.is_ok()) {
    return selected;
  }

  MemoryModelHandle handle;
  const support::Status created = registry_.create(kind, config, &handle);
  if (!created.is_ok()) {
    return created;
  }
  if (!handle.status.is_ok()) {
    return handle.status;
  }

  *out = std::move(handle.model);
  return support::Status::ok();
}

std::vector<std::string> MemoryFidelityRegistry::names() const {
  return registry_.registered_names();
}

SingleClientEnvironmentFactory::SingleClientEnvironmentFactory(
    engine::Engine* engine, const MemoryFidelityRegistry* fidelities)
    : engine_(engine), fidelities_(fidelities) {}

SmEnvironmentHandle SingleClientEnvironmentFactory::create(const support::ConfigTree& config) {
  SmEnvironmentHandle handle;

  std::unique_ptr<MemoryModel> model;
  handle.status = fidelities_->create(config, &model);
  if (!handle.status.is_ok()) {
    return handle;
  }

  MemoryParams params;
  handle.status = load_memory_params(config, &params);
  if (!handle.status.is_ok()) {
    return handle;
  }

  // The environment holds its own copy of the table. Both layers read the same
  // rows from the same configuration, and the SM applies the WAR column at
  // issue while this layer applies the RAW column to the completion.
  LatencyTable table;
  handle.status = table.load(config);
  if (!handle.status.is_ok()) {
    return handle;
  }

  handle.environment.reset(
      new SingleClientEnvironment(*engine_, params, table, std::move(model)));
  return handle;
}

SmEnvironmentRegistry::SmEnvironmentRegistry(engine::Engine& engine)
    : fidelities_(),
      single_client_(&engine, &fidelities_),
      registry_(),
      registration_() {
  registration_ = registry_.register_factory("single_client", &single_client_);
}

support::Status SmEnvironmentRegistry::create(const support::ConfigTree& config,
                                              std::unique_ptr<SmEnvironment>* out) const {
  if (!registration_.is_ok()) {
    return registration_;
  }

  std::string kind;
  const support::Status selected = read_selection(config, "sm_environment.kind", &kind);
  if (!selected.is_ok()) {
    return selected;
  }

  SmEnvironmentHandle handle;
  const support::Status created = registry_.create(kind, config, &handle);
  if (!created.is_ok()) {
    return created;
  }
  if (!handle.status.is_ok()) {
    return handle.status;
  }

  *out = std::move(handle.environment);
  return support::Status::ok();
}

std::vector<std::string> SmEnvironmentRegistry::names() const {
  return registry_.registered_names();
}

std::vector<std::string> SmEnvironmentRegistry::memory_names() const {
  return fidelities_.names();
}

SingleClientSmEnvironmentFactory::SingleClientSmEnvironmentFactory() : last_status_() {}

std::unique_ptr<SmEnvironment> SingleClientSmEnvironmentFactory::create(
    engine::Engine& engine, const support::ConfigTree& config) {
  SmEnvironmentRegistry registry(engine);
  std::unique_ptr<SmEnvironment> environment;
  last_status_ = registry.create(config, &environment);
  return environment;
}

const support::Status& SingleClientSmEnvironmentFactory::last_status() const {
  return last_status_;
}

}  // namespace model
}  // namespace nvarchsim
