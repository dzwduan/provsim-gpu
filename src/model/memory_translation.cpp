#include "model/memory_translation.h"

#include <algorithm>
#include <sstream>
#include <string>
#include <vector>

#include "support/diagnostic.h"
#include "support/parameter_provenance.h"

namespace nvarchsim {
namespace model {

namespace {

support::Status read_u32(const support::ConfigTree& config,
                         const char* key, std::uint32_t* out) {
  std::uint64_t value = 0;
  const support::Status status = config.get_u64(key, &value);
  if (!status.is_ok()) return status;
  if (value > 0xFFFFFFFFull) {
    return support::Status::error(
        support::diagnostic_id::kConfigTypeMismatch,
        std::string(key) + " does not fit its 32-bit field");
  }
  *out = static_cast<std::uint32_t>(value);
  return support::Status::ok();
}

const char* page_class_name(trace::AllocationPageClass page_class) {
  switch (page_class) {
    case trace::AllocationPageClass::Unknown: return "unknown";
    case trace::AllocationPageClass::Page4KiB: return "4kib";
    case trace::AllocationPageClass::Page64KiB: return "64kib";
    case trace::AllocationPageClass::Page2MiB: return "2mib";
    case trace::AllocationPageClass::Page512MiB: return "512mib";
  }
  return "invalid";
}

}  // namespace

support::Status load_translation_params(const support::ConfigTree& config,
                                        TranslationParams* out) {
  TranslationParams params = {};
  std::string kind;
  support::Status status = config.get_str("target.translation.kind", &kind);
  if (!status.is_ok()) return status;
  if (kind == "ideal") {
    params.kind = TranslationKind::Ideal;
    *out = params;
    return support::Status::ok();
  }
  if (kind != "utlb_2mib") {
    return support::Status::error(
        support::diagnostic_id::kParameterDomain,
        "target.translation.kind is \"" + kind +
            "\", expected ideal or utlb_2mib");
  }

  params.kind = TranslationKind::UtLb2MiB;
  params.page_bytes = 2u * 1024u * 1024u;
  status = read_u32(config, "target.translation.utlb.entries_2mib",
                    &params.entries);
  if (!status.is_ok()) return status;
  if (params.entries == 0) {
    return support::Status::error(
        support::diagnostic_id::kParameterDomain,
        "target.translation.utlb.entries_2mib is zero");
  }
  std::string scope;
  status = config.get_str("target.translation.utlb.scope", &scope);
  if (!status.is_ok()) return status;
  if (scope != "per_sm") {
    return support::Status::error(
        support::diagnostic_id::kParameterDomain,
        "target.translation.utlb.scope is \"" + scope +
            "\", expected per_sm");
  }
  std::string replacement;
  status = config.get_str("target.translation.utlb.replacement", &replacement);
  if (!status.is_ok()) return status;
  if (replacement != "recency_stack_assumption") {
    return support::Status::error(
        support::diagnostic_id::kParameterDomain,
        "target.translation.utlb.replacement is \"" + replacement +
            "\", expected recency_stack_assumption");
  }
  std::string downstream;
  status = config.get_str("target.translation.downstream", &downstream);
  if (!status.is_ok()) return status;
  if (downstream != "ideal") {
    return support::Status::error(
        support::diagnostic_id::kFidelityUnavailable,
        "only ideal downstream translation is supported");
  }
  const std::vector<std::string> measured = {
      "target.translation.utlb.entries_2mib",
      "target.translation.utlb.scope",
      "target.translation.utlb.replacement",
  };
  status = support::check_parameter_provenance(config, measured);
  if (!status.is_ok()) return status;
  *out = params;
  return support::Status::ok();
}

TranslationState::TranslationState(const TranslationParams& params,
                                   std::uint32_t sm_count)
    : params_(params),
      allocations_(),
      per_sm_(sm_count),
      use_sequence_(0),
      ideal_bypasses_("translation-ideal-bypasses"),
      unknown_page_bypasses_("translation-unknown-page-bypasses"),
      lookups_("translation-utlb-lookups"),
      hits_("translation-utlb-hits"),
      misses_("translation-utlb-misses"),
      fills_("translation-utlb-fills"),
      evictions_("translation-utlb-evictions"),
      configured_(false) {}

support::Status TranslationState::configure_allocations(
    const trace::StaticTables& tables) {
  configured_ = false;
  if (tables.allocation_count != 0 && tables.allocations == nullptr) {
    return support::Status::error(
        support::diagnostic_id::kIntegrity,
        "translation allocation table is absent despite a nonzero count");
  }
  allocations_.assign(tables.allocation_count,
                      Allocation{trace::AllocationPageClass::Unknown, 0, 0});
  std::vector<bool> seen(tables.allocation_count, false);
  for (std::size_t index = 0; index < tables.allocation_count; ++index) {
    const trace::AllocationRow& row = tables.allocations[index];
    if (row.allocation_id >= allocations_.size()) {
      return support::Status::error(
          support::diagnostic_id::kIntegrity,
          "translation allocation identifiers are not dense");
    }
    if (seen[row.allocation_id]) {
      return support::Status::error(
          support::diagnostic_id::kIntegrity,
          "translation allocation identifiers contain a duplicate");
    }
    seen[row.allocation_id] = true;
    if (params_.kind == TranslationKind::UtLb2MiB &&
        row.page_class != trace::AllocationPageClass::Unknown &&
        row.page_class != trace::AllocationPageClass::Page2MiB) {
      std::ostringstream detail;
      detail << "A800 uTLB evidence covers 2mib pages, but allocation "
             << row.allocation_id << " declares " << page_class_name(row.page_class);
      return support::Status::error(
          support::diagnostic_id::kFidelityUnavailable, detail.str());
    }
    if (params_.kind == TranslationKind::UtLb2MiB &&
        row.page_class == trace::AllocationPageClass::Page2MiB &&
        (row.logical_base % params_.page_bytes != 0 ||
         row.length == 0 || row.length % params_.page_bytes != 0)) {
      return support::Status::error(
          support::diagnostic_id::kAccessMalformed,
          "Page2MiB allocation is not aligned to its declared page size");
    }
    allocations_[row.allocation_id].page_class = row.page_class;
    allocations_[row.allocation_id].logical_base = row.logical_base;
    allocations_[row.allocation_id].length = row.length;
  }
  for (std::vector<Entry>& entries : per_sm_) entries.clear();
  use_sequence_ = 0;
  configured_ = true;
  return support::Status::ok();
}

support::Status TranslationState::validate(std::uint32_t sm_id,
                                           std::uint32_t allocation_id,
                                           std::uint64_t offset) const {
  static_cast<void>(offset);
  if (!configured_) {
    return support::Status::error(
        support::diagnostic_id::kIntegrity,
        "translation reference occurred before allocation binding");
  }
  if (sm_id >= per_sm_.size() || allocation_id >= allocations_.size()) {
    return support::Status::error(
        support::diagnostic_id::kIntegrity,
        "translation reference names an unknown SM or allocation");
  }
  if (offset >= allocations_[allocation_id].length) {
    return support::Status::error(
        support::diagnostic_id::kAccessMalformed,
        "translation reference offset is outside its allocation");
  }
  if (params_.kind == TranslationKind::UtLb2MiB &&
      allocations_[allocation_id].page_class != trace::AllocationPageClass::Unknown &&
      allocations_[allocation_id].page_class != trace::AllocationPageClass::Page2MiB) {
    return support::Status::error(
        support::diagnostic_id::kFidelityUnavailable,
        std::string("translation reference reached unsupported page class ") +
            page_class_name(allocations_[allocation_id].page_class));
  }
  return support::Status::ok();
}

support::Status TranslationState::reference(std::uint32_t sm_id,
                                            std::uint32_t allocation_id,
                                            std::uint64_t offset,
                                            TranslationLookup* out) {
  if (out == nullptr) {
    return support::Status::error(support::diagnostic_id::kIntegrity,
                                  "translation reference has no result slot");
  }
  const support::Status valid = validate(sm_id, allocation_id, offset);
  if (!valid.is_ok()) return valid;
  if (params_.kind == TranslationKind::Ideal) {
    ideal_bypasses_.add(1);
    *out = TranslationLookup::IdealBypass;
    return support::Status::ok();
  }
  const trace::AllocationPageClass page_class =
      allocations_[allocation_id].page_class;
  if (page_class == trace::AllocationPageClass::Unknown) {
    unknown_page_bypasses_.add(1);
    *out = TranslationLookup::UnknownPageBypass;
    return support::Status::ok();
  }
  if (page_class != trace::AllocationPageClass::Page2MiB) {
    return support::Status::error(
        support::diagnostic_id::kFidelityUnavailable,
        std::string("translation reference reached unsupported page class ") +
            page_class_name(page_class));
  }

  lookups_.add(1);
  ++use_sequence_;
  const std::uint64_t page =
      (allocations_[allocation_id].logical_base + offset) / params_.page_bytes;
  std::vector<Entry>& entries = per_sm_[sm_id];
  for (Entry& entry : entries) {
    if (entry.page == page) {
      entry.last_use = use_sequence_;
      hits_.add(1);
      *out = TranslationLookup::Hit;
      return support::Status::ok();
    }
  }

  misses_.add(1);
  fills_.add(1);
  Entry incoming{page, use_sequence_};
  if (entries.size() < params_.entries) {
    entries.push_back(incoming);
  } else {
    const std::vector<Entry>::iterator victim = std::min_element(
        entries.begin(), entries.end(),
        [](const Entry& left, const Entry& right) {
          return left.last_use < right.last_use;
        });
    *victim = incoming;
    evictions_.add(1);
  }
  *out = TranslationLookup::Miss;
  return support::Status::ok();
}

void TranslationState::emit(engine::StatisticsSink& sink) const {
  const char* component = "memory.translation";
  sink.emit_counter(component, ideal_bypasses_);
  sink.emit_counter(component, unknown_page_bypasses_);
  sink.emit_counter(component, lookups_);
  sink.emit_counter(component, hits_);
  sink.emit_counter(component, misses_);
  sink.emit_counter(component, fills_);
  sink.emit_counter(component, evictions_);
}

const char* TranslationState::kind_name() const {
  return params_.kind == TranslationKind::UtLb2MiB ? "utlb_2mib" : "ideal";
}

}  // namespace model
}  // namespace nvarchsim
