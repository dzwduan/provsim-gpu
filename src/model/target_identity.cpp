#include "model/target_identity.h"

#include <limits>
#include <string>
#include <vector>

#include "support/diagnostic.h"
#include "support/parameter_provenance.h"

namespace nvarchsim {
namespace model {

namespace {

support::Status optional_string(const support::ConfigTree& config,
                                const char* key, const std::string& fallback,
                                std::string* out) {
  std::string value;
  const support::Status status = config.get_str(key, &value);
  if (status.is_ok()) {
    *out = value;
    return support::Status::ok();
  }
  if (std::string(status.identifier()) != support::diagnostic_id::kConfigKeyMissing) {
    return status;
  }
  *out = fallback;
  return support::Status::ok();
}

bool valid_tier(const std::string& tier) {
  return tier == "functional" || tier == "bringup" || tier == "assumed" ||
         tier == "measured" || tier == "correlated";
}

bool function_target_compatible(std::uint32_t modeled,
                                std::uint32_t function_target) {
  if (modeled == trace::kTargetSm89) {
    return function_target == trace::kTargetSm80 ||
           function_target == trace::kTargetSm86 ||
           function_target == trace::kTargetSm89;
  }
  return function_target == modeled;
}

}  // namespace

support::Status load_target_fidelity(
    const support::ConfigTree& config,
    const trace::TraceTargetDescriptor& traced,
    TargetFidelity* out) {
  if (out == nullptr) {
    return support::Status::error(support::diagnostic_id::kIntegrity,
                                  "target fidelity has no destination");
  }
  TargetFidelity fidelity;
  fidelity.trace_arch = traced.name;
  fidelity.device_sku = traced.name;
  fidelity.timing_model = "unclassified";
  fidelity.fidelity_tier = "functional";
  if (!config.keys_under("target").empty()) {
    support::Status status = optional_string(config, "target.trace_arch",
                                             traced.name, &fidelity.trace_arch);
    if (!status.is_ok()) return status;
    status = optional_string(config, "target.sku", traced.name,
                             &fidelity.device_sku);
    if (!status.is_ok()) return status;
    // device_sku is an explicit alias when supplied; it cannot disagree with
    // target.sku because two names for one device would make reports ambiguous.
    std::string explicit_device_sku;
    status = optional_string(config, "target.device_sku", fidelity.device_sku,
                             &explicit_device_sku);
    if (!status.is_ok()) return status;
    if (explicit_device_sku != fidelity.device_sku) {
      return support::Status::error(
          support::diagnostic_id::kTargetMismatch,
          "target.device_sku disagrees with target.sku");
    }
    fidelity.device_sku = explicit_device_sku;
    status = optional_string(config, "target.timing_model", "unclassified",
                             &fidelity.timing_model);
    if (!status.is_ok()) return status;
    status = optional_string(config, "target.fidelity_tier", "functional",
                             &fidelity.fidelity_tier);
    if (!status.is_ok()) return status;
    const char* provenance_keys[] = {
        "target.sku", "target.device_sku", "target.trace_arch", "target.timing_model",
        "target.fidelity_tier"};
    std::vector<std::string> present;
    for (const char* key : provenance_keys) {
      if (!config.keys_under(key).empty()) present.push_back(key);
    }
    status = support::check_parameter_provenance(config, present);
    if (!status.is_ok()) return status;
  }
  if (fidelity.trace_arch != traced.name) {
    return support::Status::error(
        support::diagnostic_id::kTargetMismatch,
        "target.trace_arch " + fidelity.trace_arch +
            " disagrees with trace architecture " + traced.name);
  }
  if (!valid_tier(fidelity.fidelity_tier)) {
    return support::Status::error(
        support::diagnostic_id::kParameterDomain,
        "target.fidelity_tier is not functional, bringup, assumed, measured or correlated");
  }
  if (fidelity.fidelity_tier == "correlated") {
    if (fidelity.timing_model == "unclassified" ||
        fidelity.timing_model == "assumed" ||
        fidelity.timing_model == "bringup" ||
        fidelity.timing_model.find(fidelity.device_sku) == std::string::npos) {
      return support::Status::error(
          support::diagnostic_id::kFidelityUnavailable,
          "correlated fidelity requires an explicit timing_model for the same device SKU");
    }
  }
  *out = fidelity;
  return support::Status::ok();
}

support::Status resolve_replay_target(const support::ConfigTree& config,
                                      const trace::StaticTables& statics,
                                      bool allow_legacy_sm89,
                                      ReplayTargetIdentity* out) {
  const trace::TraceTargetDescriptor* traced =
      trace::trace_target_by_id(statics.target_id);
  if (traced == nullptr) {
    return support::Status::error(
        support::diagnostic_id::kDecoderUnavailable,
        "trace target " + std::to_string(statics.target_id) +
            " has no registered descriptor");
  }

  ReplayTargetIdentity identity = {};
  identity.trace_target = traced;
  identity.sm_version = traced->sm_version;
  if (config.keys_under("target").empty()) {
    support::Status fidelity = load_target_fidelity(config, *traced,
                                                    &identity.fidelity);
    if (!fidelity.is_ok()) return fidelity;
    if (!allow_legacy_sm89 || traced->target_id != trace::kTargetSm89) {
      return support::Status::error(
          support::diagnostic_id::kTargetMismatch,
          "trace target " + std::string(traced->name) +
              " requires target.compute_capability; only legacy sm_89 replay may omit the "
              "target configuration");
    }
    identity.configured = false;
    *out = identity;
    return support::Status::ok();
  }

  std::uint64_t configured_sm = 0;
  support::Status status =
      config.get_u64("target.compute_capability", &configured_sm);
  if (!status.is_ok()) return status;
  if (configured_sm > std::numeric_limits<std::uint32_t>::max()) {
    return support::Status::error(
        support::diagnostic_id::kParameterDomain,
        "modeled compute capability does not fit the trace target registry key");
  }
  const trace::TraceTargetDescriptor* modeled =
      trace::trace_target_by_sm_version(static_cast<std::uint32_t>(configured_sm));
  if (modeled == nullptr) {
    return support::Status::error(
        support::diagnostic_id::kFidelityUnavailable,
        "modeled target sm_" + std::to_string(configured_sm) +
            " has no registered trace/model boundary");
  }
  if (modeled->target_id != traced->target_id) {
    return support::Status::error(
        support::diagnostic_id::kTargetMismatch,
        "trace target " + std::string(traced->name) +
            " cannot be replayed by modeled target " + modeled->name);
  }

  for (std::size_t i = 0; i < statics.function_count; ++i) {
    if (!function_target_compatible(modeled->target_id,
                                    statics.functions[i].target_id)) {
      const trace::TraceTargetDescriptor* function_target =
          trace::trace_target_by_id(statics.functions[i].target_id);
      return support::Status::error(
          support::diagnostic_id::kTargetMismatch,
          "function " + std::string(statics.functions[i].name) + " targets " +
              (function_target == nullptr ?
                   std::to_string(statics.functions[i].target_id) :
                   std::string(function_target->name)) +
              ", which is incompatible with modeled target " + modeled->name);
    }
  }

  support::Status fidelity = load_target_fidelity(config, *traced,
                                                  &identity.fidelity);
  if (!fidelity.is_ok()) return fidelity;

  identity.configured = true;
  identity.sm_version = modeled->sm_version;
  *out = identity;
  return support::Status::ok();
}

}  // namespace model
}  // namespace nvarchsim
