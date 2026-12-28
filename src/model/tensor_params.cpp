#include "model/tensor_params.h"

#include <cstddef>
#include <sstream>
#include <vector>

#include "support/diagnostic.h"
#include "support/parameter_provenance.h"

namespace nvarchsim {
namespace model {
namespace {

constexpr const char* kFloorKey = "tensor.interval_floor";
constexpr const char* kLatencyPrefix = "tensor.latency.by_source_regs";

bool is_provenance_key(const std::string& key) {
  const std::string tail = std::string(".") + support::provenance_key_suffix();
  return key.size() > tail.size() &&
         key.compare(key.size() - tail.size(), tail.size(), tail) == 0;
}

support::Status get_u32(const support::ConfigTree& config, const std::string& key,
                        std::uint32_t* out) {
  std::uint64_t value = 0;
  const support::Status status = config.get_u64(key, &value);
  if (!status.is_ok()) {
    return status;
  }
  if (value > 0xFFFFFFFFull) {
    return support::Status::error(support::diagnostic_id::kConfigTypeMismatch,
                                  key + " does not fit a 32-bit parameter");
  }
  *out = static_cast<std::uint32_t>(value);
  return support::Status::ok();
}

std::string rate_key(TensorTarget target, TensorDatatype datatype, TensorAccumulate accumulate) {
  std::string key = "tensor.rate.";
  key += tensor_target_name(target);
  key += ".";
  key += tensor_datatype_name(datatype);
  key += ".";
  key += tensor_accumulate_name(accumulate);
  return key;
}

// The base latency table, read as a table rather than as three named keys: the
// axis is the source register count and the measured set has three values on
// the two parts. A shape with a count the file has no row for is a named
// failure at build, which is what keeps a new shape from silently taking the
// nearest number.
support::Status load_base_latencies(const support::ConfigTree& config,
                                    std::vector<std::uint32_t>* counts,
                                    std::vector<std::uint32_t>* cycles) {
  const std::string prefix(kLatencyPrefix);
  const std::vector<std::string> keys = config.keys_under(prefix);
  for (std::size_t i = 0; i < keys.size(); ++i) {
    const std::string& key = keys[i];
    const std::string suffix = key.substr(prefix.size() + 1);
    // A row's tag sits beside the row under the same prefix, so a table read by
    // prefix meets both. The tag is not a row of the table: it is checked as a
    // tag by the completeness pass in build(), and reading it here as a source
    // register count would refuse the file for the provenance it was asked to
    // carry.
    if (is_provenance_key(key)) {
      continue;
    }
    std::uint32_t regs = 0;
    if (suffix.empty()) {
      return support::Status::error(support::diagnostic_id::kConfigTypeMismatch,
                                    key + " has no source register count after " + prefix);
    }
    for (std::size_t at = 0; at < suffix.size(); ++at) {
      if (suffix[at] < '0' || suffix[at] > '9') {
        return support::Status::error(
            support::diagnostic_id::kConfigTypeMismatch,
            key + " does not end in a source register count; the table is keyed by the number of "
                  "A and B registers an instruction reads");
      }
      regs = regs * 10 + static_cast<std::uint32_t>(suffix[at] - '0');
    }
    std::uint32_t value = 0;
    const support::Status status = get_u32(config, key, &value);
    if (!status.is_ok()) {
      return status;
    }
    if (value == 0) {
      return support::Status::error(support::diagnostic_id::kParameterDomain,
                                    key + " is zero; an instruction cannot produce its result in "
                                          "the cycle it issues");
    }
    counts->push_back(regs);
    cycles->push_back(value);
  }
  return support::Status::ok();
}

}  // namespace

support::Status parse_tensor_target(const std::string& text, TensorTarget* out) {
  for (std::uint8_t i = 0; i < kTensorTargetCount; ++i) {
    const TensorTarget target = static_cast<TensorTarget>(i);
    if (text == tensor_target_name(target)) {
      *out = target;
      return support::Status::ok();
    }
  }
  return support::Status::error(
      support::diagnostic_id::kConfigTypeMismatch,
      "\"" + text +
          "\" is not a registered tensor target; sm120 is registered with no implemented "
          "tensor forms until a Blackwell taxonomy and rate table are measured");
}

TensorPipeParams::TensorPipeParams()
    : target_(TensorTarget::Sm89),
      interval_floor_(0) {
  for (std::uint8_t d = 0; d < kTensorDatatypeCount; ++d) {
    for (std::uint8_t a = 0; a < kTensorAccumulateCount; ++a) {
      rates_[d][a] = 0;
    }
  }
  for (std::uint8_t i = 0; i < kTensorOpcodeCount; ++i) {
    implements_[i] = false;
    interval_[i] = 0;
    base_latency_[i] = 0;
  }
}

support::Status TensorPipeParams::build(const support::ConfigTree& config, TensorTarget target,
                                        std::unique_ptr<TensorPipeParams>* out) {
  std::unique_ptr<TensorPipeParams> params(new TensorPipeParams());
  params->target_ = target;

  support::Status status = get_u32(config, kFloorKey, &params->interval_floor_);
  if (!status.is_ok()) {
    return status;
  }
  if (params->interval_floor_ == 0) {
    return support::Status::error(support::diagnostic_id::kParameterDomain,
                                  std::string(kFloorKey) +
                                      " is zero; a pipe that accepts an instruction every zero "
                                      "cycles has infinite throughput");
  }

  std::vector<std::uint32_t> latency_counts;
  std::vector<std::uint32_t> latency_cycles;
  status = load_base_latencies(config, &latency_counts, &latency_cycles);
  if (!status.is_ok()) {
    return status;
  }

  // spec-07 section 3 over exactly the keys this loader reads as figures about
  // the part: the target's rate table, the interval floor and the latency rows.
  std::vector<std::string> hardware_keys;
  hardware_keys.push_back(kFloorKey);
  const std::vector<std::string> rate_keys =
      config.keys_under(std::string("tensor.rate.") + tensor_target_name(target));
  hardware_keys.insert(hardware_keys.end(), rate_keys.begin(), rate_keys.end());
  const std::vector<std::string> latency_keys = config.keys_under(kLatencyPrefix);
  hardware_keys.insert(hardware_keys.end(), latency_keys.begin(), latency_keys.end());
  status = support::check_parameter_provenance(config, hardware_keys);
  if (!status.is_ok()) {
    return status;
  }

  for (std::uint8_t i = 0; i < kTensorOpcodeCount; ++i) {
    const TensorOpcode opcode = static_cast<TensorOpcode>(i);
    if (!tensor_target_implements(target, opcode)) {
      continue;
    }
    const TensorOpInfo& info = tensor_op_info(opcode);

    std::uint32_t rate = params->rates_[static_cast<std::uint8_t>(info.inputs)]
                                       [static_cast<std::uint8_t>(info.accumulate)];
    const std::string key = rate_key(target, info.inputs, info.accumulate);
    if (rate == 0) {
      status = get_u32(config, key, &rate);
      if (!status.is_ok()) {
        return status;
      }
      if (rate == 0) {
        return support::Status::error(support::diagnostic_id::kParameterDomain,
                                      key + " is zero; the part either implements this datatype "
                                            "pair at some rate or does not implement it at all");
      }
      params->rates_[static_cast<std::uint8_t>(info.inputs)]
                    [static_cast<std::uint8_t>(info.accumulate)] = rate;
    }

    // 4 sub-cores * 2MNK operations, divided by the per-SM rate. An inexact
    // division is refused rather than rounded: the quotient is the number of
    // cycles the pipe is occupied and there is no fractional cycle in this
    // model, so a rounded one would be a throughput no measurement produced.
    const std::uint32_t work = kTensorSubCoresPerSm * tensor_operations(opcode);
    if (work % rate != 0) {
      std::ostringstream detail;
      detail << key << " = " << rate << " does not divide " << work << ", which is "
             << kTensorSubCoresPerSm << " sub-cores times the " << tensor_operations(opcode)
             << " operations of " << tensor_opcode_name(opcode)
             << "; the quotient is the pipe's initiation interval in whole cycles and this "
                "project rounds no cycle";
      return support::Status::error(support::diagnostic_id::kParameterDomain, detail.str());
    }
    std::uint32_t interval = work / rate;
    if (interval < params->interval_floor_) {
      interval = params->interval_floor_;
    }

    const std::uint32_t source_regs = tensor_source_regs(opcode);
    bool base_found = false;
    std::uint32_t base = 0;
    for (std::size_t at = 0; at < latency_counts.size(); ++at) {
      if (latency_counts[at] == source_regs) {
        base = latency_cycles[at];
        base_found = true;
        break;
      }
    }
    if (!base_found) {
      std::ostringstream detail;
      detail << kLatencyPrefix << "." << source_regs << " is not defined, and "
             << tensor_opcode_name(opcode) << " reads that many A and B registers";
      return support::Status::error(support::diagnostic_id::kConfigKeyMissing, detail.str());
    }

    params->implements_[i] = true;
    params->interval_[i] = interval;
    params->base_latency_[i] = base;
  }

  *out = std::move(params);
  return support::Status::ok();
}

TensorTarget TensorPipeParams::target() const { return target_; }

bool TensorPipeParams::implements(TensorOpcode opcode) const {
  return implements_[static_cast<std::uint8_t>(opcode)];
}

engine::Cycle TensorPipeParams::interval(TensorOpcode opcode) const {
  return interval_[static_cast<std::uint8_t>(opcode)];
}

engine::Cycle TensorPipeParams::base_latency(TensorOpcode opcode) const {
  return base_latency_[static_cast<std::uint8_t>(opcode)];
}

engine::Cycle TensorPipeParams::chain_latency(TensorOpcode opcode) const {
  const std::uint8_t index = static_cast<std::uint8_t>(opcode);
  return interval_[index] > base_latency_[index] ? interval_[index] : base_latency_[index];
}

std::uint32_t TensorPipeParams::rate_per_clk_per_sm(TensorDatatype datatype,
                                                    TensorAccumulate accumulate) const {
  return rates_[static_cast<std::uint8_t>(datatype)][static_cast<std::uint8_t>(accumulate)];
}

std::uint32_t TensorPipeParams::interval_floor() const { return interval_floor_; }

}  // namespace model
}  // namespace nvarchsim
