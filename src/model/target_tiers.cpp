#include "model/target_tiers.h"

#include <algorithm>
#include <limits>

#include "support/diagnostic.h"
#include "support/parameter_provenance.h"

namespace nvarchsim {
namespace model {
namespace {

struct IndexedValue {
  std::uint32_t index;
  std::uint32_t value;
  std::string key;
};

bool parse_key(const std::string& key, const std::string& prefix,
               std::uint32_t* index) {
  const std::string beginning = prefix + ".";
  const std::string ending = ".bytes";
  if (key.size() <= beginning.size() + ending.size() ||
      key.compare(0, beginning.size(), beginning) != 0 ||
      key.compare(key.size() - ending.size(), ending.size(), ending) != 0) {
    return false;
  }
  const std::string text = key.substr(
      beginning.size(), key.size() - beginning.size() - ending.size());
  std::uint32_t value = 0;
  for (char digit : text) {
    if (digit < '0' || digit > '9') return false;
    value = value * 10u + static_cast<std::uint32_t>(digit - '0');
  }
  *index = value;
  return !text.empty();
}

}  // namespace

support::Status load_indexed_byte_tiers(const support::ConfigTree& config,
                                        const std::string& prefix,
                                        std::vector<std::uint32_t>* values) {
  const std::vector<std::string> keys = config.keys_under(prefix);
  std::vector<IndexedValue> indexed;
  for (const std::string& key : keys) {
    const std::string provenance = ".bytes.provenance";
    if (key.size() > provenance.size() &&
        key.compare(key.size() - provenance.size(), provenance.size(), provenance) == 0) {
      continue;
    }
    std::uint32_t index = 0;
    if (!parse_key(key, prefix, &index)) {
      return support::Status::error(
          support::diagnostic_id::kConfigTypeMismatch,
          key + " is not " + prefix + ".<index>.bytes");
    }
    std::uint64_t raw = 0;
    support::Status status = config.get_u64(key, &raw);
    if (!status.is_ok()) return status;
    if (raw == 0 || raw > std::numeric_limits<std::uint32_t>::max()) {
      return support::Status::error(
          support::diagnostic_id::kParameterDomain,
          key + " is not a positive 32-bit byte count");
    }
    indexed.push_back(
        IndexedValue{index, static_cast<std::uint32_t>(raw), key});
  }
  if (indexed.empty()) {
    return support::Status::error(support::diagnostic_id::kConfigKeyMissing,
                                  prefix + ".0.bytes");
  }
  std::sort(indexed.begin(), indexed.end(),
            [](const IndexedValue& left, const IndexedValue& right) {
              return left.index < right.index;
            });
  std::vector<std::string> value_keys;
  values->clear();
  for (std::size_t i = 0; i < indexed.size(); ++i) {
    if (indexed[i].index != i) {
      return support::Status::error(
          support::diagnostic_id::kParameterDomain,
          prefix + " indices are not contiguous from zero");
    }
    values->push_back(indexed[i].value);
    value_keys.push_back(indexed[i].key);
  }
  return support::check_parameter_provenance(config, value_keys);
}

}  // namespace model
}  // namespace nvarchsim
