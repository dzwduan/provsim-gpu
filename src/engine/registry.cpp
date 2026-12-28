#include "engine/registry.h"

namespace nvarchsim {
namespace engine {
namespace registry_detail {

support::Status unknown_name(const std::string& name,
                             const std::vector<std::string>& registered) {
  std::string detail = "no factory is registered under \"" + name + "\"; registered names are";
  if (registered.empty()) {
    detail += " none";
  }
  for (std::size_t i = 0; i < registered.size(); ++i) {
    detail += " ";
    detail += registered[i];
  }
  return support::Status::error(support::diagnostic_id::kFactoryNameUnknown, detail);
}

support::Status duplicate_name(const std::string& name) {
  return support::Status::error(support::diagnostic_id::kFactoryNameDuplicate,
                                "a factory is already registered under \"" + name +
                                    "\"; two implementations under one name make a configuration "
                                    "naming it ambiguous");
}

}  // namespace registry_detail
}  // namespace engine
}  // namespace nvarchsim
