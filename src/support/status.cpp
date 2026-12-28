#include "support/status.h"

#include <utility>

namespace nvarchsim {
namespace support {

Status::Status() : identifier_(nullptr), detail_() {}

Status::Status(const char* identifier, std::string detail)
    : identifier_(identifier), detail_(std::move(detail)) {}

Status Status::ok() { return Status(); }

Status Status::error(const char* identifier, std::string detail) {
  return Status(identifier, std::move(detail));
}

bool Status::is_ok() const { return identifier_ == nullptr; }

const char* Status::identifier() const { return identifier_; }

const std::string& Status::detail() const { return detail_; }

}  // namespace support
}  // namespace nvarchsim
