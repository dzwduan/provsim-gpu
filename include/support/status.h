#ifndef NVARCHSIM_SUPPORT_STATUS_H
#define NVARCHSIM_SUPPORT_STATUS_H

#include <string>

#include "support/toolchain.h"

namespace nvarchsim {
namespace support {

// The result of every operation that can fail. There is no exception path and
// no error code: a caller that ignores the return value is visible in review,
// and a caller that reads an out parameter without checking is reading a value
// the callee promises not to have touched.
//
// identifier() is a pointer into the diagnostic identifiers of diagnostic.h,
// which are string literals with static storage duration. Status therefore
// stores the pointer rather than a copy, and a caller must not pass a pointer
// into a temporary. detail() is the part that varies per occurrence -- the key
// that was missing, the two files that defined it -- and is owned.
class Status {
 public:
  Status();

  static Status ok();
  static Status error(const char* identifier, std::string detail);

  bool is_ok() const;
  const char* identifier() const;  // nullptr when ok
  const std::string& detail() const;

 private:
  Status(const char* identifier, std::string detail);

  const char* identifier_;
  std::string detail_;
};

}  // namespace support
}  // namespace nvarchsim

#endif  // NVARCHSIM_SUPPORT_STATUS_H
