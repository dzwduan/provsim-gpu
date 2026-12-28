#ifndef NVARCHSIM_TESTS_SUPPORT_CHECK_H
#define NVARCHSIM_TESTS_SUPPORT_CHECK_H

#include <cstdio>
#include <string>

// The whole test harness. There is no framework here because these tests need
// three things from one -- a comparison, a location, and a count -- and every
// framework that supplies them also supplies a registration mechanism built on
// namespace-scope objects, which is the one construct DR-0002 rules out of this
// project.
//
// A failure is recorded and the run continues, so one invocation reports every
// disagreement rather than the first. Failures is passed explicitly for the same
// reason nothing else in this project has a global instance.

namespace nvarchsim {
namespace test {

class Failures {
 public:
  Failures() : count_(0) {}

  void record(const char* file, int line, const char* expression, const std::string& detail) {
    ++count_;
    std::fprintf(stderr, "%s:%d: %s\n", file, line, expression);
    if (!detail.empty()) {
      std::fprintf(stderr, "    %s\n", detail.c_str());
    }
  }

  int count() const { return count_; }

  // Returns the process exit status, so a main() is one line.
  int report(const char* subject) const {
    if (count_ == 0) {
      std::fprintf(stdout, "%s: ok\n", subject);
      return 0;
    }
    std::fprintf(stderr, "%s: %d check(s) failed\n", subject, count_);
    return 1;
  }

 private:
  int count_;
};

}  // namespace test
}  // namespace nvarchsim

#define NVARCHSIM_CHECK(failures, condition)                                    \
  do {                                                                          \
    if (!(condition)) {                                                         \
      (failures).record(__FILE__, __LINE__, #condition, std::string());         \
    }                                                                           \
  } while (false)

#define NVARCHSIM_CHECK_MSG(failures, condition, detail)                        \
  do {                                                                          \
    if (!(condition)) {                                                         \
      (failures).record(__FILE__, __LINE__, #condition, (detail));              \
    }                                                                           \
  } while (false)

#endif  // NVARCHSIM_TESTS_SUPPORT_CHECK_H
