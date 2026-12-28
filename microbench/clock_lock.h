#ifndef NVARCHSIM_MICROBENCH_CLOCK_LOCK_H
#define NVARCHSIM_MICROBENCH_CLOCK_LOCK_H

// The clock half of the ground truth of DR-0006 and spec-07 section 2.
//
// A cycle count is only a measurement if the clock it counts is the one the
// record says it is, so every program that publishes a region interval locks
// the SM clock to its maximum before measuring and reports what the attempt
// did. The attempt can fail -- a container without the privilege gets a refusal
// from the driver -- and that is a fact about the host rather than a failure of
// the measurement, because the value is in SM clocks either way. What is not
// allowed is a record that does not say which of the two happened.
//
// nvidia-smi rather than NVML, because the only two things wanted from it are a
// clock reading and a clock lock, both of which it prints and performs, and
// linking NVML would put a second build dependency on the lane for them.
//
// This is a header of inline functions because its two callers are a CUDA
// executable each, built by separate targets: microbench/main.cu, which locks
// once around a whole record, and tracer/corpus/gemm.cu, which locks around the
// one region it measures.

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>

namespace nvarchsim {
namespace microbench {

inline std::string run_command(const std::string& command, int* status) {
  std::string output;
  FILE* pipe = popen((command + " 2>&1").c_str(), "r");
  if (pipe == nullptr) {
    *status = -1;
    return output;
  }
  char buffer[512];
  while (std::fgets(buffer, sizeof(buffer), pipe) != nullptr) {
    output += buffer;
  }
  *status = pclose(pipe);
  return output;
}

inline std::string trim(const std::string& text) {
  std::string::size_type first = 0;
  while (first < text.size() && std::isspace(static_cast<unsigned char>(text[first]))) {
    ++first;
  }
  std::string::size_type last = text.size();
  while (last > first && std::isspace(static_cast<unsigned char>(text[last - 1]))) {
    --last;
  }
  return text.substr(first, last - first);
}

inline bool query_clock(const std::string& bus_id, const char* field, double* out) {
  int status = 0;
  const std::string command = "nvidia-smi --query-gpu=" + std::string(field) +
                              " --format=csv,noheader,nounits --id=" + bus_id;
  const std::string output = trim(run_command(command, &status));
  if (status != 0 || output.empty()) {
    return false;
  }
  char* end = nullptr;
  const double value = std::strtod(output.c_str(), &end);
  if (end == output.c_str()) {
    return false;
  }
  *out = value;
  return true;
}

// Locks the SM clock of one device to its own maximum. `behaviour` is written
// in every branch and is what a record quotes: the caller has no way to state
// the clock's behaviour other than what this returns.
inline bool lock_clocks(const std::string& bus_id, std::string* behaviour) {
  double maximum_clock = 0.0;
  if (!query_clock(bus_id, "clocks.max.sm", &maximum_clock)) {
    *behaviour = "not locked: nvidia-smi did not report clocks.max.sm";
    return false;
  }
  std::ostringstream command;
  command << "nvidia-smi --id=" << bus_id << " --lock-gpu-clocks=" << static_cast<long>(maximum_clock)
          << "," << static_cast<long>(maximum_clock);
  int status = 0;
  const std::string output = run_command(command.str(), &status);
  if (status != 0) {
    *behaviour = "not locked: nvidia-smi refused (" + trim(output) + ")";
    return false;
  }
  std::ostringstream text;
  text << "locked to " << static_cast<long>(maximum_clock) << " MHz with nvidia-smi";
  *behaviour = text.str();
  return true;
}

inline void reset_clocks(const std::string& bus_id) {
  int status = 0;
  run_command("nvidia-smi --id=" + bus_id + " --reset-gpu-clocks", &status);
}

}  // namespace microbench
}  // namespace nvarchsim

#endif  // NVARCHSIM_MICROBENCH_CLOCK_LOCK_H
