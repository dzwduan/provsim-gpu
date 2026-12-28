// spec-05 section 7's two constant caches, checked by the experiment that
// establishes there are two.
//
// An address is warmed through LDC and a fixed-latency instruction then
// references the same constant address. With two L0 caches the second reference
// misses and costs the measured penalty; with one it hits and costs nothing.
// That single difference is the whole content of the section, it is worth 79
// cycles on every kernel that reads a launch parameter after an LDC, and no
// aggregate statistic would show it going missing.
//
// The parameters come from the shipped file rather than from literals here, so
// this also fails if the group stops reading them.

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "check.h"
#include "model/memory_constant.h"
#include "model/memory_params.h"
#include "support/config_tree.h"

namespace {

using nvarchsim::engine::Cycle;
using nvarchsim::model::ConstantCache;
using nvarchsim::model::ConstantCacheGroup;
using nvarchsim::model::MemoryParams;
using nvarchsim::model::load_memory_params;
using nvarchsim::support::ConfigTree;
using nvarchsim::support::Status;
using nvarchsim::test::Failures;

Status load_shipped(const std::string& shipped, const std::string& scratch, MemoryParams* out) {
  const std::string selection = scratch + "/constant-line-aligned.txt";
  std::ofstream file(selection.c_str());
  file << "memory.a1.hash = line_aligned_allocation\n";
  file.close();

  std::vector<std::string> paths;
  paths.push_back(shipped);
  paths.push_back(selection);

  ConfigTree tree;
  const Status composed = nvarchsim::support::load_config(paths, &tree);
  if (!composed.is_ok()) {
    return composed;
  }
  return load_memory_params(tree, out);
}

// The paper's experiment, in three references to one address.
void check_ldc_then_fixed_latency_misses(Failures& failures, const MemoryParams& params) {
  ConstantCacheGroup group(params);

  const Cycle l0 = params.constant_l0_miss_penalty_cycles;
  const Cycle l1 = params.constant_l1_miss_penalty_cycles;

  // Cold everywhere: the L0 VL misses and so does the L1 behind it.
  NVARCHSIM_CHECK(failures, group.reference_variable_latency(0, 3, 0) == l0 + l1);

  // The address is now warm in L0 VL and in L1. A fixed-latency instruction
  // reading it consults L0 FL, which is a different cache and does not hold it,
  // so this costs the L0 penalty and not zero. One combined cache reports a hit
  // here, which is the modelling error this check exists to catch.
  NVARCHSIM_CHECK(failures, group.reference_fixed_latency(0, 3, 0) == l0);

  // And now it is warm in both L0s.
  NVARCHSIM_CHECK(failures, group.reference_fixed_latency(0, 3, 0) == 0);
  NVARCHSIM_CHECK(failures, group.reference_variable_latency(0, 3, 0) == 0);

  // The L0s are per sub-core and the L1 is not: a second sub-core's first
  // reference misses its own L0 and is served by the shared L1.
  NVARCHSIM_CHECK(failures, group.reference_fixed_latency(1, 3, 0) == l0);
}

void check_line_granularity_and_capacity(Failures& failures, const MemoryParams& params) {
  ConstantCacheGroup group(params);

  const Cycle l0 = params.constant_l0_miss_penalty_cycles;
  const Cycle l1 = params.constant_l1_miss_penalty_cycles;

  // One line, not one address: a byte offset within the line already resident
  // hits, and the first offset past it does not.
  NVARCHSIM_CHECK(failures, group.reference_variable_latency(0, 1, 0) == l0 + l1);
  NVARCHSIM_CHECK(failures,
                  group.reference_variable_latency(0, 1, params.constant_line_bytes - 1) == 0);
  NVARCHSIM_CHECK(failures,
                  group.reference_variable_latency(0, 1, params.constant_line_bytes) == l0 + l1);

  // Capacity decides whether a repeat reference hits. One line past the L0's
  // capacity evicts the least recently used one, which is the first; the L1 is
  // larger and still holds it, so the return is the L0 penalty alone.
  ConstantCache cache("check", params.constant_l0_lines, params.constant_line_bytes);
  for (std::uint32_t line = 0; line <= params.constant_l0_lines; ++line) {
    const bool hit = cache.reference(7, static_cast<std::uint64_t>(line) *
                                            params.constant_line_bytes);
    NVARCHSIM_CHECK(failures, !hit);
  }
  NVARCHSIM_CHECK(failures, cache.resident() == params.constant_l0_lines);
  NVARCHSIM_CHECK(failures, !cache.reference(7, 0));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s <config/memory_structure.txt> <scratch-directory>\n", argv[0]);
    return 2;
  }

  Failures failures;

  MemoryParams params;
  const Status loaded = load_shipped(argv[1], argv[2], &params);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), loaded.detail());
  if (loaded.is_ok()) {
    check_ldc_then_fixed_latency_misses(failures, params);
    check_line_granularity_and_capacity(failures, params);
  }

  return failures.report("model-memory-constant");
}
