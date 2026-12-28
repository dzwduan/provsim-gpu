// The shipped structural parameters, read as the model reads them.
//
// The subject is the shipped file and not a copy of its numbers. What is
// checked is what an edit elsewhere can break invisibly: that every key
// load_memory_params requires is present in the shipped configuration, that the
// two measured figures in it are the measurements and not round numbers, that
// the port bandwidth and the line size still produce spec-05 section 6's
// two-cycle acceptance interval, and that assumption A1 has no default anywhere
// so that a run can select it -- which is the property spec-05 section 11's
// run-once row depends on and which nothing else in the system would reveal.

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "check.h"
#include "model/memory_params.h"
#include "support/config_tree.h"
#include "support/diagnostic.h"

namespace {

using nvarchsim::model::LineMapping;
using nvarchsim::model::MemoryParams;
using nvarchsim::model::load_memory_params;
using nvarchsim::support::ConfigTree;
using nvarchsim::support::Status;
using nvarchsim::test::Failures;

bool identifier_is(const Status& status, const char* expected) {
  return !status.is_ok() && std::string(status.identifier()) == std::string(expected);
}

void write_file(const std::string& path, const std::string& text) {
  std::ofstream out(path.c_str());
  out << text;
}

// The shipped file plus a run's own selections, which is how a run composes
// them. load_config refuses a key defined twice rather than overriding, so this
// composition succeeds only while no shipped file defines memory.a1.hash.
Status load_composed(const std::string& shipped, const std::string& selection,
                     MemoryParams* out) {
  std::vector<std::string> paths;
  paths.push_back(shipped);
  if (!selection.empty()) {
    paths.push_back(selection);
  }
  ConfigTree tree;
  const Status composed = nvarchsim::support::load_config(paths, &tree);
  if (!composed.is_ok()) {
    return composed;
  }
  return load_memory_params(tree, out);
}

void check_shipped(Failures& failures, const std::string& shipped, const std::string& scratch) {
  const std::string selection = scratch + "/params-line-aligned.txt";
  write_file(selection, "memory.a1.hash = line_aligned_allocation\n");

  MemoryParams params;
  const Status status = load_composed(shipped, selection, &params);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }

  NVARCHSIM_CHECK(failures, params.line_mapping == LineMapping::LineAlignedAllocation);

  // spec-05 section 6: the shared access port accepts one request every two
  // cycles. It is expressed as a bandwidth, so the interval is a consequence of
  // two keys rather than a number of its own, and an edit to either that does
  // not preserve the ratio has changed the issue rate without touching code.
  NVARCHSIM_CHECK(failures, params.l1_port_bytes_per_cycle != 0 &&
                                (params.line_bytes + params.l1_port_bytes_per_cycle - 1) /
                                        params.l1_port_bytes_per_cycle == 2);

  // The two figures in this file that were measured rather than declared. The
  // L0 constant miss penalty is the evidence that there are two L0 constant
  // caches and not one, and 101376 is what the device reports for
  // sharedMemPerBlockOptin; a carveout limit rounded to 102400 would admit a
  // launch the hardware refuses.
  //
  // The penalty was the paper's 79 until microbench/rows/constant_l0 ran the
  // same experiment on the correlation target and read 64. What this check is
  // for did not change with the number: an edit that puts a declared figure
  // back here has to change this line too.
  NVARCHSIM_CHECK(failures, params.constant_l0_miss_penalty_cycles == 64);
  NVARCHSIM_CHECK(failures, params.shared_block_optin_max_bytes == 101376);
}

void check_a1_selection(Failures& failures, const std::string& shipped,
                        const std::string& scratch) {
  MemoryParams params;

  // No shipped file defines memory.a1.hash, so the shipped file alone does not
  // load. This is the assumption being visible rather than defaulted: spec-05
  // section 13 calls A1 the load-bearing assumption and section 11 varies it
  // across two runs, which a default in a layer file would make impossible
  // without editing that file.
  const Status unselected = load_composed(shipped, std::string(), &params);
  NVARCHSIM_CHECK_MSG(
      failures, identifier_is(unselected, nvarchsim::support::diagnostic_id::kConfigKeyMissing),
      unselected.detail());

  // The second declared mapping is refused by name, with the reason. A run that
  // selects it fails decidably instead of receiving the first mapping under the
  // second name.
  const std::string packed = scratch + "/params-packed-logical.txt";
  write_file(packed, "memory.a1.hash = packed_logical\n");
  const Status unavailable = load_composed(shipped, packed, &params);
  NVARCHSIM_CHECK_MSG(
      failures,
      identifier_is(unavailable, nvarchsim::support::diagnostic_id::kFidelityUnavailable),
      unavailable.detail());

  // A name outside the declared set is a different failure from a declared name
  // this stage cannot serve, and the two are not reported as one.
  const std::string invented = scratch + "/params-invented-hash.txt";
  write_file(invented, "memory.a1.hash = plausible\n");
  const Status unknown = load_composed(shipped, invented, &params);
  NVARCHSIM_CHECK_MSG(
      failures, identifier_is(unknown, nvarchsim::support::diagnostic_id::kConfigTypeMismatch),
      unknown.detail());
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s <config/memory_structure.txt> <scratch-directory>\n", argv[0]);
    return 2;
  }

  Failures failures;
  check_shipped(failures, argv[1], argv[2]);
  check_a1_selection(failures, argv[1], argv[2]);
  return failures.report("model-memory-params");
}
