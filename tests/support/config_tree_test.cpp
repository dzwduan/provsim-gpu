// Subject: ConfigTree has no defaults.
//
// The out parameter of every getter is set to a value the file cannot produce
// before the call, so a getter that returned ok without writing, or wrote
// before deciding, is visible here rather than inferred from the return value.

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "check.h"
#include "support/config_tree.h"
#include "support/diagnostic.h"
#include "support/status.h"

using nvarchsim::support::ConfigTree;
using nvarchsim::support::Status;
using nvarchsim::test::Failures;
namespace diagnostic_id = nvarchsim::support::diagnostic_id;

namespace {

const std::uint64_t kUntouchedU64 = 0xDEADBEEFDEADBEEFull;
const double kUntouchedF64 = -1.5;

std::string write_file(const std::string& directory, const std::string& name,
                       const std::string& content) {
  const std::string path = directory + "/" + name;
  std::ofstream file(path.c_str(), std::ios::out | std::ios::trunc);
  file << content;
  file.close();
  return path;
}

bool has(const std::string& text, const std::string& needle) {
  return text.find(needle) != std::string::npos;
}

std::string join(const std::vector<std::string>& keys) {
  std::string joined;
  for (std::size_t i = 0; i < keys.size(); ++i) {
    if (i != 0) {
      joined += " ";
    }
    joined += keys[i];
  }
  return joined;
}

void check_composition(Failures& failures, const std::string& scratch) {
  const std::string memory = write_file(scratch, "memory.txt",
                                        "# the memory layer's parameters\n"
                                        "memory.l1.line_bytes = 128        # comment to end of line\n"
                                        "memory.latency.global_hit = 32\n"
                                        "\n"
                                        "memory.l2.capacity_bytes = 75497472\n");
  const std::string sm = write_file(scratch, "sm.txt",
                                    "sm.arbiter.kind = greedy-then-oldest\n"
                                    "sm.warps_per_scheduler = 12\n"
                                    "sm_environment.kind = single-client\n");

  std::vector<std::string> paths;
  paths.push_back(memory);
  paths.push_back(sm);

  ConfigTree tree;
  const Status loaded = nvarchsim::support::load_config(paths, &tree);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), loaded.detail());
  if (!loaded.is_ok()) {
    return;
  }

  // A tree loaded from two files answers for keys from both.
  std::uint64_t line_bytes = kUntouchedU64;
  NVARCHSIM_CHECK(failures, tree.get_u64("memory.l1.line_bytes", &line_bytes).is_ok());
  NVARCHSIM_CHECK(failures, line_bytes == 128);

  std::string arbiter;
  NVARCHSIM_CHECK(failures, tree.get_str("sm.arbiter.kind", &arbiter).is_ok());
  NVARCHSIM_CHECK(failures, arbiter == "greedy-then-oldest");

  // The file states no type. 128 is an unsigned integer and a real number, and
  // which it is belongs to the reading code.
  double as_real = kUntouchedF64;
  NVARCHSIM_CHECK(failures, tree.get_f64("memory.l1.line_bytes", &as_real).is_ok());
  NVARCHSIM_CHECK(failures, as_real == 128.0);

  // Lexicographic on the whole dotted key, and the prefix matches on
  // components: sm does not reach sm_environment.
  const std::vector<std::string> memory_keys = tree.keys_under("memory");
  NVARCHSIM_CHECK_MSG(failures,
                      join(memory_keys) == "memory.l1.line_bytes memory.l2.capacity_bytes "
                                           "memory.latency.global_hit",
                      join(memory_keys));
  NVARCHSIM_CHECK_MSG(failures, join(tree.keys_under("sm")) ==
                                    "sm.arbiter.kind sm.warps_per_scheduler",
                      join(tree.keys_under("sm")));
  NVARCHSIM_CHECK(failures, join(tree.keys_under("sm.")) == join(tree.keys_under("sm")));
  NVARCHSIM_CHECK(failures, tree.keys_under("").size() == tree.size());
  NVARCHSIM_CHECK(failures, tree.keys_under("memory.l1.line_bytes").size() == 1);

  std::string origin_path;
  std::size_t origin_line = 0;
  NVARCHSIM_CHECK(failures,
                  tree.origin_of("sm.warps_per_scheduler", &origin_path, &origin_line).is_ok());
  NVARCHSIM_CHECK(failures, origin_path == sm);
  NVARCHSIM_CHECK(failures, origin_line == 2);
}

void check_no_defaults(Failures& failures, const std::string& scratch) {
  const std::string path = write_file(scratch, "types.txt",
                                      "sm.arbiter.kind = greedy-then-oldest\n"
                                      "memory.l1.line_bytes = 128\n");
  std::vector<std::string> paths;
  paths.push_back(path);

  ConfigTree tree;
  NVARCHSIM_CHECK(failures, nvarchsim::support::load_config(paths, &tree).is_ok());

  // A missing key is an error naming the key, and the out parameter is not
  // written: a caller that ignores the Status reads what it initialised.
  std::uint64_t value = kUntouchedU64;
  const Status missing = tree.get_u64("memory.l1.associativity", &value);
  NVARCHSIM_CHECK(failures, !missing.is_ok());
  NVARCHSIM_CHECK(failures, value == kUntouchedU64);
  if (!missing.is_ok()) {
    NVARCHSIM_CHECK(failures,
                    std::string(missing.identifier()) == std::string(diagnostic_id::kConfigKeyMissing));
    NVARCHSIM_CHECK_MSG(failures, has(missing.detail(), "memory.l1.associativity"),
                        missing.detail());
  }

  // A word read as a number is a type mismatch and not a parse of whatever
  // leading digits it happens to have.
  value = kUntouchedU64;
  const Status mismatch = tree.get_u64("sm.arbiter.kind", &value);
  NVARCHSIM_CHECK(failures, !mismatch.is_ok());
  NVARCHSIM_CHECK(failures, value == kUntouchedU64);
  if (!mismatch.is_ok()) {
    NVARCHSIM_CHECK(failures, std::string(mismatch.identifier()) ==
                                  std::string(diagnostic_id::kConfigTypeMismatch));
    NVARCHSIM_CHECK_MSG(failures, has(mismatch.detail(), "sm.arbiter.kind"), mismatch.detail());
  }

  double real = kUntouchedF64;
  NVARCHSIM_CHECK(failures, !tree.get_f64("sm.arbiter.kind", &real).is_ok());
  NVARCHSIM_CHECK(failures, real == kUntouchedF64);

  std::string text = "untouched";
  NVARCHSIM_CHECK(failures, !tree.get_str("no.such.key", &text).is_ok());
  NVARCHSIM_CHECK(failures, text == "untouched");
}

void check_duplicate_is_refused(Failures& failures, const std::string& scratch) {
  const std::string first = write_file(scratch, "first.txt", "memory.l1.line_bytes = 128\n");
  const std::string second = write_file(scratch, "second.txt",
                                        "memory.l2.capacity_bytes = 75497472\n"
                                        "memory.l1.line_bytes = 64\n");
  std::vector<std::string> paths;
  paths.push_back(first);
  paths.push_back(second);

  ConfigTree tree;
  const Status loaded = nvarchsim::support::load_config(paths, &tree);
  NVARCHSIM_CHECK(failures, !loaded.is_ok());
  if (!loaded.is_ok()) {
    NVARCHSIM_CHECK(failures, std::string(loaded.identifier()) ==
                                  std::string(diagnostic_id::kConfigDuplicateKey));
    // Both definitions are named, because a report that names one of them
    // leaves the reader to find the other.
    NVARCHSIM_CHECK_MSG(failures, has(loaded.detail(), "memory.l1.line_bytes"), loaded.detail());
    NVARCHSIM_CHECK_MSG(failures, has(loaded.detail(), first), loaded.detail());
    NVARCHSIM_CHECK_MSG(failures, has(loaded.detail(), second), loaded.detail());
  }
  // Not last-one-wins: nothing was composed.
  NVARCHSIM_CHECK(failures, tree.size() == 0);
}

void check_syntax_is_refused(Failures& failures, const std::string& scratch) {
  const std::string no_equals = write_file(scratch, "no-equals.txt",
                                           "memory.l1.line_bytes = 128\n"
                                           "memory.l1.associativity 4\n");
  std::vector<std::string> paths;
  paths.push_back(no_equals);

  ConfigTree tree;
  Status loaded = nvarchsim::support::load_config(paths, &tree);
  NVARCHSIM_CHECK(failures, !loaded.is_ok());
  if (!loaded.is_ok()) {
    NVARCHSIM_CHECK(failures,
                    std::string(loaded.identifier()) == std::string(diagnostic_id::kConfigSyntax));
    NVARCHSIM_CHECK_MSG(failures, has(loaded.detail(), no_equals + ":2"), loaded.detail());
  }

  const std::string no_value = write_file(scratch, "no-value.txt",
                                          "memory.l1.line_bytes =\n");
  paths.clear();
  paths.push_back(no_value);
  loaded = nvarchsim::support::load_config(paths, &tree);
  NVARCHSIM_CHECK(failures, !loaded.is_ok());
  if (!loaded.is_ok()) {
    NVARCHSIM_CHECK(failures,
                    std::string(loaded.identifier()) == std::string(diagnostic_id::kConfigSyntax));
    NVARCHSIM_CHECK_MSG(failures, has(loaded.detail(), no_value + ":1"), loaded.detail());
    NVARCHSIM_CHECK_MSG(failures, has(loaded.detail(), "memory.l1.line_bytes"), loaded.detail());
  }

  paths.clear();
  paths.push_back(scratch + "/there-is-no-such-file.txt");
  loaded = nvarchsim::support::load_config(paths, &tree);
  NVARCHSIM_CHECK(failures, !loaded.is_ok());
  if (!loaded.is_ok()) {
    NVARCHSIM_CHECK(failures,
                    std::string(loaded.identifier()) == std::string(diagnostic_id::kFileUnreadable));
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <scratch-directory>\n", argv[0]);
    return 2;
  }
  const std::string scratch(argv[1]);

  Failures failures;
  check_composition(failures, scratch);
  check_no_defaults(failures, scratch);
  check_duplicate_is_refused(failures, scratch);
  check_syntax_is_refused(failures, scratch);
  return failures.report("config tree");
}
