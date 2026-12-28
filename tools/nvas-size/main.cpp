#include <iostream>
#include <string>
#include <vector>

#include "size_report.h"
#include "support/config_tree.h"
#include "support/status.h"

namespace {

void write_usage(std::ostream& out) {
  out << "usage: nvas-size --config <file> [--config <file>]... [--reader v1|v2] <container>\n"
         "\n"
         "Reports spec-07 section 7's size figure over one container: mean stored bytes\n"
         "per dynamic warp-level instruction, with its numerator and its denominator.\n"
         "The exit is 0 when the container was drained, 1 when the reader rejected it,\n"
         "and 2 when the tool could not be run as asked.\n"
         "\n"
         "This is the second of the two counters spec-07 section 11 commits. The first\n"
         "is the tracer's own, counted as the records are emitted; this one takes the\n"
         "numerator from the filesystem and the denominator from a drain of the event\n"
         "stream, so neither half is the writer's claim about itself.\n"
         "\n"
         "--config is required and has no default, for the reason nvtrc-inspect states:\n"
         "the bounds the reader enforces come from the composed configuration and never\n"
         "from the container (DR-0011).\n"
         "--reader defaults to v2. A v1 container needs v1; the encodings are not\n"
         "detected from the file, because the reader's bounds are what decides what it\n"
         "would have accepted.\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> config_paths;
  std::string reader_kind = "v2";
  std::string container;
  for (int i = 1; i < argc; ++i) {
    const std::string argument(argv[i]);
    if (argument == "--help" || argument == "-h") {
      write_usage(std::cout);
      return nvarchsim::tools::kSizeExitReported;
    }
    if (argument == "--config") {
      if (i + 1 >= argc) {
        std::cerr << "nvas-size: --config needs a path\n";
        return nvarchsim::tools::kSizeExitNotRunnable;
      }
      ++i;
      config_paths.push_back(std::string(argv[i]));
      continue;
    }
    if (argument == "--reader") {
      if (i + 1 >= argc) {
        std::cerr << "nvas-size: --reader needs v1 or v2\n";
        return nvarchsim::tools::kSizeExitNotRunnable;
      }
      ++i;
      reader_kind = std::string(argv[i]);
      continue;
    }
    if (!container.empty()) {
      std::cerr << "nvas-size: " << argument << " is a second container; this tool reads one\n";
      return nvarchsim::tools::kSizeExitNotRunnable;
    }
    container = argument;
  }

  if (config_paths.empty() || container.empty()) {
    write_usage(std::cerr);
    return nvarchsim::tools::kSizeExitNotRunnable;
  }

  nvarchsim::support::ConfigTree config;
  const nvarchsim::support::Status loaded =
      nvarchsim::support::load_config(config_paths, &config);
  if (!loaded.is_ok()) {
    std::cerr << "nvas-size: " << loaded.identifier() << ": " << loaded.detail() << "\n";
    return nvarchsim::tools::kSizeExitNotRunnable;
  }

  return nvarchsim::tools::report_size(config, reader_kind, container, std::cout);
}
