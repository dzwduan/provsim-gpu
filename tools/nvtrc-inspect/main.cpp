#include <iostream>
#include <string>
#include <vector>

#include "inspect_report.h"
#include "support/config_tree.h"
#include "support/status.h"

namespace {

void write_usage(std::ostream& out) {
  out << "usage: nvtrc-inspect --config <file> [--config <file>]... "
         "[--reader v1|v2] <container>\n"
         "\n"
         "Reports what an NVTRC container states about itself and what the selected reader\n"
         "made of it. The exit is 0 when the container was accepted, 1 when it was\n"
         "rejected, and 2 when the tool could not be run as asked.\n"
         "\n"
         "--config is required and has no default. The bounds the reader enforces come\n"
         "from the composed configuration and never from the container (DR-0011), so a\n"
         "run whose configuration is not stated is a run that cannot say what it would\n"
         "have accepted. --reader defaults to v1; select v2 to inspect allocation\n"
         "mapping/page metadata.\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> config_paths;
  std::string reader_kind = "v1";
  std::string container;
  for (int i = 1; i < argc; ++i) {
    const std::string argument(argv[i]);
    if (argument == "--help" || argument == "-h") {
      write_usage(std::cout);
      return nvarchsim::tools::kExitAccepted;
    }
    if (argument == "--config") {
      if (i + 1 >= argc) {
        std::cerr << "nvtrc-inspect: --config needs a path\n";
        return nvarchsim::tools::kExitNotRunnable;
      }
      ++i;
      config_paths.push_back(std::string(argv[i]));
      continue;
    }
    if (argument == "--reader") {
      if (i + 1 >= argc) {
        std::cerr << "nvtrc-inspect: --reader needs v1 or v2\n";
        return nvarchsim::tools::kExitNotRunnable;
      }
      reader_kind = std::string(argv[++i]);
      continue;
    }
    if (!container.empty()) {
      std::cerr << "nvtrc-inspect: " << argument << " is a second container; this tool reads one\n";
      return nvarchsim::tools::kExitNotRunnable;
    }
    container = argument;
  }

  if (config_paths.empty() || container.empty()) {
    write_usage(std::cerr);
    return nvarchsim::tools::kExitNotRunnable;
  }

  nvarchsim::support::ConfigTree config;
  const nvarchsim::support::Status loaded = nvarchsim::support::load_config(config_paths, &config);
  if (!loaded.is_ok()) {
    std::cerr << "nvtrc-inspect: " << loaded.identifier() << ": " << loaded.detail() << "\n";
    return nvarchsim::tools::kExitNotRunnable;
  }

  return nvarchsim::tools::inspect_container(config, reader_kind, container, std::cout);
}
