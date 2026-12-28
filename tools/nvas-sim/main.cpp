#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>

#include "replay_run.h"

namespace {

void write_usage(std::ostream& out) {
  out << "usage: nvas-sim --config <file> [--config <file>]... [options] <container>\n"
         "\n"
         "Replays one .nvtrc container through model::ReplayDriver and writes what the\n"
         "run cost. The report is a support::ConfigTree file, so nvas-correlate reads it\n"
         "with support::load_config and needs no parser of its own.\n"
         "\n"
         "  --config <file>   a configuration file, in composition order. Required and\n"
         "                    with no default: the layer files state the parameters and\n"
         "                    the run file states the selections, and a run that did not\n"
         "                    say which it composed cannot say what it simulated.\n"
         "  --report <file>   where the report goes; standard output when absent.\n"
         "  --region <file>   replay only the measured region, declared by the run that\n"
         "                    produced the container as region.function, region.open_pc\n"
         "                    and region.close_pc in a key = value file. That interval is\n"
         "                    what DR-0006 measures on hardware; without it the whole\n"
         "                    kernel is replayed, prologue and epilogue included, and the\n"
         "                    cycle count is not the quantity a microbenchmark record\n"
         "                    holds. microbench-run --trace writes one per container.\n"
         "  --provenance-list <file>\n"
         "                    write one line per hardware parameter of the composed\n"
         "                    configuration: key, value, provenance tag and file:line,\n"
         "                    tab-separated, so an audit of what a run quoted does not\n"
         "                    have to rebuild the composition to find where a number\n"
         "                    was set.\n"
         "  --reader v1|v2    the container encoding; v1 by default, which is what the\n"
         "                    NVBit tool writes.\n"
         "  --sm-id <n>       the SM identifier the driver reports under; 0 by default.\n"
         "  --full-gpu        replay every launch and CTA over the configured SM count;\n"
         "                    incompatible with --region.\n"
         "  --modeled-sm-count <n>\n"
         "                    with --full-gpu, schedule every CTA over only n SMs while\n"
         "                    retaining the physical target identity and configured shared\n"
         "                    L2/DRAM. n is 1 or a whole number of target TPCs. This is\n"
         "                    a host-throughput run, not accuracy output.\n"
         "\n"
         "Exit: 0 the run finished, 1 the run or the container failed, 2 the tool could\n"
         "not be run as asked.\n";
}

}  // namespace

int main(int argc, char** argv) {
  nvarchsim::tools::ReplayOptions options;
  std::string report_path;

  for (int i = 1; i < argc; ++i) {
    const std::string argument(argv[i]);
    const bool has_value = i + 1 < argc;
    if (argument == "--help" || argument == "-h") {
      write_usage(std::cout);
      return nvarchsim::tools::kSimExitOk;
    }
    if (argument == "--config" && has_value) {
      options.config_paths.push_back(std::string(argv[++i]));
      continue;
    }
    if (argument == "--report" && has_value) {
      report_path = argv[++i];
      continue;
    }
    if (argument == "--reader" && has_value) {
      options.reader_kind = argv[++i];
      continue;
    }
    if (argument == "--sm-id" && has_value) {
      options.sm_id = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
      continue;
    }
    if (argument == "--full-gpu") {
      options.full_gpu = true;
      continue;
    }
    if (argument == "--modeled-sm-count" && has_value) {
      const unsigned long count = std::strtoul(argv[++i], nullptr, 10);
      if (count == 0 || count > std::numeric_limits<std::uint32_t>::max()) {
        std::cerr << "nvas-sim: --modeled-sm-count must be a positive 32-bit value\n";
        return nvarchsim::tools::kSimExitNotRunnable;
      }
      options.modeled_sm_count = static_cast<std::uint32_t>(count);
      continue;
    }
    if (argument == "--region" && has_value) {
      options.region_path = argv[++i];
      continue;
    }
    if (argument == "--provenance-list" && has_value) {
      options.provenance_list_path = argv[++i];
      continue;
    }
    if (!argument.empty() && argument[0] == '-') {
      std::cerr << "nvas-sim: unknown option " << argument << "\n";
      write_usage(std::cerr);
      return nvarchsim::tools::kSimExitNotRunnable;
    }
    if (!options.container.empty()) {
      std::cerr << "nvas-sim: " << argument << " is a second container; this tool replays one\n";
      return nvarchsim::tools::kSimExitNotRunnable;
    }
    options.container = argument;
  }

  if (options.config_paths.empty() || options.container.empty()) {
    write_usage(std::cerr);
    return nvarchsim::tools::kSimExitNotRunnable;
  }

  if (report_path.empty()) {
    return nvarchsim::tools::replay_container(options, std::cout, std::cerr);
  }

  std::ofstream file(report_path.c_str());
  if (!file) {
    std::cerr << "nvas-sim: cannot open " << report_path << " for writing\n";
    return nvarchsim::tools::kSimExitNotRunnable;
  }
  const int result = nvarchsim::tools::replay_container(options, file, std::cerr);
  file.close();
  return result;
}
