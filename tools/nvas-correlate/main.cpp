#include <fstream>
#include <iostream>
#include <string>

#include "correlate_run.h"

namespace {

void write_usage(std::ostream& out) {
  out << "usage: nvas-correlate --record <file> --sim <dir> [options]\n"
         "\n"
         "Compares what the hardware charged for a region against what the model charged\n"
         "for the same region of the same container, and writes the per-mechanism table\n"
         "and the spec-07 section 5 residual decomposition.\n"
         "\n"
         "  --record <file>    the hardware measurement record for the correlation\n"
         "                     target, written by microbench-run --record. Required.\n"
         "  --sim <dir>        the directory microbench/trace-campaign.sh wrote, holding\n"
         "                     one <row>.<point>.sim.txt per point. Required.\n"
         "  --cross <file>     the other host's record of the same rows. It bounds the\n"
         "                     latency-provenance class and nothing else: the difference\n"
         "                     between the two parts on one kernel is the only measured\n"
         "                     statement this project has about what an ampere-measured\n"
         "                     parameter costs on Ada. Without it that class has no\n"
         "                     evidence and its amount stays in unattributed.\n"
         "  --sim-a1 <dir>     the same campaign replayed under the second declared A1\n"
         "                     hash, for spec-07 section 5's address-mapping procedure.\n"
         "  --config <file>    a configuration file, in composition order, for the\n"
         "                     provenance census. Repeatable.\n"
         "  --report <file>    where the report goes; standard output when absent.\n"
         "\n"
         "Exit: 0 the decomposition reconstructed the residual, 1 it did not, 2 the tool\n"
         "could not be run as asked.\n";
}

}  // namespace

int main(int argc, char** argv) {
  nvarchsim::tools::CorrelateOptions options;
  std::string report_path;

  for (int i = 1; i < argc; ++i) {
    const std::string argument(argv[i]);
    const bool has_value = i + 1 < argc;
    if (argument == "--help" || argument == "-h") {
      write_usage(std::cout);
      return nvarchsim::tools::kCorrelateExitOk;
    }
    if (argument == "--record" && has_value) {
      options.record_path = argv[++i];
      continue;
    }
    if (argument == "--cross" && has_value) {
      options.cross_record_path = argv[++i];
      continue;
    }
    if (argument == "--sim" && has_value) {
      options.sim_dir = argv[++i];
      continue;
    }
    if (argument == "--sim-a1" && has_value) {
      options.sim_a1_dir = argv[++i];
      continue;
    }
    if (argument == "--config" && has_value) {
      options.config_paths.push_back(std::string(argv[++i]));
      continue;
    }
    if (argument == "--report" && has_value) {
      report_path = argv[++i];
      continue;
    }
    std::cerr << "nvas-correlate: unrecognised argument " << argument << "\n";
    write_usage(std::cerr);
    return nvarchsim::tools::kCorrelateExitNotRunnable;
  }

  if (options.record_path.empty() || options.sim_dir.empty()) {
    write_usage(std::cerr);
    return nvarchsim::tools::kCorrelateExitNotRunnable;
  }

  if (report_path.empty()) {
    return nvarchsim::tools::correlate(options, std::cout, std::cerr);
  }

  std::ofstream file(report_path.c_str());
  if (!file) {
    std::cerr << "nvas-correlate: cannot open " << report_path << " for writing\n";
    return nvarchsim::tools::kCorrelateExitNotRunnable;
  }
  const int result = nvarchsim::tools::correlate(options, file, std::cerr);
  file.close();
  return result;
}
