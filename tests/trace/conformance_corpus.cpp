// The spec-01 s.7.5 conformance procedure run over containers on disk.
//
// plan-l1-v2-stages AC-5 requires the procedure to run "on every container
// produced in Stage 2 and every container used in Stage 4", in two pairings:
//
//     capture off      v1 against v2
//     capture on       null-stage v2 against the shipped stage selection
//
// A container from a real kernel is produced by the tracer on a GPU host, so
// this subject takes its containers as arguments instead of building them. That
// is the whole difference between it and trace_v2_container_test's
// check_conformance, which builds both sides from the sample program: the
// procedure, the harness and the comparison are the same code in both, and this
// one supplies a corpus the sample cannot.
//
// It is not registered with add_test. The corpus it decides over is written by a
// trace campaign and exists on neither host until that campaign has run, so a
// registered check would fail on the development host for want of a GPU and on
// the GPU host for want of a campaign. The project already separates the two
// this way -- microbench-ground-truth is registered inside the CUDA guard and
// the checks in tests/validate deliberately need no GPU -- and the runnable form
// here is one step further out, because a campaign is not a build. The driver is
// microbench/conformance-campaign.sh, which pairs the containers a campaign
// produced and passes them in.
//
// Usage: trace_conformance_corpus <reader-config> <kind> <path> <kind> <path>...
//   Arguments after the configuration are read four at a time, one pair per
//   four: the kind and path of side A then the kind and path of side B. A kind
//   is v1 or v2, and it selects the reader rather than being detected from the
//   file, for the reason nvas-size states: the bounds a container would have
//   been accepted under are what the reader decides, so naming the reader is
//   naming the question.
//
// No pair is an error and not a pass. A conformance run that compared nothing
// and reported success is the failure mode the whole procedure exists against,
// so an empty argument list exits 2 with the usage rather than 0.

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "check.h"
#include "conformance.h"
#include "support/config_tree.h"
#include "support/status.h"
#include "trace/trace_seam.h"

namespace {

using nvarchsim::support::ConfigTree;
using nvarchsim::support::Status;
using nvarchsim::test::DrainedTrace;
using nvarchsim::test::Failures;

std::string describe(const Status& status) {
  if (status.is_ok()) {
    return "ok";
  }
  return std::string(status.identifier()) + ": " + status.detail();
}

void usage(const char* program) {
  std::fprintf(stderr,
               "usage: %s <reader-config> <kind> <path> <kind> <path>...\n"
               "  Compares containers four arguments at a time, side A then side B,\n"
               "  by the conformance procedure of spec-01 section 7.5. A kind is v1\n"
               "  or v2 and names the reader the container is read through.\n",
               program);
}

// One side of one pair: the reader named, the container opened, the stream
// drained. Held together because the drained events name warps by handle and
// warp_key resolves a handle only while its reader is alive.
struct Side {
  std::string kind;
  std::string path;
  std::unique_ptr<nvarchsim::trace::TraceReader> reader;
  DrainedTrace drained;
};

bool open_and_drain(const ConfigTree& config, Side* side, std::string* failure) {
  if (side->kind == "v1") {
    side->reader = nvarchsim::trace::make_v1_reader(config);
  } else if (side->kind == "v2") {
    side->reader = nvarchsim::trace::make_v2_reader(config);
  } else {
    *failure = "\"" + side->kind + "\" is not a container encoding; this project has v1 and v2";
    return false;
  }
  const Status opened = side->reader->open(side->path);
  if (!opened.is_ok()) {
    *failure = side->path + ": " + describe(opened);
    return false;
  }
  if (!nvarchsim::test::drain(side->reader.get(), &side->drained, failure)) {
    *failure = side->path + ": " + *failure;
    return false;
  }
  return true;
}

// Steps 1 through 6 over one pair. The two sides are dropped before the next
// pair is read: s.7.5 states the procedure's cost is a full drain of both
// containers into memory, and a corpus run holds two of them and not the corpus.
bool compare_pair(Failures& failures, const ConfigTree& config, const std::string& kind_a,
                  const std::string& path_a, const std::string& kind_b, const std::string& path_b) {
  Side a;
  Side b;
  a.kind = kind_a;
  a.path = path_a;
  b.kind = kind_b;
  b.path = path_b;

  std::string failure;
  if (!open_and_drain(config, &a, &failure)) {
    NVARCHSIM_CHECK_MSG(failures, false, failure);
    return false;
  }
  if (!open_and_drain(config, &b, &failure)) {
    NVARCHSIM_CHECK_MSG(failures, false, failure);
    return false;
  }

  bool conforms = true;
  std::string difference;
  if (!nvarchsim::test::statics_equal(a.reader->statics(), b.reader->statics(), &difference)) {
    NVARCHSIM_CHECK_MSG(failures, false, "statics: " + difference);
    conforms = false;
  }
  if (!nvarchsim::test::drained_equal(a.drained, b.drained, &difference)) {
    NVARCHSIM_CHECK_MSG(failures, false, "events: " + difference);
    conforms = false;
  }
  return conforms;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    usage(argv[0]);
    return 2;
  }
  const int container_args = argc - 2;
  if (container_args == 0 || container_args % 4 != 0) {
    std::fprintf(stderr, "%s: %d argument(s) after the configuration, which is not a whole number "
                         "of pairs at four arguments each\n",
                 argv[0], container_args);
    usage(argv[0]);
    return 2;
  }

  std::vector<std::string> config_paths;
  config_paths.push_back(std::string(argv[1]));
  ConfigTree config;
  const Status loaded = nvarchsim::support::load_config(config_paths, &config);
  if (!loaded.is_ok()) {
    std::fprintf(stderr, "%s: %s\n", argv[0], describe(loaded).c_str());
    return 2;
  }

  Failures failures;
  int pairs = 0;
  int conforming = 0;
  for (int i = 2; i < argc; i += 4) {
    ++pairs;
    const std::string kind_a(argv[i]);
    const std::string path_a(argv[i + 1]);
    const std::string kind_b(argv[i + 2]);
    const std::string path_b(argv[i + 3]);
    // Printed before the comparison rather than after it, so a pair that ends
    // the process -- a container large enough to exhaust memory is the one way
    // that happens here -- is named in the output rather than left to be the
    // one after the last line.
    std::fprintf(stdout, "pair %d: %s %s against %s %s\n", pairs, kind_a.c_str(), path_a.c_str(),
                 kind_b.c_str(), path_b.c_str());
    std::fflush(stdout);
    // The verdict carries the pair number rather than standing alone, because
    // the difference that produced it is written to the standard error by the
    // harness and a caller that merged the two streams would otherwise have to
    // count lines to know which pair a bare verdict belonged to.
    if (compare_pair(failures, config, kind_a, path_a, kind_b, path_b)) {
      ++conforming;
      std::fprintf(stdout, "pair %d verdict: conforms\n", pairs);
    } else {
      std::fprintf(stdout, "pair %d verdict: differs\n", pairs);
    }
    std::fflush(stdout);
  }

  std::fprintf(stdout, "pairs %d, conforming %d\n", pairs, conforming);
  return failures.report("trace-conformance-corpus");
}
