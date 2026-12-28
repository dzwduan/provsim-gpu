// Subject: provenance identity.
//
// The recorded compiler path is compared against one explicitly requested
// through NVARCHSIM_CXX_COMPILER.
//
// When the variable is unset there is no request to compare against and the
// comparison is skipped, which the run says in as many words rather than
// reporting a check it did not make.

#include <cstdio>
#include <string>

#include "check.h"
#include "support/diagnostic.h"
#include "support/provenance.h"
#include "support/status.h"

using nvarchsim::support::ProvenanceRecord;
using nvarchsim::support::Status;
using nvarchsim::support::ToolchainIdentity;
using nvarchsim::test::Failures;
namespace diagnostic_id = nvarchsim::support::diagnostic_id;

namespace {

void check_configure_time_identity(Failures& failures, const std::string& identity_path,
                                   const std::string& requested_compiler) {
  ToolchainIdentity identity;
  const Status read = nvarchsim::support::read_toolchain_identity(identity_path, &identity);
  NVARCHSIM_CHECK_MSG(failures, read.is_ok(), read.detail());
  if (!read.is_ok()) {
    return;
  }

  NVARCHSIM_CHECK(failures, !identity.compiler_identity.empty());
  NVARCHSIM_CHECK(failures, !identity.compiler_version.empty());
  NVARCHSIM_CHECK(failures, !identity.compiler_path.empty());

  if (requested_compiler == "-") {
    std::fprintf(stdout,
                 "provenance: NVARCHSIM_CXX_COMPILER was unset at configure time, so the\n"
                 "provenance: recorded path %s is compared against nothing here\n",
                 identity.compiler_path.c_str());
    return;
  }
  NVARCHSIM_CHECK_MSG(failures, identity.compiler_path == requested_compiler,
                      "the build was asked for " + requested_compiler + " and CMake resolved " +
                          identity.compiler_path);
}

void check_incomplete_is_refused(Failures& failures, const std::string& scratch) {
  ProvenanceRecord record;
  record.machine_role = "development-host";
  record.host_identity = "a machine";
  record.operating_system = "an operating system";
  record.cmake_version = "3.22.1";
  record.build_type = "Release";
  record.recorded_at = "2026-08-10T00:00:00Z";

  const std::string path = scratch + "/incomplete.txt";
  const Status refused = nvarchsim::support::write_provenance_record(path, record);
  NVARCHSIM_CHECK(failures, !refused.is_ok());
  if (!refused.is_ok()) {
    NVARCHSIM_CHECK(failures, std::string(refused.identifier()) ==
                                  std::string(diagnostic_id::kProvenanceIncomplete));
  }

  // Refused means not written, not written with a placeholder.
  ProvenanceRecord read_back;
  NVARCHSIM_CHECK(failures,
                  !nvarchsim::support::read_provenance_record(path, &read_back).is_ok());

  record.toolchain.compiler_identity = "GNU";
  record.toolchain.compiler_version = "11.4.0";
  record.toolchain.compiler_path = "/usr/bin/c++";
  const std::string complete = scratch + "/complete.txt";
  const Status written = nvarchsim::support::write_provenance_record(complete, record);
  NVARCHSIM_CHECK_MSG(failures, written.is_ok(), written.detail());

  ProvenanceRecord round_trip;
  const Status read = nvarchsim::support::read_provenance_record(complete, &round_trip);
  NVARCHSIM_CHECK_MSG(failures, read.is_ok(), read.detail());
  if (read.is_ok()) {
    NVARCHSIM_CHECK(failures, round_trip.machine_role == record.machine_role);
    NVARCHSIM_CHECK(failures, round_trip.recorded_at == record.recorded_at);
    NVARCHSIM_CHECK(failures,
                    round_trip.toolchain.compiler_path == record.toolchain.compiler_path);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::fprintf(stderr,
                 "usage: %s <toolchain-identity.txt> <requested-compiler-or-dash> <scratch-dir>\n",
                 argv[0]);
    return 2;
  }
  const std::string identity_path(argv[1]);
  const std::string requested_compiler(argv[2]);
  const std::string scratch(argv[3]);

  Failures failures;
  check_configure_time_identity(failures, identity_path, requested_compiler);
  check_incomplete_is_refused(failures, scratch);
  return failures.report("provenance");
}
