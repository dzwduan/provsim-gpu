#ifndef NVARCHSIM_SUPPORT_PROVENANCE_H
#define NVARCHSIM_SUPPORT_PROVENANCE_H

#include <string>

#include "support/status.h"
#include "support/toolchain.h"

namespace nvarchsim {
namespace support {

// What CMake observed about the compiler it resolved, written at configure time
// by cmake/toolchain-identity.cmake. It is read from that file rather than from
// the environment because the environment states a request and this states the
// outcome, and the whole value of the record is that the two can be compared.
struct ToolchainIdentity {
  std::string compiler_identity;
  std::string compiler_version;
  std::string compiler_path;
};

// One build, on one machine. scripts/build-and-test.sh writes the observed
// record into the build directory after its selected test lane finishes.
struct ProvenanceRecord {
  std::string machine_role;
  std::string host_identity;
  std::string operating_system;
  ToolchainIdentity toolchain;
  std::string cmake_version;
  std::string build_type;
  std::string recorded_at;
};

// Both files are the same shape -- "field: value", # to end of line -- so both
// are read by the same parser and a field this project adds to one is spelled
// the same way in the other.
Status read_toolchain_identity(const std::string& path, ToolchainIdentity* out);
Status read_provenance_record(const std::string& path, ProvenanceRecord* out);

// A record whose compiler fields are empty is refused rather than written with
// a placeholder. A record that cannot name the compiler that produced it is not
// evidence about anything, and "unknown" in a checked-in file reads like an
// observation.
//
// The recorder holds nothing between calls. L0 is visible to every layer, so a
// recorder with state would be global simulation state by construction.
Status write_provenance_record(const std::string& path, const ProvenanceRecord& record);

}  // namespace support
}  // namespace nvarchsim

#endif  // NVARCHSIM_SUPPORT_PROVENANCE_H
