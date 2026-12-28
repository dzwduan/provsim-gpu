#include "support/provenance.h"

#include <fstream>
#include <sstream>
#include <vector>

#include "support/diagnostic.h"

namespace nvarchsim {
namespace support {

namespace {

std::string trim(const std::string& text) {
  std::string::size_type first = 0;
  while (first < text.size() && (text[first] == ' ' || text[first] == '\t' || text[first] == '\r')) {
    ++first;
  }
  std::string::size_type last = text.size();
  while (last > first &&
         (text[last - 1] == ' ' || text[last - 1] == '\t' || text[last - 1] == '\r')) {
    --last;
  }
  return text.substr(first, last - first);
}

struct Field {
  std::string name;
  std::string value;
};

// Both files are "field: value", # to end of line. The split is on the first
// colon only, because recorded-at carries colons of its own.
//
// Fields the caller does not ask for are carried through untouched rather than
// rejected: build-and-test.sh records configure-status and build-status for a
// reader, and a parser that refused what it does not interpret would couple
// every field the lane adds to a rebuild of this layer.
Status read_fields(const std::string& path, std::vector<Field>* out) {
  std::ifstream file(path.c_str());
  if (!file.is_open()) {
    return Status::error(diagnostic_id::kFileUnreadable, "cannot open " + path);
  }
  std::string line;
  while (std::getline(file, line)) {
    const std::string::size_type comment = line.find('#');
    const std::string body = trim(comment == std::string::npos ? line : line.substr(0, comment));
    if (body.empty()) {
      continue;
    }
    const std::string::size_type colon = body.find(':');
    if (colon == std::string::npos) {
      continue;
    }
    Field field;
    field.name = trim(body.substr(0, colon));
    field.value = trim(body.substr(colon + 1));
    out->push_back(field);
  }
  if (file.bad()) {
    return Status::error(diagnostic_id::kFileUnreadable, "read of " + path + " failed");
  }
  return Status::ok();
}

// A field that is present and empty is the same absence as a field that is not
// there: "compiler-identity:" names nothing.
bool find_field(const std::vector<Field>& fields, const std::string& name, std::string* out) {
  for (std::vector<Field>::const_iterator it = fields.begin(); it != fields.end(); ++it) {
    if (it->name == name && !it->value.empty()) {
      *out = it->value;
      return true;
    }
  }
  return false;
}

Status require_field(const std::vector<Field>& fields, const std::string& name,
                     const std::string& path, std::string* out) {
  if (!find_field(fields, name, out)) {
    return Status::error(diagnostic_id::kProvenanceIncomplete,
                         path + " states no " + name);
  }
  return Status::ok();
}

}  // namespace

Status read_toolchain_identity(const std::string& path, ToolchainIdentity* out) {
  std::vector<Field> fields;
  const Status read = read_fields(path, &fields);
  if (!read.is_ok()) {
    return read;
  }

  ToolchainIdentity identity;
  Status field = require_field(fields, "compiler-identity", path, &identity.compiler_identity);
  if (!field.is_ok()) {
    return field;
  }
  field = require_field(fields, "compiler-version", path, &identity.compiler_version);
  if (!field.is_ok()) {
    return field;
  }
  field = require_field(fields, "compiler-path", path, &identity.compiler_path);
  if (!field.is_ok()) {
    return field;
  }

  if (out != nullptr) {
    *out = identity;
  }
  return Status::ok();
}

Status read_provenance_record(const std::string& path, ProvenanceRecord* out) {
  std::vector<Field> fields;
  const Status read = read_fields(path, &fields);
  if (!read.is_ok()) {
    return read;
  }

  ProvenanceRecord record;
  const char* const required[] = {"machine-role",      "host-identity",     "operating-system",
                                  "compiler-identity", "compiler-version",  "compiler-path",
                                  "cmake-version",     "build-type",        "recorded-at"};
  std::string* const destination[] = {
      &record.machine_role,       &record.host_identity,       &record.operating_system,
      &record.toolchain.compiler_identity, &record.toolchain.compiler_version,
      &record.toolchain.compiler_path,     &record.cmake_version,
      &record.build_type,         &record.recorded_at};
  for (std::size_t i = 0; i < sizeof(required) / sizeof(required[0]); ++i) {
    const Status field = require_field(fields, required[i], path, destination[i]);
    if (!field.is_ok()) {
      return field;
    }
  }

  if (out != nullptr) {
    *out = record;
  }
  return Status::ok();
}

Status write_provenance_record(const std::string& path, const ProvenanceRecord& record) {
  if (record.toolchain.compiler_identity.empty() || record.toolchain.compiler_version.empty() ||
      record.toolchain.compiler_path.empty()) {
    return Status::error(diagnostic_id::kProvenanceIncomplete,
                         "refusing to write " + path +
                             ": a record that cannot name the compiler that produced it is not "
                             "evidence, and a placeholder in a checked-in file reads like an "
                             "observation");
  }
  if (record.machine_role.empty() || record.host_identity.empty()) {
    return Status::error(diagnostic_id::kProvenanceIncomplete,
                         "refusing to write " + path + ": the record names no machine");
  }

  std::ostringstream body;
  body << "machine-role: " << record.machine_role << "\n"
       << "host-identity: " << record.host_identity << "\n"
       << "operating-system: " << record.operating_system << "\n"
       << "compiler-identity: " << record.toolchain.compiler_identity << "\n"
       << "compiler-version: " << record.toolchain.compiler_version << "\n"
       << "compiler-path: " << record.toolchain.compiler_path << "\n"
       << "cmake-version: " << record.cmake_version << "\n"
       << "build-type: " << record.build_type << "\n"
       << "recorded-at: " << record.recorded_at << "\n";

  std::ofstream file(path.c_str(), std::ios::out | std::ios::trunc);
  if (!file.is_open()) {
    return Status::error(diagnostic_id::kFileUnwritable, "cannot open " + path + " for writing");
  }
  file << body.str();
  file.flush();
  if (!file.good()) {
    return Status::error(diagnostic_id::kFileUnwritable, "write of " + path + " failed");
  }
  return Status::ok();
}

}  // namespace support
}  // namespace nvarchsim
