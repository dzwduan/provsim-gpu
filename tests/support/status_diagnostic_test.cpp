// Subject: status values and diagnostic registry behavior.

#include <algorithm>
#include <string>
#include <vector>

#include "check.h"
#include "support/diagnostic.h"
#include "support/status.h"

using nvarchsim::support::Diagnostic;
using nvarchsim::support::DiagnosticRegistry;
using nvarchsim::support::Status;
using nvarchsim::test::Failures;
namespace diagnostic_id = nvarchsim::support::diagnostic_id;
namespace diagnostic_subsystem = nvarchsim::support::diagnostic_subsystem;

namespace {

void check_status(Failures& failures) {
  const Status ok = Status::ok();
  NVARCHSIM_CHECK(failures, ok.is_ok());
  NVARCHSIM_CHECK(failures, ok.identifier() == nullptr);
  NVARCHSIM_CHECK(failures, ok.detail().empty());

  const Status error = Status::error(diagnostic_id::kConfigKeyMissing, "memory.l1.line_bytes");
  NVARCHSIM_CHECK(failures, !error.is_ok());
  NVARCHSIM_CHECK(failures, error.identifier() != nullptr);
  NVARCHSIM_CHECK(failures,
                  std::string(error.identifier()) == std::string("NVSUP-E-CONFIG-KEY-MISSING"));
  NVARCHSIM_CHECK(failures, error.detail() == "memory.l1.line_bytes");
}

void check_registry(Failures& failures) {
  const DiagnosticRegistry registry = nvarchsim::support::project_diagnostics();

  // What the registry enumerates must be findable, sorted, and partitioned by
  // subsystem. Production diagnostics are exercised at their call sites.
  const std::vector<std::string> all = registry.identifiers();
  NVARCHSIM_CHECK(failures, all.size() == registry.size());
  for (std::size_t i = 0; i < all.size(); ++i) {
    Diagnostic found;
    NVARCHSIM_CHECK_MSG(failures, registry.find(all[i], &found).is_ok(),
                        all[i] + " is enumerated and not findable");
    NVARCHSIM_CHECK(failures, found.summary() != nullptr && found.summary()[0] != '\0');
  }
  NVARCHSIM_CHECK(failures, std::is_sorted(all.begin(), all.end()));

  const std::vector<std::string> subsystems = registry.subsystems();
  std::size_t total = 0;
  for (std::size_t i = 0; i < subsystems.size(); ++i) {
    total += registry.identifiers_in(subsystems[i]).size();
  }
  NVARCHSIM_CHECK(failures, total == registry.size());
  NVARCHSIM_CHECK(failures, !registry.identifiers_in(diagnostic_subsystem::kTrace).empty());
  NVARCHSIM_CHECK(failures, registry.identifiers_in("no-such-subsystem").empty());
}

void check_registry_refuses(Failures& failures) {
  DiagnosticRegistry registry;
  const Diagnostic entry(diagnostic_id::kConfigSyntax, diagnostic_subsystem::kSupport,
                         "a configuration line is not a key, an equals sign and a value");
  NVARCHSIM_CHECK(failures, registry.add(entry).is_ok());

  const Status again = registry.add(entry);
  NVARCHSIM_CHECK(failures, !again.is_ok());
  if (!again.is_ok()) {
    NVARCHSIM_CHECK(failures, std::string(again.identifier()) ==
                                  std::string(diagnostic_id::kDiagnosticDuplicate));
    NVARCHSIM_CHECK_MSG(failures,
                        again.detail().find(diagnostic_id::kConfigSyntax) != std::string::npos,
                        "the report does not name the identifier that collided: " +
                            again.detail());
  }
  NVARCHSIM_CHECK(failures, registry.size() == 1);

  const Status unknown = registry.find("NVSUP-E-NEVER-REGISTERED", nullptr);
  NVARCHSIM_CHECK(failures, !unknown.is_ok());
  if (!unknown.is_ok()) {
    NVARCHSIM_CHECK(failures, std::string(unknown.identifier()) ==
                                  std::string(diagnostic_id::kDiagnosticUnknown));
    NVARCHSIM_CHECK(failures,
                    unknown.detail().find("NVSUP-E-NEVER-REGISTERED") != std::string::npos);
  }
  NVARCHSIM_CHECK(failures, registry.size() == 1);
}

}  // namespace

int main() {
  Failures failures;
  check_status(failures);
  check_registry(failures);
  check_registry_refuses(failures);
  return failures.report("status and diagnostic");
}
