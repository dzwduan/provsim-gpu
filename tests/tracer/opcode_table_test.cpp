// The base-opcode table's two structural properties, and its named failure.
//
// This is committed because the table is the one part of the tracer that grows
// by hand. Every future plan that meets an opcode this build does not know adds
// a row, and the two ways of adding one wrongly are both silent at run time: an
// entry placed out of alphabetical order makes the binary search miss it, so an
// opcode already in the table reports NVTRC-E-OPCODE-UNMAPPED, and a reused
// base_opcode merges two instructions into one identifier that the timing model
// then dispatches on identically. Neither is visible in a container.
//
// The third check is the failure itself. spec-02 section 4 requires an unmapped
// opcode to be named rather than defaulted, and a later edit that gave the
// lookup a catch-all class would still pass the first two checks.

#include <cstddef>
#include <cstring>
#include <string>
#include <vector>

#include "check.h"
#include "support/diagnostic.h"
#include "tracer/host/opcode_table.h"

namespace {

using nvarchsim::test::Failures;
using nvarchsim::tracer::OpcodeEntry;
using nvarchsim::trace::InstructionClass;

std::string describe(const nvarchsim::support::Status& status) {
  if (status.is_ok()) {
    return "ok";
  }
  return std::string(status.identifier()) + ": " + status.detail();
}

void check_table(Failures& failures) {
  std::size_t count = 0;
  const OpcodeEntry* entries = nvarchsim::tracer::opcode_entries(&count);
  NVARCHSIM_CHECK(failures, entries != nullptr && count > 0);
  if (entries == nullptr || count == 0) {
    return;
  }

  for (std::size_t i = 1; i < count; ++i) {
    NVARCHSIM_CHECK_MSG(failures, std::strcmp(entries[i - 1].text, entries[i].text) < 0,
                        std::string(entries[i - 1].text) + " is not before " + entries[i].text);
  }

  for (std::size_t i = 0; i < count; ++i) {
    NVARCHSIM_CHECK_MSG(failures, entries[i].base_opcode != 0,
                        std::string(entries[i].text) + " has base_opcode zero");
    NVARCHSIM_CHECK_MSG(
        failures,
        static_cast<std::uint8_t>(entries[i].klass) <=
            static_cast<std::uint8_t>(InstructionClass::SpecialFunction),
        std::string(entries[i].text) + " has a class outside the set of spec-01 s.3.3");
    for (std::size_t j = i + 1; j < count; ++j) {
      NVARCHSIM_CHECK_MSG(failures, entries[i].base_opcode != entries[j].base_opcode,
                          std::string(entries[i].text) + " and " + entries[j].text +
                              " share base_opcode " + std::to_string(entries[i].base_opcode));
    }
  }

  // Every entry is reachable through the lookup, which is the property the
  // ordering check exists to protect and the one that actually matters.
  for (std::size_t i = 0; i < count; ++i) {
    const OpcodeEntry* found = nullptr;
    const nvarchsim::support::Status status =
        nvarchsim::tracer::lookup_opcode(entries[i].text, &found);
    NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
    NVARCHSIM_CHECK_MSG(failures, found == &entries[i],
                        std::string(entries[i].text) + " is not what the lookup returns for it");
  }
}

void check_named_failure(Failures& failures) {
  const OpcodeEntry* found = nullptr;
  // Not an sm_89 opcode and not a prefix or a suffix of one, so a lookup that
  // matched loosely would still miss it.
  const nvarchsim::support::Status status =
      nvarchsim::tracer::lookup_opcode("QQNOTANOPCODE", &found);
  NVARCHSIM_CHECK_MSG(
      failures,
      !status.is_ok() && std::string(status.identifier()) ==
                             std::string(nvarchsim::support::diagnostic_id::kOpcodeUnmapped),
      describe(status));
  NVARCHSIM_CHECK(failures, found == nullptr);
  NVARCHSIM_CHECK_MSG(failures,
                      status.detail().find("QQNOTANOPCODE") != std::string::npos,
                      "the failure does not name the opcode: " + status.detail());
}

void check_known_classes(Failures& failures) {
  // Three entries whose class the rest of the tool depends on: LDG decides
  // whether addresses are captured at all, BRA ends a basic block, and IADD3 is
  // the case that must stay FixedLatency for the block partition to be worth
  // anything.
  struct Expectation {
    const char* text;
    InstructionClass klass;
  };
  const Expectation expected[] = {
      {"LDG", InstructionClass::Memory},
      {"BRA", InstructionClass::Branch},
      {"IADD3", InstructionClass::FixedLatency},
      {"HMNMX2", InstructionClass::FixedLatency},
      {"MOVM", InstructionClass::FixedLatency},
      {"UP2UR", InstructionClass::FixedLatency},
      {"FSET", InstructionClass::FixedLatency},
      {"BAR", InstructionClass::Barrier},
      {"MUFU", InstructionClass::SpecialFunction},
  };
  for (std::size_t i = 0; i < sizeof(expected) / sizeof(expected[0]); ++i) {
    const OpcodeEntry* found = nullptr;
    const nvarchsim::support::Status status =
        nvarchsim::tracer::lookup_opcode(expected[i].text, &found);
    NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
    if (status.is_ok()) {
      NVARCHSIM_CHECK_MSG(failures, found->klass == expected[i].klass,
                          std::string(expected[i].text) + " has class " +
                              std::to_string(static_cast<int>(found->klass)));
    }
  }
}

void check_specialized_mufu_opcodes(Failures& failures) {
  const char* full[] = {"MUFU.RCP", "MUFU.RSQ.FTZ", "MUFU.EX2", "MUFU.RCP64H"};
  const std::uint32_t expected[] = {106, 107, 65, 65};
  for (std::size_t i = 0; i < sizeof(expected) / sizeof(expected[0]); ++i) {
    const OpcodeEntry* found = nullptr;
    const nvarchsim::support::Status status =
        nvarchsim::tracer::lookup_opcode("MUFU", full[i], &found);
    NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
    if (status.is_ok()) {
      NVARCHSIM_CHECK(failures, found->base_opcode == expected[i]);
      NVARCHSIM_CHECK(failures, found->klass == InstructionClass::SpecialFunction);
    }
  }
}

void check_specialized_f2f_opcodes(Failures& failures) {
  const char* full[] = {"F2F.F32.F64", "F2F.F64.F32", "F2F.F32.F16"};
  const std::uint32_t expected[] = {108, 109, 24};
  for (std::size_t i = 0; i < sizeof(expected) / sizeof(expected[0]); ++i) {
    const OpcodeEntry* found = nullptr;
    const nvarchsim::support::Status status =
        nvarchsim::tracer::lookup_opcode("F2F", full[i], &found);
    NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
    if (status.is_ok()) {
      NVARCHSIM_CHECK(failures, found->base_opcode == expected[i]);
      NVARCHSIM_CHECK(failures, found->klass == InstructionClass::FixedLatency);
    }
  }
}

void check_specialized_cctl_opcode(Failures& failures) {
  const char* full[] = {"CCTL.IVALL", "CCTL.PF1", "CCTL.C.IVALL"};
  const std::uint32_t expected[] = {
      nvarchsim::trace::kBaseOpcodeCctlIvall, 14, 14};
  const InstructionClass expected_class[] = {
      InstructionClass::FixedLatency, InstructionClass::Memory,
      InstructionClass::Memory};
  for (std::size_t i = 0; i < sizeof(expected) / sizeof(expected[0]); ++i) {
    const OpcodeEntry* found = nullptr;
    const nvarchsim::support::Status status =
        nvarchsim::tracer::lookup_opcode("CCTL", full[i], &found);
    NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
    if (status.is_ok()) {
      NVARCHSIM_CHECK(failures, found->base_opcode == expected[i]);
      NVARCHSIM_CHECK(failures, found->klass == expected_class[i]);
    }
  }
}

void check_deferred_barrier(Failures& failures) {
  const char* full[] = {"BAR.RED.AND.DEFER_BLOCKING",
                        "BAR.SYNC.DEFER_BLOCKING"};
  for (const char* opcode : full) {
    const OpcodeEntry* found = nullptr;
    const nvarchsim::support::Status status =
        nvarchsim::tracer::lookup_opcode(80, "BAR", opcode, &found);
    NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
    if (status.is_ok()) {
      NVARCHSIM_CHECK(
          failures,
          found->base_opcode ==
              nvarchsim::trace::kBaseOpcodeDeferredBarrier);
      NVARCHSIM_CHECK(failures, found->klass == InstructionClass::Barrier);
    }
  }
}

void check_sm120_extension(Failures& failures) {
  std::size_t base_count = 0;
  const OpcodeEntry* base = nvarchsim::tracer::opcode_entries(&base_count);
  std::size_t target_count = 0;
  const OpcodeEntry* target =
      nvarchsim::tracer::target_opcode_entries(120, &target_count);
  NVARCHSIM_CHECK(failures, target != nullptr && target_count == 3);
  for (std::size_t i = 0; i < target_count; ++i) {
    if (i != 0) {
      NVARCHSIM_CHECK(failures,
                      std::strcmp(target[i - 1].text, target[i].text) < 0);
    }
    NVARCHSIM_CHECK(failures, target[i].base_opcode != 0);
    for (std::size_t b = 0; b < base_count; ++b) {
      NVARCHSIM_CHECK_MSG(
          failures, target[i].base_opcode != base[b].base_opcode,
          std::string(target[i].text) + " and " + base[b].text +
              " share base_opcode " + std::to_string(target[i].base_opcode));
    }
    for (std::size_t j = i + 1; j < target_count; ++j) {
      NVARCHSIM_CHECK(failures,
                      target[i].base_opcode != target[j].base_opcode);
    }
  }

  const OpcodeEntry* found = nullptr;
  nvarchsim::support::Status status =
      nvarchsim::tracer::lookup_opcode(120, "LDCU", "LDCU.64", &found);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  if (status.is_ok()) {
    NVARCHSIM_CHECK(failures, found->base_opcode == 110);
    NVARCHSIM_CHECK(failures, found->klass == InstructionClass::FixedLatency);
  }
  found = nullptr;
  status = nvarchsim::tracer::lookup_opcode(89, "LDCU", "LDCU.64", &found);
  NVARCHSIM_CHECK(failures, !status.is_ok());
  NVARCHSIM_CHECK(failures, found == nullptr);

  found = nullptr;
  status = nvarchsim::tracer::lookup_opcode(120, "IADD", "IADD", &found);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  if (status.is_ok()) {
    NVARCHSIM_CHECK(failures, found->base_opcode == 111);
    NVARCHSIM_CHECK(failures, found->klass == InstructionClass::FixedLatency);
  }

  found = nullptr;
  status = nvarchsim::tracer::lookup_opcode(
      120, "UVIMNMX", "UVIMNMX.U32", &found);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  if (status.is_ok()) {
    NVARCHSIM_CHECK(
        failures,
        found->base_opcode == nvarchsim::trace::kBaseOpcodeUvimnmx);
    NVARCHSIM_CHECK(failures, found->klass == InstructionClass::FixedLatency);
  }
  found = nullptr;
  status = nvarchsim::tracer::lookup_opcode(
      89, "UVIMNMX", "UVIMNMX.U32", &found);
  NVARCHSIM_CHECK(failures, !status.is_ok());
  NVARCHSIM_CHECK(failures, found == nullptr);
}

}  // namespace

int main() {
  Failures failures;
  check_table(failures);
  check_named_failure(failures);
  check_known_classes(failures);
  check_specialized_mufu_opcodes(failures);
  check_specialized_f2f_opcodes(failures);
  check_specialized_cctl_opcode(failures);
  check_deferred_barrier(failures);
  check_sm120_extension(failures);
  return failures.report("tracer-opcode-table");
}
