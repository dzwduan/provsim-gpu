#include "tracer/host/opcode_table.h"

#include <algorithm>
#include <cstring>
#include <string>

#include "support/diagnostic.h"
#include "trace/target.h"

namespace nvarchsim {
namespace tracer {

namespace {

using trace::InstructionClass;

// Identifiers start at 1. Zero is left unassigned so that a zero-initialised
// static row does not read as a valid opcode, which is the failure mode
// spec-02 section 4 names when it says an unmapped string must not become a
// zero.
//
// The class column is spec-01 s.3.3's closed set of shapes the timing model
// dispatches on differently, and it is assigned per opcode rather than derived
// from the memory space: LDC and LDS both reach the memory hierarchy and both
// are Memory, while REDUX and MATCH read only registers despite the names and
// are FixedLatency. SpecialFunction is the MUFU family; RCP and RSQ have
// separate stable identifiers because their latency evidence is not shared.
//
// ULDC is FixedLatency and not Memory. It reads the constant bank into a
// uniform register, and its result time is static: with identical post-clock
// consumers, adding one ULDC or one ULDC.64 adds two cycles in all 15
// repetitions on the RTX 4090 (config/sm_core.txt, sm.latency.opcode_93).
//
// Classing it Memory sent it to the sub-core memory queue and to a spec-05
// s.4 row that does not exist, because NVBit reports its space as NONE and
// static_pass.cu writes AccessKind::None and width 0 for that case. As
// FixedLatency it takes the path a c[][] operand already has: the constant
// tag check in the Issue stage, which is what spec-05 s.7's L0 VL cache
// charges and is a miss penalty rather than a latency row.
//
// NANOSLEEP is Barrier and not FixedLatency. It suspends the warp for a
// requested interval, so the shape it presents to an issue model is a wait
// whose release is not a data dependence, which is the shape the other four
// Barrier entries have and none of the FixedLatency ones do.
constexpr OpcodeEntry kEntries[] = {
    {"ATOM", 1, InstructionClass::Memory},
    {"ATOMG", 2, InstructionClass::Memory},
    {"ATOMS", 3, InstructionClass::Memory},
    {"B2R", 4, InstructionClass::FixedLatency},
    {"BAR", 5, InstructionClass::Barrier},
    {"BAR.DEFERRED", 112, InstructionClass::Barrier},
    {"BPT", 6, InstructionClass::Branch},
    {"BRA", 7, InstructionClass::Branch},
    {"BREAK", 8, InstructionClass::Branch},
    {"BREV", 9, InstructionClass::FixedLatency},
    {"BRX", 10, InstructionClass::Branch},
    {"BSSY", 11, InstructionClass::Branch},
    {"BSYNC", 12, InstructionClass::Branch},
    {"CALL", 13, InstructionClass::Branch},
    {"CCTL", 14, InstructionClass::Memory},
    {"CCTL.IVALL", trace::kBaseOpcodeCctlIvall, InstructionClass::FixedLatency},
    {"CS2R", 15, InstructionClass::FixedLatency},
    {"DADD", 16, InstructionClass::FixedLatency},
    {"DEPBAR", 17, InstructionClass::Barrier},
    {"DFMA", 18, InstructionClass::FixedLatency},
    {"DMMA", 19, InstructionClass::FixedLatency},
    {"DMUL", 20, InstructionClass::FixedLatency},
    {"DSETP", 21, InstructionClass::FixedLatency},
    {"ERRBAR", 22, InstructionClass::Barrier},
    {"EXIT", 23, InstructionClass::Branch},
    {"F2F", 24, InstructionClass::FixedLatency},
    {"F2F.F32.F64", 108, InstructionClass::FixedLatency},
    {"F2F.F64.F32", 109, InstructionClass::FixedLatency},
    {"F2FP", 25, InstructionClass::FixedLatency},
    {"F2I", 26, InstructionClass::FixedLatency},
    {"FADD", 27, InstructionClass::FixedLatency},
    {"FCHK", 28, InstructionClass::FixedLatency},
    {"FFMA", 29, InstructionClass::FixedLatency},
    {"FLO", 30, InstructionClass::FixedLatency},
    {"FMNMX", 31, InstructionClass::FixedLatency},
    {"FMUL", 32, InstructionClass::FixedLatency},
    {"FRND", 33, InstructionClass::FixedLatency},
    {"FSEL", 34, InstructionClass::FixedLatency},
    {"FSET", trace::kBaseOpcodeFset, InstructionClass::FixedLatency},
    {"FSETP", 35, InstructionClass::FixedLatency},
    {"HADD2", 36, InstructionClass::FixedLatency},
    {"HFMA2", 37, InstructionClass::FixedLatency},
    {"HMMA", 38, InstructionClass::FixedLatency},
    {"HMNMX2", 113, InstructionClass::FixedLatency},
    {"HMUL2", 39, InstructionClass::FixedLatency},
    {"HSET2", 40, InstructionClass::FixedLatency},
    {"HSETP2", 41, InstructionClass::FixedLatency},
    {"I2F", 42, InstructionClass::FixedLatency},
    {"I2FP", 43, InstructionClass::FixedLatency},
    {"IABS", 44, InstructionClass::FixedLatency},
    {"IADD3", 45, InstructionClass::FixedLatency},
    {"IDP", 46, InstructionClass::FixedLatency},
    {"IMAD", 47, InstructionClass::FixedLatency},
    {"IMMA", 48, InstructionClass::FixedLatency},
    {"IMNMX", 49, InstructionClass::FixedLatency},
    {"ISETP", 50, InstructionClass::FixedLatency},
    {"LD", 51, InstructionClass::Memory},
    {"LDC", 52, InstructionClass::Memory},
    {"LDG", 53, InstructionClass::Memory},
    {"LDGDEPBAR", 54, InstructionClass::Barrier},
    {"LDGSTS", 55, InstructionClass::Memory},
    {"LDL", 56, InstructionClass::Memory},
    {"LDS", 57, InstructionClass::Memory},
    {"LDSM", 58, InstructionClass::Memory},
    {"LEA", 59, InstructionClass::FixedLatency},
    {"LEPC", 60, InstructionClass::FixedLatency},
    {"LOP3", 61, InstructionClass::FixedLatency},
    {"MATCH", 62, InstructionClass::FixedLatency},
    {"MEMBAR", 63, InstructionClass::Barrier},
    {"MOV", 64, InstructionClass::FixedLatency},
    {"MOVM", trace::kBaseOpcodeMovm, InstructionClass::FixedLatency},
    {"MUFU", 65, InstructionClass::SpecialFunction},
    {"MUFU.RCP", 106, InstructionClass::SpecialFunction},
    {"MUFU.RSQ", 107, InstructionClass::SpecialFunction},
    {"NANOSLEEP", 66, InstructionClass::Barrier},
    {"NOP", 67, InstructionClass::FixedLatency},
    {"P2R", 68, InstructionClass::FixedLatency},
    {"PLOP3", 69, InstructionClass::FixedLatency},
    {"POPC", 70, InstructionClass::FixedLatency},
    {"PRMT", 71, InstructionClass::FixedLatency},
    {"QMMA", 72, InstructionClass::FixedLatency},
    {"QSPC", 73, InstructionClass::FixedLatency},
    {"R2P", 74, InstructionClass::FixedLatency},
    {"R2UR", 75, InstructionClass::FixedLatency},
    {"RED", 76, InstructionClass::Memory},
    {"REDUX", 77, InstructionClass::FixedLatency},
    {"RET", 78, InstructionClass::Branch},
    {"S2R", 79, InstructionClass::FixedLatency},
    {"S2UR", 80, InstructionClass::FixedLatency},
    {"SEL", 81, InstructionClass::FixedLatency},
    {"SGXT", 82, InstructionClass::FixedLatency},
    {"SHF", 83, InstructionClass::FixedLatency},
    {"SHFL", 84, InstructionClass::FixedLatency},
    {"ST", 85, InstructionClass::Memory},
    {"STG", 86, InstructionClass::Memory},
    {"STL", 87, InstructionClass::Memory},
    {"STS", 88, InstructionClass::Memory},
    {"UFLO", 89, InstructionClass::FixedLatency},
    {"UIADD3", 90, InstructionClass::FixedLatency},
    {"UIMAD", 91, InstructionClass::FixedLatency},
    {"UISETP", 92, InstructionClass::FixedLatency},
    {"ULDC", 93, InstructionClass::FixedLatency},
    {"ULEA", 94, InstructionClass::FixedLatency},
    {"ULOP3", 95, InstructionClass::FixedLatency},
    {"UMOV", 96, InstructionClass::FixedLatency},
    {"UP2UR", trace::kBaseOpcodeUp2ur, InstructionClass::FixedLatency},
    {"UPLOP3", 97, InstructionClass::FixedLatency},
    {"UPOPC", 98, InstructionClass::FixedLatency},
    {"UPRMT", 99, InstructionClass::FixedLatency},
    {"USEL", 100, InstructionClass::FixedLatency},
    {"USHF", 101, InstructionClass::FixedLatency},
    {"VOTE", 102, InstructionClass::FixedLatency},
    {"VOTEU", 103, InstructionClass::FixedLatency},
    {"WARPSYNC", 104, InstructionClass::Branch},
    {"YIELD", 105, InstructionClass::Branch},
};

constexpr std::size_t kEntryCount = sizeof(kEntries) / sizeof(kEntries[0]);

// Blackwell-specific spellings keep distinct identifiers even when they feed a
// common semantic class. This prevents an Ada-measured opcode override from
// silently timing a different instruction on sm_120. The retained RTX 5090
// BERT SASS named by docs/validation/sm120-bringup-rtx5090.md contains both
// IADD/IADD.64 and LDCU.64 rows.
constexpr OpcodeEntry kSm120Entries[] = {
    {"IADD", 111, InstructionClass::FixedLatency},
    {"LDCU", 110, InstructionClass::FixedLatency},
    {"UVIMNMX", trace::kBaseOpcodeUvimnmx, InstructionClass::FixedLatency},
};

bool entry_precedes(const OpcodeEntry& entry, const char* text) {
  return std::strcmp(entry.text, text) < 0;
}

bool is_opcode_component(const char* full, const char* component) {
  if (full == nullptr) {
    return false;
  }
  const std::size_t length = std::strlen(component);
  return std::strncmp(full, component, length) == 0 &&
         (full[length] == '\0' || full[length] == '.');
}

}  // namespace

const OpcodeEntry* opcode_entries(std::size_t* count) {
  if (count != nullptr) {
    *count = kEntryCount;
  }
  return kEntries;
}

const OpcodeEntry* target_opcode_entries(std::uint32_t sm_version,
                                         std::size_t* count) {
  if (count != nullptr) *count = 0;
  const trace::TraceTargetDescriptor* target =
      trace::trace_target_by_sm_version(sm_version);
  if (target == nullptr) return nullptr;
  if (target->target_id == trace::kTargetSm120) {
    if (count != nullptr) {
      *count = sizeof(kSm120Entries) / sizeof(kSm120Entries[0]);
    }
    return kSm120Entries;
  }
  return nullptr;
}

support::Status lookup_opcode(const char* short_opcode, const OpcodeEntry** out) {
  if (short_opcode == nullptr) {
    return support::Status::error(support::diagnostic_id::kOpcodeUnmapped,
                                  "a null opcode string cannot be mapped");
  }
  const OpcodeEntry* at =
      std::lower_bound(kEntries, kEntries + kEntryCount, short_opcode, entry_precedes);
  if (at == kEntries + kEntryCount || std::strcmp(at->text, short_opcode) != 0) {
    return support::Status::error(
        support::diagnostic_id::kOpcodeUnmapped,
        "opcode \"" + std::string(short_opcode) +
            "\" is not in the base-opcode table; spec-02 s.4 requires a named failure here rather "
            "than a zero, because a catch-all would trace a new instruction as something else");
  }
  if (out != nullptr) {
    *out = at;
  }
  return support::Status::ok();
}

support::Status lookup_opcode(const char* short_opcode, const char* full_opcode,
                              const OpcodeEntry** out) {
  if (short_opcode != nullptr && std::strcmp(short_opcode, "CCTL") == 0 &&
      is_opcode_component(full_opcode, "CCTL.IVALL")) {
    return lookup_opcode("CCTL.IVALL", out);
  }
  if (short_opcode != nullptr && std::strcmp(short_opcode, "F2F") == 0) {
    if (is_opcode_component(full_opcode, "F2F.F32.F64")) {
      return lookup_opcode("F2F.F32.F64", out);
    }
    if (is_opcode_component(full_opcode, "F2F.F64.F32")) {
      return lookup_opcode("F2F.F64.F32", out);
    }
  }
  if (short_opcode != nullptr && std::strcmp(short_opcode, "MUFU") == 0) {
    if (is_opcode_component(full_opcode, "MUFU.RCP")) {
      return lookup_opcode("MUFU.RCP", out);
    }
    if (is_opcode_component(full_opcode, "MUFU.RSQ")) {
      return lookup_opcode("MUFU.RSQ", out);
    }
  }
  return lookup_opcode(short_opcode, out);
}

support::Status lookup_opcode(std::uint32_t sm_version,
                              const char* short_opcode,
                              const char* full_opcode,
                              const OpcodeEntry** out) {
  const trace::TraceTargetDescriptor* target =
      trace::trace_target_by_sm_version(sm_version);
  if (target == nullptr) {
    return support::Status::error(
        support::diagnostic_id::kDecoderUnavailable,
        "sm_" + std::to_string(sm_version) +
            " has no opcode table");
  }
  if (short_opcode != nullptr && std::strcmp(short_opcode, "BAR") == 0 &&
      full_opcode != nullptr &&
      (std::strstr(full_opcode, ".DEFER_BLOCKING") != nullptr ||
       std::strstr(full_opcode, ".RED") != nullptr)) {
    return lookup_opcode("BAR.DEFERRED", out);
  }
  std::size_t target_count = 0;
  const OpcodeEntry* target_entries =
      target_opcode_entries(target->sm_version, &target_count);
  if (short_opcode != nullptr) {
    for (std::size_t i = 0; i < target_count; ++i) {
      if (std::strcmp(target_entries[i].text, short_opcode) == 0) {
        if (out != nullptr) *out = &target_entries[i];
        return support::Status::ok();
      }
    }
  }
  return lookup_opcode(short_opcode, full_opcode, out);
}

}  // namespace tracer
}  // namespace nvarchsim
