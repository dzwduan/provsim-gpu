#include "support/diagnostic.h"

#include <algorithm>

namespace nvarchsim {
namespace support {

Diagnostic::Diagnostic() : identifier_(nullptr), subsystem_(nullptr), summary_(nullptr) {}

Diagnostic::Diagnostic(const char* identifier, const char* subsystem, const char* summary)
    : identifier_(identifier), subsystem_(subsystem), summary_(summary) {}

const char* Diagnostic::identifier() const { return identifier_; }
const char* Diagnostic::subsystem() const { return subsystem_; }
const char* Diagnostic::summary() const { return summary_; }

namespace {

bool entry_precedes(const Diagnostic& entry, const std::string& identifier) {
  return std::string(entry.identifier()) < identifier;
}

}  // namespace

Status DiagnosticRegistry::add(const Diagnostic& entry) {
  if (entry.identifier() == nullptr || entry.subsystem() == nullptr ||
      entry.summary() == nullptr) {
    return Status::error(diagnostic_id::kDiagnosticUnknown,
                         "a diagnostic with a null identifier, subsystem or summary cannot be "
                         "registered");
  }
  const std::string identifier(entry.identifier());
  std::vector<Diagnostic>::iterator at =
      std::lower_bound(entries_.begin(), entries_.end(), identifier, entry_precedes);
  if (at != entries_.end() && std::string(at->identifier()) == identifier) {
    return Status::error(diagnostic_id::kDiagnosticDuplicate,
                         "diagnostic " + identifier + " is already registered under subsystem " +
                             at->subsystem() + "; two conditions sharing one identifier make a "
                             "report naming it ambiguous");
  }
  entries_.insert(at, entry);
  return Status::ok();
}

Status DiagnosticRegistry::find(const std::string& identifier, Diagnostic* out) const {
  std::vector<Diagnostic>::const_iterator at =
      std::lower_bound(entries_.begin(), entries_.end(), identifier, entry_precedes);
  if (at == entries_.end() || std::string(at->identifier()) != identifier) {
    return Status::error(diagnostic_id::kDiagnosticUnknown,
                         "diagnostic " + identifier + " is not registered");
  }
  if (out != nullptr) {
    *out = *at;
  }
  return Status::ok();
}

std::vector<std::string> DiagnosticRegistry::identifiers() const {
  std::vector<std::string> result;
  result.reserve(entries_.size());
  for (std::vector<Diagnostic>::const_iterator it = entries_.begin(); it != entries_.end(); ++it) {
    result.push_back(it->identifier());
  }
  return result;
}

std::vector<std::string> DiagnosticRegistry::subsystems() const {
  std::vector<std::string> result;
  for (std::vector<Diagnostic>::const_iterator it = entries_.begin(); it != entries_.end(); ++it) {
    result.push_back(it->subsystem());
  }
  std::sort(result.begin(), result.end());
  result.erase(std::unique(result.begin(), result.end()), result.end());
  return result;
}

std::vector<std::string> DiagnosticRegistry::identifiers_in(const std::string& subsystem) const {
  std::vector<std::string> result;
  for (std::vector<Diagnostic>::const_iterator it = entries_.begin(); it != entries_.end(); ++it) {
    if (subsystem == it->subsystem()) {
      result.push_back(it->identifier());
    }
  }
  return result;
}

std::size_t DiagnosticRegistry::size() const { return entries_.size(); }

DiagnosticRegistry project_diagnostics() {
  DiagnosticRegistry registry;
  const Diagnostic entries[] = {
      // This layer.
      Diagnostic(diagnostic_id::kConfigKeyMissing, diagnostic_subsystem::kSupport,
                 "a configuration key was read and the composed tree does not define it"),
      Diagnostic(diagnostic_id::kConfigTypeMismatch, diagnostic_subsystem::kSupport,
                 "a configuration value is not of the type the reading code asked for"),
      Diagnostic(diagnostic_id::kConfigDuplicateKey, diagnostic_subsystem::kSupport,
                 "one key is defined in two of the composed files, or twice in one"),
      Diagnostic(diagnostic_id::kConfigSyntax, diagnostic_subsystem::kSupport,
                 "a configuration line is not a dotted key, an equals sign and a value"),
      Diagnostic(diagnostic_id::kFileUnreadable, diagnostic_subsystem::kSupport,
                 "a file this layer was asked to read could not be opened"),
      Diagnostic(diagnostic_id::kFileUnwritable, diagnostic_subsystem::kSupport,
                 "a file this layer was asked to write could not be opened"),
      Diagnostic(diagnostic_id::kDiagnosticDuplicate, diagnostic_subsystem::kSupport,
                 "an identifier was registered twice"),
      Diagnostic(diagnostic_id::kDiagnosticUnknown, diagnostic_subsystem::kSupport,
                 "an identifier that was never registered was looked up"),
      Diagnostic(diagnostic_id::kProvenanceIncomplete, diagnostic_subsystem::kSupport,
                 "a build record does not name the compiler that produced it"),
      Diagnostic(diagnostic_id::kProvenanceTagMissing, diagnostic_subsystem::kSupport,
                 "a parameter has no provenance tag, and a missing tag is a load error rather "
                 "than a default"),
      Diagnostic(diagnostic_id::kProvenanceTagUnknown, diagnostic_subsystem::kSupport,
                 "a provenance tag names something outside the closed set of spec-07 section 3"),
      Diagnostic(diagnostic_id::kProvenanceBoundConflict, diagnostic_subsystem::kSupport,
                 "a sass-derived value was quoted with a bound, and that tag carries none"),
      Diagnostic(diagnostic_id::kProvenanceUntaggedParameter, diagnostic_subsystem::kSupport,
                 "the census of a composed configuration found a hardware parameter with no "
                 "tag of its own or of a parent row"),

      // The twelve of spec-01 section 5.
      Diagnostic(diagnostic_id::kBadMagic, diagnostic_subsystem::kTrace,
                 "header magic is not the container's"),
      Diagnostic(diagnostic_id::kUnsupportedVersion, diagnostic_subsystem::kTrace,
                 "schema_version is not one this reader implements"),
      Diagnostic(diagnostic_id::kTargetMismatch, diagnostic_subsystem::kTrace,
                 "target_id is not the target this reader decodes"),
      Diagnostic(diagnostic_id::kIntegrity, diagnostic_subsystem::kTrace,
                 "section geometry, framing, counts or cross-table references disagree "
                 "with the file"),
      Diagnostic(diagnostic_id::kLimitExceeded, diagnostic_subsystem::kTrace,
                 "a reader-configured bound was exceeded"),
      Diagnostic(diagnostic_id::kUnknownRecord, diagnostic_subsystem::kTrace,
                 "a dynamic record type this reader does not implement"),
      Diagnostic(diagnostic_id::kReservedValue, diagnostic_subsystem::kTrace,
                 "a field holds a value its definition assigns no meaning to"),
      Diagnostic(diagnostic_id::kRangeBarrier, diagnostic_subsystem::kTrace,
                 "a barrier index is 8 or above"),
      Diagnostic(diagnostic_id::kRangeStall, diagnostic_subsystem::kTrace,
                 "stall_count is 16 or above"),
      Diagnostic(diagnostic_id::kRangeWait, diagnostic_subsystem::kTrace,
                 "wait_mask has bit 6 or bit 7 set"),
      Diagnostic(diagnostic_id::kRangeLane, diagnostic_subsystem::kTrace,
                 "a lane mask, lane index or per-lane sequence is out of range or not ascending"),
      Diagnostic(diagnostic_id::kRawDecodeMismatch, diagnostic_subsystem::kTrace,
                 "re-encoding the stored control fields does not reproduce the raw word"),

      // Two trace-layer identifiers that are not among the twelve.
      Diagnostic(diagnostic_id::kDecoderUnavailable, diagnostic_subsystem::kTrace,
                 "this build has no control extractor for the container's target"),
      Diagnostic(diagnostic_id::kAccessModeUnavailable, diagnostic_subsystem::kTrace,
                 "indexed replay was requested from a reader that answers false to "
                 "supports_warp_access"),

      // Two more that state something about the producer.
      Diagnostic(diagnostic_id::kOpcodeUnmapped, diagnostic_subsystem::kTrace,
                 "the opcode mapping table has no entry for this instruction's opcode string"),
      Diagnostic(diagnostic_id::kBlockInvariant, diagnostic_subsystem::kTrace,
                 "a basic block was entered with an active mask that its instructions do not "
                 "share, so the block is not the unit the reconstruction assumes"),

      // The simulator side.
      Diagnostic(diagnostic_id::kTraceSupplyExhausted, diagnostic_subsystem::kSimulator,
                 "the bounded per-warp queue set reached its total event budget"),
      Diagnostic(diagnostic_id::kSpinloopUnreleased, diagnostic_subsystem::kSimulator,
                 "a spinloop's exit condition was never satisfied by the simulated memory "
                 "hierarchy"),
      Diagnostic(diagnostic_id::kReleaseMapFull, diagnostic_subsystem::kSimulator,
                 "the release visibility map reached its configured bound"),

      // The simulator's four preconditions, spec-03 section 3.
      Diagnostic(diagnostic_id::kScheduleInPast, diagnostic_subsystem::kSimulator,
                 "an event was scheduled at a cycle the engine has already passed"),
      Diagnostic(diagnostic_id::kFactoryNameUnknown, diagnostic_subsystem::kSimulator,
                 "a configuration names an implementation no factory is registered under"),
      Diagnostic(diagnostic_id::kFactoryNameDuplicate, diagnostic_subsystem::kSimulator,
                 "two factories were registered under one name"),
      Diagnostic(diagnostic_id::kChannelBandwidthZero, diagnostic_subsystem::kSimulator,
                 "a channel was constructed with a bandwidth of zero bytes per cycle"),
      Diagnostic(diagnostic_id::kLifecycle, diagnostic_subsystem::kSimulator,
                 "a replay component was used outside its permitted lifecycle state"),
      // The memory hierarchy's two.
      Diagnostic(diagnostic_id::kFidelityUnavailable, diagnostic_subsystem::kSimulator,
                 "a registered fidelity name was selected whose implementation belongs to a "
                 "later stage"),
      Diagnostic(diagnostic_id::kAccessMalformed, diagnostic_subsystem::kSimulator,
                 "a memory access was submitted that cannot be coalesced: no space, no kind, a "
                 "lane count past a warp, a null lane array with a non-zero count, or a width "
                 "the latency table has no granularity for"),
      Diagnostic(diagnostic_id::kParameterDomain, diagnostic_subsystem::kSimulator,
                 "a configured value parsed correctly and lies outside the domain the model "
                 "accepts"),
      Diagnostic(diagnostic_id::kCtaNotAdmitted, diagnostic_subsystem::kSimulator,
                 "a CTA the trace launches was refused a slot for a reason no later cycle "
                 "changes: more shared memory than the block maximum, or more warps than the "
                 "SM has slots for"),
      Diagnostic(diagnostic_id::kMultiLaunchUnserved, diagnostic_subsystem::kSimulator,
                 "the indexed replay path opens one launch and this container holds more than "
                 "one, so the rows of the later launches have no launch to be delivered in"),

      // The validation harness, spec-07 sections 2 and 3. That section's
      // provenance rules are registered with the support layer above, because
      // the vocabulary they enforce is L0's.
      Diagnostic(diagnostic_id::kRegionNotDelimited, diagnostic_subsystem::kSimulator,
                 "the measured region cannot be delimited in the stored SASS: the architecture, "
                 "the function, or exactly two clock reads inside it are missing"),
      Diagnostic(diagnostic_id::kRegionInstructionsChanged, diagnostic_subsystem::kSimulator,
                 "the instruction count of the measured region differs from the count the row "
                 "manifest records"),
      Diagnostic(diagnostic_id::kResidencyViolation, diagnostic_subsystem::kSimulator,
                 "the co-residency observed inside the kernel contradicts what the row declares: "
                 "a second CTA on a row that requires one, or one CTA on a row that declares the "
                 "spin-wait exception"),
      Diagnostic(diagnostic_id::kClockUnstable, diagnostic_subsystem::kSimulator,
                 "too few repetitions survived the recorded clock tolerance for the point to "
                 "report a value"),
      Diagnostic(diagnostic_id::kDeviceApiFailed, diagnostic_subsystem::kSimulator,
                 "a CUDA API call the harness made returned an error, so the run produced no "
                 "measurement to accept or refuse"),
  };

  for (std::size_t i = 0; i < sizeof(entries) / sizeof(entries[0]); ++i) {
    const Status added = registry.add(entries[i]);
    if (!added.is_ok()) {
      // Two entries in the table above share an identifier. There is no runtime
      // recovery from that and no caller who could act on it, so the registry
      // is returned in the state the collision left it and the enumeration a
      // caller reads will be short by one, which is what the closed-set check
      // observes.
      return registry;
    }
  }
  return registry;
}

}  // namespace support
}  // namespace nvarchsim
