#ifndef NVARCHSIM_SUPPORT_DIAGNOSTIC_H
#define NVARCHSIM_SUPPORT_DIAGNOSTIC_H

#include <cstddef>
#include <string>
#include <vector>

#include "support/status.h"
#include "support/toolchain.h"

namespace nvarchsim {
namespace support {

// A diagnostic identifier is a stable string. It is a string and not an
// enumerator because it appears in files, in test expectations and in reports
// written by other tools, and a renumbered enumerator changes none of those
// while an identifier that changes is visible everywhere at once.
//
// The set is closed per subsystem: the prefix names the subsystem that owns the
// rejection, and the subsystem's own spec enumerates it. NVTRC is the trace
// container, NVSIM the simulator, NVSUP this layer.
namespace diagnostic_id {

// This layer. A caller reading a configuration or a record gets one of these.
inline constexpr const char* kConfigKeyMissing = "NVSUP-E-CONFIG-KEY-MISSING";
inline constexpr const char* kConfigTypeMismatch = "NVSUP-E-CONFIG-TYPE-MISMATCH";
inline constexpr const char* kConfigDuplicateKey = "NVSUP-E-CONFIG-DUPLICATE-KEY";
inline constexpr const char* kConfigSyntax = "NVSUP-E-CONFIG-SYNTAX";
inline constexpr const char* kFileUnreadable = "NVSUP-E-FILE-UNREADABLE";
inline constexpr const char* kFileUnwritable = "NVSUP-E-FILE-UNWRITABLE";
inline constexpr const char* kDiagnosticDuplicate = "NVSUP-E-DIAGNOSTIC-DUPLICATE";
inline constexpr const char* kDiagnosticUnknown = "NVSUP-E-DIAGNOSTIC-UNKNOWN";
inline constexpr const char* kProvenanceIncomplete = "NVSUP-E-PROVENANCE-INCOMPLETE";

// The parameter-provenance rules of spec-07 section 3, which support/
// parameter_provenance.h enforces. They carry this layer's prefix because the
// prefix names the subsystem that owns the rejection and that vocabulary is
// L0's: the model and the validation harness both tag their parameters through
// it, and an identifier prefixed for either of them would misname the refusal
// the other one got.
//
// A parameter with no tag and a parameter with a tag outside the closed set are
// separate because the reader does something different with each: one adds a
// tag, the other corrects one. The third is the sass-derived rule stated as a
// refusal -- that tag records a schedule the compiler was built around and not
// a schedule the hardware was observed to sustain, so a bound quoted with it
// would be a bound nothing supports.
inline constexpr const char* kProvenanceTagMissing = "NVSUP-E-PROVENANCE-TAG-MISSING";
inline constexpr const char* kProvenanceTagUnknown = "NVSUP-E-PROVENANCE-TAG-UNKNOWN";
inline constexpr const char* kProvenanceBoundConflict = "NVSUP-E-PROVENANCE-BOUND-CONFLICT";

// The census of a whole composed tree found a hardware parameter no rule of
// the two above reached: no tag of its own or of a parent row, and neither a
// mechanism selector nor an exempt run-scope key. It is separate from
// TAG-MISSING because that one names a key a loader asked about, while this one
// names a key the census walked to, and the reader who acts on it is deciding
// whether the parameter is new or misclassified rather than where a tag goes.
inline constexpr const char* kProvenanceUntaggedParameter =
    "NVSUP-E-PROVENANCE-UNTAGGED-PARAMETER";

// The twelve rejections of spec-01 section 5, in the order that section gives
// them. They are registered here rather than in the trace layer because the
// registry is what makes the set closed, and a set the owning layer registers
// for itself can be extended by the same edit that adds a check.
inline constexpr const char* kBadMagic = "NVTRC-E-BAD-MAGIC";
inline constexpr const char* kUnsupportedVersion = "NVTRC-E-UNSUPPORTED-VERSION";
inline constexpr const char* kTargetMismatch = "NVTRC-E-TARGET-MISMATCH";
inline constexpr const char* kIntegrity = "NVTRC-E-INTEGRITY";
inline constexpr const char* kLimitExceeded = "NVTRC-E-LIMIT-EXCEEDED";
inline constexpr const char* kUnknownRecord = "NVTRC-E-UNKNOWN-RECORD";
inline constexpr const char* kReservedValue = "NVTRC-E-RESERVED-VALUE";
inline constexpr const char* kRangeBarrier = "NVTRC-E-RANGE-BARRIER";
inline constexpr const char* kRangeStall = "NVTRC-E-RANGE-STALL";
inline constexpr const char* kRangeWait = "NVTRC-E-RANGE-WAIT";
inline constexpr const char* kRangeLane = "NVTRC-E-RANGE-LANE";
inline constexpr const char* kRawDecodeMismatch = "NVTRC-E-RAW-DECODE-MISMATCH";

// Two trace-layer identifiers that are not among the twelve. The twelve reject
// an input; these two state something about the reader, and counting them with
// the twelve would misdescribe both.
inline constexpr const char* kDecoderUnavailable = "NVTRC-E-DECODER-UNAVAILABLE";
inline constexpr const char* kAccessModeUnavailable = "NVTRC-E-ACCESS-MODE-UNAVAILABLE";

// Two more that are not among the twelve either, and that state something about
// the producer rather than about the reader. They keep the NVTRC prefix because
// the prefix names the subsystem that owns the rejection and both are failures
// to produce a container correctly: the first is an opcode string the mapping
// table has no entry for, the second a block partition that does not hold the
// constant-active-mask property the reconstruction rests on.
inline constexpr const char* kOpcodeUnmapped = "NVTRC-E-OPCODE-UNMAPPED";
inline constexpr const char* kBlockInvariant = "NVTRC-E-BLOCK-INVARIANT";

// The simulator side. Each is a bound being reached rather than a file being
// wrong, and each names the bound in its detail so that a run can be repeated
// with a larger one.
inline constexpr const char* kTraceSupplyExhausted = "NVSIM-E-TRACE-SUPPLY-EXHAUSTED";
inline constexpr const char* kSpinloopUnreleased = "NVSIM-E-SPINLOOP-UNRELEASED";
inline constexpr const char* kReleaseMapFull = "NVSIM-E-RELEASE-MAP-FULL";

// The simulator's lifecycle and other four, and what separates them from the
// three above: a bound is a number a run reached and a larger one repeats the
// run, while the four schedule/factory/channel identifiers are preconditions
// the caller violated and no rerun changes. The lifecycle identifier names an
// API phase violation rather than a model bound.
//
// They are here rather than in engine/ for the reason this namespace exists at
// all. A second namespace of identifiers outside the registry is a set the
// duplicate check cannot see, and a file including both headers would see two
// namespaces of this name holding different constants.
inline constexpr const char* kScheduleInPast = "NVSIM-E-SCHEDULE-IN-PAST";
inline constexpr const char* kFactoryNameUnknown = "NVSIM-E-FACTORY-NAME-UNKNOWN";
inline constexpr const char* kFactoryNameDuplicate = "NVSIM-E-FACTORY-NAME-DUPLICATE";
inline constexpr const char* kChannelBandwidthZero = "NVSIM-E-CHANNEL-BANDWIDTH-ZERO";
inline constexpr const char* kLifecycle = "NVSIM-E-LIFECYCLE";

// The memory hierarchy's two. The second belongs to the group above -- a
// malformed access is a precondition the caller violated -- and it is separate
// only because spec-00 section 5.4 draws a line the other four do not need:
// submit fails for a malformed access and never for a full structure, and a
// full structure is would_accept returning false rather than an error.
//
// The first is a third kind. It is neither a bound nor a violated precondition
// but a name that is registered and refuses: spec-05 section 8 puts two_level
// and shared at Stage 6, and registering them to fail by name is what makes
// their arrival an implementation and not a schema change. A selection that
// resolved to nothing would be indistinguishable from a misspelling.
inline constexpr const char* kFidelityUnavailable = "NVSIM-E-FIDELITY-UNAVAILABLE";
inline constexpr const char* kAccessMalformed = "NVSIM-E-MEMORY-ACCESS-MALFORMED";

// A configured value that parsed correctly and lies outside the domain the
// model accepts: a zero interval, a zero latency, a rate that does not divide
// the work it is a rate for. The support layer's four config identifiers do not
// cover these, and the nearest of them says the wrong thing twice -- the value's
// type is right, and support is not the subsystem refusing. Someone reading
// NVSUP-E-CONFIG-TYPE-MISMATCH for a measured rate that does not divide would
// go looking in the parser.
//
// One identifier rather than one per parameter. What the reader needs is which
// subsystem refused and which key, and the detail already names the key, the
// value and the arithmetic that rejected it.
inline constexpr const char* kParameterDomain = "NVSIM-E-PARAMETER-DOMAIN";

// A CTA the trace launches that the SM and the memory environment together
// cannot admit, and that no later cycle admits either: more shared memory than
// spec-05 section 8's block maximum, or more warps than the SM has slots for.
// SmEnvironment::acquire_cta_slot answers bool, so the refusal reaches a caller
// as this identifier rather than as a return value; the detail names which of
// the two it was. It is not the transient refusal of a slot another CTA holds,
// which is back pressure and resolves when that CTA drains.
inline constexpr const char* kCtaNotAdmitted = "NVSIM-E-CTA-NOT-ADMITTED";

// A container holding more than one launch offered to the indexed replay path,
// which opens one launch and serves every warp the container holds inside it.
// The rows of the second launch would be delivered inside the first, since
// ReplayDelivery admits a warp by its CTA and the CTA numbering restarts with
// each launch, and the run would report a full set of cycles for a replay that
// attributed part of the trace to the wrong kernel. spec-01 s.7.2 lets a v2
// container hold any number of launches and the tracer produces such containers,
// so this is a shape that arrives rather than one that could be constructed.
inline constexpr const char* kMultiLaunchUnserved = "NVSIM-E-MULTI-LAUNCH-UNSERVED";

// The validation layer's four. They keep the NVSIM prefix because the prefix
// names the subsystem that owns the rejection and spec-07's harness is the
// simulator's own instrument: it measures the machine the simulator models and
// its refusals are refusals to produce a number for that model. A fourth prefix
// would be a second closed set with nothing to close it. The provenance rules
// of that spec's section 3 are not among them, because the vocabulary they
// enforce is L0's and they are declared with the rest of this layer's above.
//
// The first two are spec-07 section 2's requirement that a microbenchmark is
// validated by reading its SASS. They are separate because a region the
// extractor cannot delimit is a listing that does not hold what the
// manifest says it holds, and a region whose instruction count moved is a
// compiler that changed what it emits between one toolkit and the next. The
// first is answered by fixing the manifest or the kernel, the second by
// re-reading the region before trusting any number taken through it.
inline constexpr const char* kRegionNotDelimited = "NVSIM-E-REGION-NOT-DELIMITED";
inline constexpr const char* kRegionInstructionsChanged = "NVSIM-E-REGION-INSTRUCTIONS-CHANGED";

// The next two are the run conditions of spec-07 section 2 and section 3.
// Residency is observed inside the kernel and compared with what the row
// declares, so a row that needs two CTAs resident together says so and fails
// when it gets one, and every other row fails when it gets two. The clock
// identifier is reached only when too few repetitions survived the recorded
// tolerance for the point to report a value; a single repetition whose clock
// moved is discarded and counted, which is what section 3 requires instead of
// averaging it in.
inline constexpr const char* kResidencyViolation = "NVSIM-E-RESIDENCY-VIOLATION";
inline constexpr const char* kClockUnstable = "NVSIM-E-CLOCK-UNSTABLE";

// The fifth, and the only one of the set that is about the machine rather than
// about the measurement: a CUDA API call the harness made returned an error, so
// the run did not reach the point of having a number to accept or refuse. It is
// separate from the four above because none of them is actionable in the same
// way -- a failed allocation or a refused launch configuration is fixed on the
// host or in the launch, not in a manifest, a tag or a region.
inline constexpr const char* kDeviceApiFailed = "NVSIM-E-DEVICE-API-FAILED";

}  // namespace diagnostic_id

// The subsystem names the registry groups by.
namespace diagnostic_subsystem {
inline constexpr const char* kSupport = "support";
inline constexpr const char* kTrace = "trace";
inline constexpr const char* kSimulator = "simulator";
}  // namespace diagnostic_subsystem

// One registered rejection. Three pointers to string literals, so a Diagnostic
// is copyable and holds nothing.
class Diagnostic {
 public:
  Diagnostic();
  Diagnostic(const char* identifier, const char* subsystem, const char* summary);

  const char* identifier() const;
  const char* subsystem() const;
  const char* summary() const;

 private:
  const char* identifier_;
  const char* subsystem_;
  const char* summary_;
};

// The closed set, as an object a caller owns. It is not a namespace-scope table
// and there is no registration at static-initialisation time: L0 is visible to
// every layer, so anything mutable here would be global simulation state by
// construction, which DR-0002 forbids and which would make the rule
// unenforceable in the layers that must obey it.
class DiagnosticRegistry {
 public:
  // A second registration of an identifier is an error and not a replacement.
  // Two conditions sharing one identifier means a report naming it does not say
  // which occurred, and silently keeping the first hides the second.
  Status add(const Diagnostic& entry);

  // An identifier that was never registered is an error and not an on-demand
  // registration, which is the same statement read from the other side.
  Status find(const std::string& identifier, Diagnostic* out) const;

  // The enumeration. Lexicographic, so a caller comparing two runs compares two
  // lists rather than two orders.
  std::vector<std::string> identifiers() const;
  std::vector<std::string> subsystems() const;
  std::vector<std::string> identifiers_in(const std::string& subsystem) const;
  std::size_t size() const;

 private:
  std::vector<Diagnostic> entries_;  // sorted by identifier
};

// Every identifier this project defines, in one registry the caller owns.
DiagnosticRegistry project_diagnostics();

}  // namespace support
}  // namespace nvarchsim

#endif  // NVARCHSIM_SUPPORT_DIAGNOSTIC_H
