#ifndef NVARCHSIM_VALIDATE_BENCH_MANIFEST_H
#define NVARCHSIM_VALIDATE_BENCH_MANIFEST_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "support/status.h"
#include "support/toolchain.h"
#include "support/parameter_provenance.h"

// ===========================================================================
// What a microbenchmark row is. This is the contract; the harness reads rows
// through this header and through nothing else.
// ===========================================================================
//
// A row is two files that live beside each other in microbench/rows/:
//
//     microbench/rows/<row>.cu          the kernels, one per sweep point
//     microbench/rows/<row>.manifest    what this header parses
//
// and one entry in the table in microbench/rows.cu, which is what gives the
// manifest's point names something to launch. The three are cross-checked in
// both directions at start-up: a manifest naming an entry the binary does not
// hold, a compiled entry no manifest names, a manifest point whose kernel the
// entry does not launch, and a launchable kernel no manifest point names are
// each a refusal to run. One direction alone would let a row be added to the
// binary and never run, or be declared and silently skipped.
//
//     microbench/rows/foo.manifest ---- row.entry ----> table in rows.cu
//                |                                            |
//                |                                            v
//         launch.points  <---- symbol names, both ways ---- BenchPoint::symbol
//                |                                            |
//                v                                            v
//     cuobjdump -sass listing  <-- the same symbol --  __global__ void foo_...
//
// The manifest is a support::ConfigTree file: `key = value`, one per line, `#`
// begins a comment. It is loaded on its own, never composed with another file,
// because every row uses the same key names.
//
//     row.name                 the name reports use. Free text.
//     row.entry                the entry in the compiled table.
//     row.mechanism            the one mechanism this row isolates, stated so
//                              that a reader can tell whether a number taken
//                              here bears on the parameter they care about.
//     row.spec                 the owning spec and section, e.g.
//                              "spec-04 section 5". A row whose mechanism no
//                              spec section owns is not a row of this set.
//     row.unit                 what one measured number is, e.g. "cycles per
//                              MMA issue". The harness never infers it.
//     row.expected.kind        where the expected value comes from:
//                                declared                  each point states
//                                                          one per architecture
//                                region-sass-stall-counts  computed from the
//                                                          region's own
//                                                          compiler-set stall
//                                                          counters, and tagged
//                                                          sass-derived because
//                                                          that is what DR-0024
//                                                          calls a value read
//                                                          out of compiler-set
//                                                          control bits
//     row.expected.source      free text naming the document or the derivation
//                              the expected value is taken from.
//
//     residency.reservation    exclusive | none. `exclusive` reserves more than
//                              half the SM's shared memory at launch, which is
//                              what forces one resident CTA without touching
//                              the kernel. `none` reserves nothing.
//     residency.expect         one-cta | co-resident. What the kernel must
//                              observe about itself. `one-cta` fails on two,
//                              `co-resident` fails on one.
//     residency.exception      required, and required to be non-empty, when
//                              expect is co-resident: the sentence that says
//                              why this row is the exception spec-07 section 2
//                              allows. A row cannot become the exception by
//                              leaving a field out.
//
//     launch.blocks_per_sm     CTAs launched per SM, and at least two. That is
//                              what gives the residency check something to
//                              observe: with one CTA per SM the scheduler
//                              produces a peak of one whether the reservation
//                              works or not, and an observed peak that follows
//                              from the launch configuration is the inference
//                              spec-07 section 11 forbids. Fewer than two is a
//                              load error for that reason.
//     launch.points            comma-separated kernel symbols, in report order.
//                              The symbol is the point's identity: the table
//                              launches it, the SASS listing is searched for
//                              it, and the record names it.
//
//   and, for each point <symbol>:
//
//     launch.point.<symbol>.threads              threads per CTA
//     launch.point.<symbol>.label                what the sweep point is, e.g.
//                                                "3 active sub-cores"
//     launch.point.<symbol>.<arch>.instructions  the instruction count between
//                                                the two clock reads, per
//                                                architecture (sm_80, sm_89).
//                                                Recorded, not predicted: run
//                                                the row once and the failure
//                                                states the observed count.
//     launch.point.<symbol>.<arch>.expected      the expected value on that
//                                                architecture, with
//                                                  .expected.provenance
//                                                  .expected.bound
//                                                beside it. Present exactly
//                                                when row.expected.kind is
//                                                declared, and absent
//                                                otherwise.
//
// The expected value carries its tag per architecture and not per row, because
// the same row expects different things on the two hosts of the working
// agreement and for different reasons: an interval reproduced on the Ampere
// host is ampere-measured and the same row on the correlation target is
// ada-measured. A single row-level tag would have to be the weaker of the two
// everywhere. The tag key is the value key with `.provenance` after it, which
// is the same convention the parameter files use, so the same check reads both.
//
// Every field above is required. There are no defaults: a row that forgets to
// say how many threads it wants, or which spec section owns it, fails to load
// rather than running with a value nobody stated. That is the same rule
// spec-07 section 3 states for provenance, applied to the rest of the row.

namespace nvarchsim {
namespace validate {

enum class SharedMemoryReservation : std::uint8_t {
  kExclusive = 0,  // more than half the SM's shared memory, so a second CTA cannot fit
  kNone = 1,
};

enum class ResidencyExpectation : std::uint8_t {
  kOneCta = 0,       // spec-07 section 2's rule
  kCoResident = 1,   // its one declared exception
};

enum class ExpectedValueKind : std::uint8_t {
  kDeclared = 0,
  kRegionSassStallCounts = 1,
};

struct BenchPointManifest {
  std::string symbol;  // the kernel symbol, and the point's identity
  std::string label;
  unsigned threads;

  // Per architecture, keyed by the spelling the SASS listing uses. Absent
  // architectures are an error at use, not a default.
  std::vector<std::string> architectures;
  std::vector<std::size_t> region_instructions;
  std::vector<double> expected;               // empty unless row.expected.kind is declared
  std::vector<support::ProvenanceTag> expected_tag;  // parallel to expected
  std::vector<std::string> expected_bound;    // parallel to expected; "none" for no bound

  support::Status region_instruction_count(const std::string& architecture,
                                           std::size_t* out) const;

  // The expected value quoted with its tag, so a caller cannot reach the number
  // without it. `key` is what the quotation is named by in the report.
  support::Status expected_quoted(const std::string& architecture, const std::string& key,
                                  support::QuotedValue* out) const;
};

struct BenchManifest {
  std::string path;  // where it was read from, for failures that name it

  std::string name;
  std::string entry;
  std::string mechanism;
  std::string spec;
  std::string unit;

  ExpectedValueKind expected_kind;
  std::string expected_source;

  SharedMemoryReservation reservation;
  ResidencyExpectation residency;
  std::string residency_exception;  // non-empty exactly when residency is co-resident

  unsigned blocks_per_sm;
  std::vector<BenchPointManifest> points;

  const BenchPointManifest* point(const std::string& symbol) const;
};

// One manifest. Every failure names the file and the key.
support::Status load_bench_manifest(const std::string& path, BenchManifest* out);

// Every *.manifest in `directory`, in lexicographic order of file name. Two
// manifests claiming one row.name is an error: the record would not say which
// row a number came from.
support::Status load_bench_manifests(const std::string& directory,
                                     std::vector<BenchManifest>* out);

// What the kernel observed about its own SM, judged against what the row
// declared. `observed` is the peak number of CTAs the kernel counted resident on
// one SM at once, read out of %smid from inside the region, and never the
// occupancy a launch configuration implies.
//
// spec-07 section 11 commits both directions of this and they are not
// symmetrical. A one-cta row that saw two has no DR-0006 ground truth in it at
// all, so every number from it is void. A co-resident row that saw one measured
// a producer with no consumer, which is a different quantity than the row
// claims, so it is void as well -- and the exception is a field a row has to
// write down, so no row becomes the exception by omission.
//
// NVSIM-E-RESIDENCY-VIOLATION either way. It lives here rather than in the
// harness driver because it is a rule about what a manifest declared, and here
// it is checked in the lane that has no GPU as well as in the one that does.
support::Status check_residency(const BenchManifest& manifest, const std::string& symbol,
                                unsigned observed);

}  // namespace validate
}  // namespace nvarchsim

#endif  // NVARCHSIM_VALIDATE_BENCH_MANIFEST_H
