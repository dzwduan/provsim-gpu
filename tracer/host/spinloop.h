#ifndef NVARCHSIM_TRACER_SPINLOOP_H
#define NVARCHSIM_TRACER_SPINLOOP_H

#include <cstdint>
#include <vector>

#include "tracer/host/capture.h"

// Spinloop declaration, spec-02 section 7, in the two steps that section's rule
// is written in.
//
// analyze_spinloops is the static clause and runs in the producer, over a
// decoded module and before anything is instrumented. It matches natural loops,
// picks each one's poll set, and marks the module's release candidates. Nothing
// here observes an address, so nothing here can decide membership of a release
// set; what it decides is what has to be captured for that membership to be
// decidable later.
//
// ReleaseNarrowing is the dynamic clause and runs in the encode stage, over the
// addresses the run produced. It is two passes over the same records and not
// one, because a release candidate's membership is a statement about the poll
// set, and the poll set is complete only when the last record has been read.
// The alternative -- holding every address every release candidate wrote --
// costs memory proportional to the trace where two passes cost a second read of
// a spool the encode stage already holds.
//
// The rule is conservative in every direction and every way of declining is
// counted, which spec-02 section 7 states as a property of the rule rather than
// of an implementation of it: a loop that is not matched, a candidate whose
// release set is empty and a candidate whose address set overflowed are three
// different numbers and are never added together.
//
// Nothing in this file depends on CUDA or on NVBit.

namespace nvarchsim {
namespace tracer {

// spec-01 s.3.5 stores a region's operand_count in eight bits and
// validate_static_tables refuses a value above six, so six is the widest an
// exit test's capture can be and a comparison reading more registers than that
// is a loop this schema cannot declare.
inline constexpr std::uint8_t kMaxSpinloopOperandSlots = 6;

struct SpinloopOptions {
  // The per-region bound of spec-02 section 7. A region that polls more
  // distinct addresses than this is undeclared and counted, because a partial
  // release set would end the model's wait on some addresses and not on others
  // and would present as a model defect rather than as the capture limit it is.
  //
  // The default is a policy value and not a derived one. A poll set is the
  // addresses one loop's loads read, which for the flag word of a producer and
  // consumer pair is one address per participating warp; a bound in the
  // thousands is reached by a loop polling a per-lane array, which is a
  // different shape of program from the one the mechanism serves.
  std::uint32_t max_polled_addresses = 4096;
};

// What the static clause examined and what it did with it. loops is every
// natural loop the shape rule found, candidates is the subset the syntactic
// clause matched, and unmatched is the difference -- the first of spec-02
// section 7's three fallback causes, and the only one decidable here.
struct SpinloopStaticReport {
  std::uint64_t loops;
  std::uint64_t candidates;
  std::uint64_t unmatched;
  std::uint64_t release_candidates;
};

// Fills program->spinloop_candidates, program->release_candidates and the
// operand_slots of every instruction that has to capture one. Existing contents
// of the three are discarded, so this is safe to call again as a module is
// added: the clause quantifies over the whole program it is given.
void analyze_spinloops(CaptureProgram* program, SpinloopStaticReport* report);

// The declared regions and the two fallback causes the addresses decide.
struct SpinloopNarrowing {
  struct Region {
    std::uint32_t candidate;                   // index into spinloop_candidates
    // The loads this region owns, which is not always every load its candidate
    // matched: two nested loops can share one, and spec-01 s.3.5 gives an
    // instruction row one spinloop_role and one region. The owner is the inner
    // loop, whose iteration the load actually belongs to.
    std::vector<std::uint32_t> poll_loads;     // instruction indices, ascending
    std::vector<std::uint32_t> release_sites;  // instruction indices, ascending
  };
  // In candidate order, which is the producer's discovery order. The container's
  // region table is sorted by content when it is built; this is not that table.
  std::vector<Region> declared;

  std::uint64_t declined_empty_release_set;
  std::uint64_t declined_address_overflow;
};

class ReleaseNarrowing {
 public:
  ReleaseNarrowing(const CaptureProgram& program, const SpinloopOptions& options);

  // Pass one. Called with every memory record of the run; a record for an
  // instruction that is no candidate's poll load is ignored, so the caller does
  // not have to know which is which.
  void observe_poll(std::uint32_t instruction, const std::uint64_t* addrs, unsigned count);

  // Pass two, after every record has been through pass one. A release candidate
  // that wrote an address some region polled joins that region's release set.
  void observe_release(std::uint32_t instruction, const std::uint64_t* addrs, unsigned count);

  // Settles the declarations. Called once, after pass two.
  SpinloopNarrowing finish();

  // Whether the instruction's operand records belong in the container. Valid
  // after finish() and false before it, because it is a statement about the
  // declared set and nothing is declared until the addresses are in.
  bool retains_operands(std::uint32_t instruction) const;

 private:
  struct Candidate {
    std::vector<std::uint64_t> polled;  // sorted, unique
    std::vector<std::uint32_t> releases;
    bool overflowed;
  };

  const CaptureProgram* program_;
  SpinloopOptions options_;
  std::vector<Candidate> candidates_;
  // Which candidates a poll load or a release candidate belongs to, by
  // instruction index. A load can be the poll load of one candidate only, since
  // a candidate is a range of instructions and the ranges of two candidates
  // that share an instruction are nested rather than equal; the vector holds
  // the innermost, which is the loop the load actually spins in.
  std::vector<std::uint32_t> candidate_of_poll_;
  std::vector<std::uint8_t> is_release_candidate_;
  std::vector<std::uint8_t> retained_;
};

}  // namespace tracer
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACER_SPINLOOP_H
