#ifndef NVARCHSIM_TRACER_BLOCK_CHECK_H
#define NVARCHSIM_TRACER_BLOCK_CHECK_H

#include <cstdint>
#include <string>

#include "support/status.h"
#include "tracer/host/capture.h"

// The basic-block active-mask invariant, spec-02 section 5 and plan-t-tracer
// AC-3.
//
// spec-02 section 5 states the invariant and then states how it is established:
// "the active mask must be constant across a basic block. It is, by
// construction, because any instruction that changes the active mask transfers
// control and therefore ends a block. The precondition is checked rather than
// assumed." The whole capture stage rests on it. If it does not hold, every
// instruction of the offending block carries a mask that is not the mask it
// executed under, and nothing downstream can tell: the container is
// well-formed, the reader accepts it, and the error appears as a lane count.
//
// So the tool has a mode that instruments every instruction with nothing but
// its active mask, and this function is what reads the result. The comparison
// is against the block entry the tool pushed in the same run, so what is being
// checked is the partition this tool actually used and not a restatement of it.
//
// Nothing here depends on CUDA or on NVBit, which is deliberate and is what
// makes AC-3's negative case reachable without a GPU: a synthetic spool holding
// a block whose second instruction reports a wider mask is a few lines, and it
// is the only way to establish that this function can fail at all.
//
// The whole spool is held in memory, grouped by warp. That is the same bound
// the encode stage has and it is acceptable for the same reason it is not
// acceptable in the capture stage: this mode instruments every instruction, so
// it is already the slowest configuration of the tool and is run over a
// fixture rather than over a benchmark.

namespace nvarchsim {
namespace tracer {

struct BlockCheckReport {
  std::uint64_t warps;
  std::uint64_t blocks_entered;
  std::uint64_t instructions_checked;
};

// Refuses with NVTRC-E-BLOCK-INVARIANT, naming the function, the program
// counter, the expected mask and the observed one, when an instruction reports
// an active mask that is not the mask of the block entry it followed.
//
// Refuses with NVTRC-E-INTEGRITY when the record stream is not the shape this
// mode produces at all: a mask record for an instruction that is not the next
// one in the block, a block that ends early, or a record naming a block or an
// instruction this run did not instrument. That is a different failure from the
// invariant not holding, and reporting it as the invariant would name a
// consequence.
support::Status check_block_invariant(const CaptureProgram& program,
                                      const std::string& spool_path, BlockCheckReport* report);

}  // namespace tracer
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACER_BLOCK_CHECK_H
