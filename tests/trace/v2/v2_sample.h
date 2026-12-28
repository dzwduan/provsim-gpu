#ifndef NVARCHSIM_TESTS_TRACE_V2_V2_SAMPLE_H
#define NVARCHSIM_TESTS_TRACE_V2_V2_SAMPLE_H

#include <cstdint>

#include "sample_program.h"
#include "support/status.h"
#include "trace/static_tables.h"
#include "trace/v2_writer.h"

// The sample program of tests/trace/sample_program.h, as a v2 write request.
//
// It is described once and used by both v2 subjects, for the reason
// sample_program.h gives: the container test reads a container back and the
// fixtures test mutates one byte of the same container, and a fixture that
// mutated a different container than the round trip read would be about a file
// no other check has ever accepted.
//
// What v2 adds to the sample is the two operand records. They are here and not
// in sample_program.cpp because DR-0016 permits an operand record only in this
// encoding, so a v1 subject given them would be given a stream it must refuse.

namespace nvarchsim {
namespace test {

// with_operands adds a SpinloopOperand record at each of the two legal roles,
// both on the warp that runs the sample's spinloop: the exit test, carrying the
// two values its region declares, and the release site, carrying the one value
// its store wrote.
//
// block_index is the stage 4 selection, so a caller can ask for the same events
// as a stream and as an indexed container.
support::Status build_v2_sample_request(unsigned seed, bool with_operands,
                                        std::uint8_t block_index,
                                        trace::StaticTableStorage* statics,
                                        trace::V2WriteRequest* request,
                                        bool with_allocation_metadata = false,
                                        std::uint32_t target_id = trace::kTargetSm89);

}  // namespace test
}  // namespace nvarchsim

#endif  // NVARCHSIM_TESTS_TRACE_V2_V2_SAMPLE_H
