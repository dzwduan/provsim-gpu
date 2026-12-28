#ifndef NVARCHSIM_TRACER_PRODUCER_IDENTITY_H
#define NVARCHSIM_TRACER_PRODUCER_IDENTITY_H

#include <cstdint>

// What this producer writes into the container's producer_id and
// producer_version, spec-01 s.3.1.
//
// spec-01 gives the two fields, gives them sixty-four bits each, and states no
// values for them; spec-02 does not state values either. So this is a gap in
// both documents rather than a rule being followed, and it is filled here in
// the one place both the tool and any check of a container it produced can read
// it. Two properties are what a reader needs and are what these have:
//
//   producer_id names a producer and never a run. It is a small integer from a
//   registry this project starts here, and not a hash of anything: a reader
//   comparing two containers wants to know whether the same program wrote them,
//   which a name answers and a digest of a build does not.
//
//   producer_version increases when what this producer writes into a container
//   changes in a way a consumer could observe -- a different partition rule, a
//   different operand mapping, a different set of instructions that capture. It
//   is not the release number of this repository, because most commits here do
//   not change any of those.

namespace nvarchsim {
namespace tracer {

// 1 is this NVBit tool. The registry has one entry; a second producer of v1
// containers takes 2 and is recorded here beside it.
inline constexpr std::uint64_t kProducerNvbitTool = 1;

// Version 2 specializes timing-distinct MUFU.RCP and MUFU.RSQ opcode IDs.
// Version 3 additionally specializes F32/F64 F2F conversion directions.
// Version 4 records the observed allocation mapping kind and carries an
// explicitly sourced GPU page class, which remains unknown when CUDA does not
// expose one.
// Version 5 records CUDA VMM allocation granularity and maps eligible 2 MiB
// virtual ranges as Page2MiB; ranges without the complete query/create/map
// evidence remain Unknown.
inline constexpr std::uint64_t kProducerVersion = 5;

}  // namespace tracer
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACER_PRODUCER_IDENTITY_H
